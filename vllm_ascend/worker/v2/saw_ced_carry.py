"""G2 -> G3 CED activation prefix. All other schema entries stay full-sized."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

FIELDS = ("hidden_states", "pre_mix")


def local_window(model, config, plan, rank):
    p = config.parallel_config
    spec = config.speculative_config
    if (
        plan.num_groups != 4
        or p.pipeline_parallel_size != 2
        or p.prefill_context_parallel_size not in (4, 8)
        or p.tensor_parallel_size != 1
        or p.data_parallel_size != 1
        or p.decode_context_parallel_size != 1
        or p.use_ubatching
        or config.lora_config is not None
        or not config.cache_config.swa_bounded_replay
        or (
            spec is not None
            and (
                spec.method != "dspark"
                or spec.enable_adaptive_verification
                or spec.num_speculative_tokens_per_batch_size
            )
        )
    ):
        return 0
    owner = getattr(model, "language_model", model)
    decoder = getattr(owner, "model", None)
    stages = getattr(decoder, "stage_replays", {})
    group = 2 + rank
    if group not in stages:
        return 0
    layers = stages[group][1]
    sources = getattr(decoder.config, "kv_source_layer_ids", ())
    if (
        not sources
        or getattr(decoder, "use_sequence_parallel", True)
        or layers.sequence_parallel
        or layers.write_batch_kv is not None
        or not getattr(layers, "supports_ced_transfer", False)
        or not plan.stages[2].start_layer <= max(sources) < plan.stages[2].end_layer - 1
        or layers.start_layer != max(plan.stages[group].start_layer, max(sources) + 1)
    ):
        return 0
    return int(layers.window)


def negotiate_window(model, transport):
    """Only at model initialization. Neither peer may opt in unilaterally."""
    if (
        transport.size != 2
        or transport.plan.num_groups != 4
        or not hasattr(transport.pp, "cpu_group")
        or not torch.distributed.is_initialized()
    ):
        return 0
    window = local_window(model, transport.config, transport.plan, transport.rank)
    local = torch.tensor([window], dtype=torch.int64, device="cpu")
    peers = [torch.empty_like(local) for _ in range(2)]
    torch.distributed.all_gather(peers, local, group=transport.pp.cpu_group)
    active = window if window > 0 and all(int(t[0]) == window for t in peers) else 0
    return active


@dataclass
class Carry:
    layers: object
    group: int
    width: int
    used: bool = False
    full: int = 0

    def check(self, layer):
        if (
            layer is not self.layers
            or self.used
            or layer.rows is None
            or layer.context_factory is None
            or layer.write_batch_kv is not None
            or layer.sequence_parallel
            or layer.num_padded_rows != self.width
            or not 0 <= layer.num_actual_rows == layer.rows.numel() <= self.width
        ):
            # The receive may already be posted. Never change wire size here.
            raise RuntimeError("CED activation prefix does not match PCP replay")
        self.used = True


@contextmanager
def active_carry(carry):
    layers = carry.layers
    if getattr(layers, "_ced_carry", None) is not None:
        raise RuntimeError("Nested CED activation lease")
    layers._ced_carry = carry
    try:
        yield
        if not carry.used:
            raise RuntimeError("Selected CED stage did not consume its activation lease")
    finally:
        layers._ced_carry = None


def plan_carry(transport, output, runner, extent):
    """Use the same global query lengths and request flags on paired PCP ranks.

    Strict subset of DecoderReplayState._pcp_kept_lengths. Even with APC,
    require the sum of all windows to fit strictly below the nominal shard.
    No device reads, no per-batch rendezvous, no speculative decode rows.
    """
    command = output.sawtooth_execution
    window = getattr(transport, "ced_window", 0)
    if (
        not window
        or command.round_id != 1
        or extent <= window
        or output.total_num_scheduled_tokens <= window * transport.config.parallel_config.prefill_context_parallel_size
        or any((output.scheduled_spec_decode_tokens or {}).values())
        or not output.sawtooth_request_steps
    ):
        return None
    sizes = output.num_scheduled_tokens
    if not sizes or min(sizes.values()) <= runner.decode_query_len:
        return None
    runtime = runner.sawtooth_runtime
    state = runtime.stages[command.round_id].model_state.decoder_replay_state
    reqs = runner.req_states
    width = 0
    for rid, count in sizes.items():
        st = output.sawtooth_request_steps[rid]
        i = reqs.req_id_to_index[rid]
        if (
            st.async_spec
            or st.num_speculative_tokens
            or st.max_pending_rollback
            or st.token_end > reqs.prefill_len.np[i]
            or st.token_start < 0
            or st.token_end - st.token_start != count
            or state.keeps_rows[i]
        ):
            return None
        width += min(window, count)
    pcp = transport.config.parallel_config.prefill_context_parallel_size
    if (
        sum(sizes.values()) != output.total_num_scheduled_tokens
        or width >= extent
        or width * pcp >= output.total_num_scheduled_tokens
    ):
        return None
    return Carry(state.layers, 2 + transport.rank, width, full=extent)


def prefix_views(tensors, width):
    """Preserve insertion order, dtype, storage and all non-activation carries."""
    views = tensors.copy()
    for key in FIELDS:
        if not 0 < width <= tensors[key].shape[0]:
            raise ValueError("Invalid CED activation prefix length")
        views[key] = tensors[key][:width]
    return views
