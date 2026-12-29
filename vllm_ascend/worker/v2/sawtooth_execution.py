# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runner-side logical admission and fixed virtual-stage execution."""

import torch
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.layered_pp.pp_handler import KeyedPPHandler, copy_stage_inputs
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

from vllm_ascend.worker.v2.sawtooth_metadata import SawtoothSASCache


class _StageCarry:
    """Virtual PP receives raw rows and derives positions from request versions."""

    def __init__(self, handler):
        self.handler = handler
        self.output = None

    def __getattr__(self, name):
        return getattr(self.handler, name)

    def prepare_intermediate_tensors(self, buffers, incoming, positions, batch):
        return IntermediateTensors(copy_stage_inputs(buffers, incoming, batch.num_tokens_after_padding))

    def add_upstream_aux_hidden_states(self, intermediate, output):
        # The stage adapter already assembled the DSpark auxiliary output.
        return output

    def send_positions(self, output, positions):
        self.output = output
        return output


def _admit(runner, output, batch_id):
    if not isinstance(runner.pp_handler, KeyedPPHandler):
        runner.pp_handler = KeyedPPHandler(runner.pp_handler)
        runner.pp_handler.allow_prefill_overlap = runner.sawtooth_runtime.plan.config.enable_prefill_chunk_overlap
    released = output.finished_req_ids | set(output.preempted_req_ids or ())
    # A resumed/streaming NewRequestData replaces an old worker allocation even
    # when it is re-added in this same command. Consume its old dependency first.
    cleanup = released | {
        data.req_id for data in output.scheduled_new_reqs if data.req_id in runner.pp_handler.current_steps
    }
    if cleanup:
        caches = getattr(getattr(runner, "sawtooth_runtime", None), "sas_metadata_caches", None)
        if caches is not None:
            # Preemption/replacement invalidates retained immutable input versions.
            caches.clear()
        runner.pp_handler.begin_batch(batch_id, cleanup, runner, {})
        runner.pp_handler.forget_requests(cleanup)
    runner.pp_handler.begin_batch(
        batch_id,
        output.num_scheduled_tokens,
        runner,
        getattr(output, "sawtooth_request_steps", None),
    )
    runner.finish_requests(output)
    runner.free_states(output)
    # An empty add_requests would flush unchanged static sampler buffers.
    if output.scheduled_new_reqs:
        runner.add_requests(output)
    runner.update_requests(output)
    runner.block_tables.apply_staged_writes()

    runtime = getattr(runner, "sawtooth_runtime", None)
    if runtime is not None:
        for state in runtime.stage_states:
            for req_id in released:
                state.remove_request(req_id)
            for data in output.scheduled_new_reqs:
                index = runner.req_states.req_id_to_index[data.req_id]
                state.add_request(index, data)
            state.apply_staged_writes()


def execute_empty(runner, output):
    _admit(runner, output, -1)
    return EMPTY_MODEL_RUNNER_OUTPUT


def _write_positions(target, indices, values):
    """Update only this round's request rows on the current compute stream."""
    if not indices:
        return
    if len(indices) == 1:
        target[indices[0]].fill_(values[0])
        return
    # Fresh staging keeps earlier rounds' asynchronous copies valid.
    rows = async_tensor_h2d(indices, target.device, torch.int64)
    positions = async_tensor_h2d(values, target.device, target.dtype)
    target.index_copy_(0, rows, positions)


def _snapshot_spec_positions(runner, indices):
    target = runner.req_states.num_computed_tokens.gpu
    rows = async_tensor_h2d(indices, target.device, torch.int64)
    # begin_batch already applies the exact producer on this compute stream.
    # Copy device counts, never the intentionally absent V4.1 CPU snapshot.
    return rows, target.index_select(0, rows)


def execute_round(runner, output, intermediate):
    execution = output.sawtooth_execution
    if execution.is_first_round:
        _admit(runner, output, execution.batch_id)
    steps = output.sawtooth_request_steps
    if steps is None or steps.keys() != output.num_scheduled_tokens.keys():
        raise RuntimeError("Sawtooth round has no immutable request input versions")
    runtime = runner.sawtooth_runtime
    states = runner.req_states
    spec_indices = [states.req_id_to_index[rid] for rid, step in steps.items() if step.async_spec]
    spec_positions = None
    if spec_indices:
        snapshots = getattr(runtime, "async_spec_positions", None)
        if snapshots is None:
            snapshots = runtime.async_spec_positions = {}
        if execution.is_first_round:
            snapshots[execution.batch_id] = _snapshot_spec_positions(runner, spec_indices)
        if execution.batch_id not in snapshots:
            raise RuntimeError("Async spec continuation lost its device input version")
        spec_positions = snapshots[execution.batch_id]
        if execution.is_last_round:
            del snapshots[execution.batch_id]
    overlap = runner.pp_handler.allow_prefill_overlap
    if overlap:
        runner.pp_handler.begin_round(execution.round_id, steps)
    batch_positions = overlap and runner.ascend_config.ascend_host_submit.batch_positions
    position_rows, position_values = [], []
    for rid, step in steps.items():
        index = states.req_id_to_index[rid]
        if output.num_scheduled_tokens[rid] != step.token_end - step.token_start or (
            not overlap
            and (
                runner.pp_handler.current_steps.get(rid) != step
                or states.num_computed_tokens_np[index] != step.token_start
            )
        ):
            raise RuntimeError("Sawtooth continuation input version changed")
        if overlap:
            # Each immutable chunk owns its input position. Group-local KV writes
            # and these device updates share the compute stream; no host wait.
            states.num_computed_tokens_np[index] = step.token_start
            states.num_computed_prefill_tokens[index] = min(step.token_start, states.prefill_len.np[index])
            if step.async_spec:
                # CPU metadata keeps native optimistic bounds; device lengths
                # come from the exact post-rejection per-batch snapshot below.
                continue
            if batch_positions:
                position_rows.append(index)
                position_values.append(step.token_start)
            else:
                states.num_computed_tokens.gpu[index].fill_(step.token_start)
    if batch_positions:
        _write_positions(states.num_computed_tokens.gpu, position_rows, position_values)
    if spec_positions is not None:
        rows, positions = spec_positions
        states.num_computed_tokens.gpu.index_copy_(0, rows, positions)
    runner.pp_handler.batch_id = execution.batch_id
    local_tokens = None
    caches = getattr(runtime, "sas_metadata_caches", None)
    if caches is not None:
        cache_key = (execution.batch_id, tuple(sorted(steps.items())))
        if execution.is_first_round:
            # A strict bound also protects exceptional/cancelled admission paths.
            limit = runtime.plan.config.max_live_batches or 2
            if len(caches) >= limit:
                caches.clear()
            caches[cache_key] = SawtoothSASCache(
                enable_prefill=runtime.plan.config.enable_sas_metadata_reuse,
                enable_decode=runtime.plan.config.enable_decode_sas_metadata_reuse,
                stream_fastpath=runner.ascend_config.ascend_host_submit.sas_stream_fastpath,
            )
        sas_cache = caches.get(cache_key)
    with runtime.activate(execution.round_id):
        split = getattr(output, "sawtooth_decode_graph_size", 0)
        if split:
            if not hasattr(runner.cudagraph_manager, "split_graph_size"):
                raise RuntimeError("Padded decode split requires a stage graph manager")
            runner.cudagraph_manager.split_graph_size = split
        carry = _StageCarry(runner.pp_handler)
        runner.pp_handler = carry
        runner._sawtooth_round = output
        runner._sawtooth_active = True
        if caches is not None:
            runner.model_state.sawtooth_sas_cache = sas_cache
        try:
            result = runner.execute_model(output, intermediate)
            pcp_manager = getattr(runner, "pcp_manager", None)
            if isinstance(result, IntermediateTensors) and pcp_manager is not None:
                # Native PP slices to this rank's real rows. PCP transports
                # the maximum local extent, including on an empty rank.
                if carry.output is not None:
                    result = carry.output
                local_tokens = pcp_manager.get_num_tokens_for_dispatch(
                    pcp_manager.global_batch.num_scheduled_tokens,
                    pcp_manager.global_batch.is_prefilling_np,
                )
        except BaseException:
            if caches is not None:
                caches.clear()
            raise
        finally:
            if caches is not None:
                runner.model_state.sawtooth_sas_cache = None
                if execution.is_last_round:
                    caches.pop(cache_key, None)
            if split:
                runner.cudagraph_manager.split_graph_size = 0
            runner.pp_handler = carry.handler
            runner._sawtooth_round = None
            runner._sawtooth_active = False
    if overlap:
        runner.pp_handler.complete_round(execution.round_id, steps)
    if execution.is_last_round:
        runner.pp_handler.sample_steps = steps
    if local_tokens is not None:
        return result[:local_tokens]
    return result


def execute_dummy(runner, output, **kwargs):
    result = None
    runtime = getattr(runner, "sawtooth_runtime", None)
    if runtime is None:
        runtime = runner.sawtooth_profile_runtime
    for round_id in range(runtime.plan.virtual_size):
        with runtime.activate(round_id):
            runner._sawtooth_active = True
            try:
                result = runner.execute_model(output, runner.intermediate_tensors, **kwargs)
            finally:
                runner._sawtooth_active = False
    return result
