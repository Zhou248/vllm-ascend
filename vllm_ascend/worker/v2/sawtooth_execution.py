# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runner-side logical admission and fixed virtual-stage execution."""

import torch
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm_ascend.sawtooth.pp_handler import KeyedPPHandler

from vllm_ascend.worker.v2.sawtooth_metadata import SawtoothSASCache


def _admit(runner, output, batch_id):
    if not isinstance(runner.pp_handler, KeyedPPHandler):
        runner.pp_handler = KeyedPPHandler(runner.pp_handler)
        runner.pp_handler.allow_prefill_overlap = runner.sawtooth_runtime.plan.config.enable_prefill_chunk_overlap
    cleanup = output.finished_req_ids | set(output.preempted_req_ids or ())
    # A resumed/streaming NewRequestData replaces an old worker allocation even
    # when it is re-added in this same command. Consume its old dependency first.
    cleanup |= {data.req_id for data in output.scheduled_new_reqs if data.req_id in runner.pp_handler.current_steps}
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
    # Only admission produces staged sampler parameters. Calling add_requests
    # with an empty list still flushes every static sampler UVA buffer upstream;
    # on Ascend's fallback this copies unchanged parameters to the device.
    # Sampled-token state and per-stage writes remain independent below.
    if output.scheduled_new_reqs:
        runner.add_requests(output)
    runner.update_requests(output)
    runner.block_tables.apply_staged_writes()

    runtime = getattr(runner, "sawtooth_runtime", None)
    if runtime is not None:
        for state in runtime.stage_states:
            for req_id in output.finished_req_ids | set(output.preempted_req_ids or ()):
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
    # Fresh staging tensors: never overwrite storage still used by another round.
    # The pinned allocator tracks asynchronous copies; no device-to-host reads.
    pinned = target.device.type == "npu"
    rows = torch.tensor(indices, dtype=torch.int64, pin_memory=pinned)
    positions = torch.tensor(values, dtype=target.dtype, pin_memory=pinned)
    rows = rows.to(device=target.device, non_blocking=True)
    positions = positions.to(device=target.device, non_blocking=True)
    target.index_copy_(0, rows, positions)


def _snapshot_spec_positions(runner, steps):
    indices = [
        runner.req_states.req_id_to_index[rid]
        for rid, step in steps.items() if step.async_spec
    ]
    if not indices:
        return None
    target = runner.req_states.num_computed_tokens.gpu
    rows = torch.tensor(
        indices, dtype=torch.int64, pin_memory=target.device.type == "npu"
    ).to(device=target.device, non_blocking=True)
    # begin_batch already applies the exact producer on this compute stream.
    # Copy device counts, never the intentionally absent V4.1 CPU snapshot.
    return rows, target.index_select(0, rows)


def execute_round(runner, output, intermediate):
    execution = output.sawtooth_execution
    if execution.is_first_round:
        _admit(runner, output, execution.batch_id)
    steps = output.sawtooth_request_steps
    spec_positions = None
    if steps and any(step.async_spec for step in steps.values()):
        snapshots = getattr(runner.sawtooth_runtime, "async_spec_positions", None)
        if snapshots is None:
            snapshots = runner.sawtooth_runtime.async_spec_positions = {}
        if execution.is_first_round:
            snapshots[execution.batch_id] = _snapshot_spec_positions(runner, steps)
        if execution.batch_id not in snapshots:
            raise RuntimeError("Async spec continuation lost its device input version")
        spec_positions = snapshots[execution.batch_id]
        if execution.is_last_round:
            snapshots.pop(execution.batch_id)
    if steps is None or set(steps) != set(output.num_scheduled_tokens):
        raise RuntimeError("Sawtooth round has no immutable request input versions")
    overlap = runner.pp_handler.allow_prefill_overlap
    if overlap:
        runner.pp_handler.begin_round(execution.round_id, steps)
    batch_positions = overlap and runner.ascend_config.ascend_host_submit.batch_positions
    position_rows, position_values = [], []
    for rid, step in steps.items():
        index = runner.req_states.req_id_to_index[rid]
        if output.num_scheduled_tokens[rid] != step.token_end - step.token_start or (
            not overlap
            and (
                runner.pp_handler.current_steps.get(rid) != step
                or runner.req_states.num_computed_tokens_np[index] != step.token_start
            )
        ):
            raise RuntimeError("Sawtooth continuation input version changed")
        if overlap:
            # Each immutable chunk owns its input position. Group-local KV writes
            # and these device updates share the compute stream; no host wait.
            runner.req_states.num_computed_tokens_np[index] = step.token_start
            runner.req_states.num_computed_prefill_tokens[index] = min(
                step.token_start, runner.req_states.prefill_len.np[index]
            )
            if step.async_spec:
                # CPU metadata keeps native optimistic bounds; device lengths
                # come from the exact post-rejection per-batch snapshot below.
                continue
            if batch_positions:
                position_rows.append(index)
                position_values.append(step.token_start)
            else:
                runner.req_states.num_computed_tokens.gpu[index].fill_(step.token_start)
    if batch_positions:
        _write_positions(
            runner.req_states.num_computed_tokens.gpu,
            position_rows,
            position_values,
        )
    if spec_positions is not None:
        rows, positions = spec_positions
        runner.req_states.num_computed_tokens.gpu.index_copy_(0, rows, positions)
    runner.pp_handler.batch_id = execution.batch_id
    runtime = runner.sawtooth_runtime
    local_tokens = None
    caches = getattr(runtime, "sas_metadata_caches", None)
    cache_key = (execution.batch_id, tuple(sorted(steps.items())))
    sas_cache = None
    if caches is not None:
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
        runner._sawtooth_skip_lifecycle = True
        runner._sawtooth_active = True
        if caches is not None:
            runner.model_state.sawtooth_sas_cache = sas_cache
        try:
            result = runner.execute_model(output, intermediate)
            pcp_manager = getattr(runner, "pcp_manager", None)
            if isinstance(result, IntermediateTensors) and pcp_manager is not None:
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
            runner._sawtooth_skip_lifecycle = False
            runner._sawtooth_active = False
    if overlap:
        runner.pp_handler.complete_round(execution.round_id, steps)
    if execution.is_last_round:
        runner.pp_handler.sample_steps = steps
    if isinstance(result, IntermediateTensors):
        num_tokens = local_tokens if local_tokens is not None else output.total_num_scheduled_tokens
        return IntermediateTensors({name: value[:num_tokens] for name, value in result.tensors.items()})
    return result


def complete_sample(runner):
    runner.pp_handler.complete_sample()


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
