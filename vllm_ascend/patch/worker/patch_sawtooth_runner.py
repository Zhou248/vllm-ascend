# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V2 round execution after request admission.

The upstream entry point unconditionally advances request state. Virtual
rounds share one lifecycle and use raw inter-stage rows with graph padding.
Resolve dispatch through the upstream module to retain Ascend overrides.
"""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.v1.worker.gpu import model_runner as upstream

from vllm_ascend.sawtooth.input_plan import get_cpu_input_plan
from vllm_ascend.sawtooth.pp_handler import copy_stage_inputs

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import ModelRunnerOutput, SchedulerOutput

_runner = upstream.GPUModelRunner
_execute = _runner.execute_model
_gather = _runner.gather_batch_req_state


def gather_batch_req_state(
    self, scheduler_output: SchedulerOutput, dummy_run: bool
) -> tuple[upstream.BatchReqState | None, int | None]:
    cpu_plan = None if dummy_run else get_cpu_input_plan(scheduler_output, self.decode_query_len)
    if cpu_plan is None:
        return _gather(self, scheduler_output, dummy_run)
    num_tokens_per_req = scheduler_output.num_scheduled_tokens
    num_reqs = len(num_tokens_per_req)
    num_toks = scheduler_output.total_num_scheduled_tokens
    max_query_len = max(num_tokens_per_req.values())
    draft_tokens = scheduler_output.scheduled_spec_decode_tokens
    req_ids = list(cpu_plan[0])
    num_scheduled_tokens = np.asarray(cpu_plan[1], dtype=np.int32)
    idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
    idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
    prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
    num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[idx_mapping_np]
    is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
    has_prefill = bool(is_prefilling_np.any())
    max_seq_len_np = None
    if self.use_pp and has_prefill:
        max_seq_len_np = self.req_states.max_seq_len[idx_mapping_np]
    num_draft_tokens_np = None
    if draft_tokens:
        num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
        num_draft_tokens_np = np.fromiter(num_drafts_iter, dtype=np.int32, count=num_reqs)
        if self.adaptive_verification is not None:
            num_toks = self.adaptive_verification.get_num_tokens(num_tokens_per_req, draft_tokens)
    prefill_runs_as_decode_np = None
    decode_graph_eligible = not has_prefill
    if has_prefill and self.pcp_manager is None:
        num_new_tokens = num_scheduled_tokens
        if num_draft_tokens_np is not None:
            num_new_tokens = num_new_tokens - num_draft_tokens_np
        one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)
        prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
        decode_graph_eligible = bool((prefill_runs_as_decode_np | ~is_prefilling_np).all())
    batch_state = upstream.BatchReqState(
        req_ids=req_ids,
        num_scheduled_tokens=num_scheduled_tokens,
        num_tokens=num_toks,
        num_draft_tokens_np=num_draft_tokens_np,
        idx_mapping_np=idx_mapping_np,
        prefill_len_np=prefill_len_np,
        num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
        is_prefilling_np=is_prefilling_np,
        has_prefill=has_prefill,
        prefill_runs_as_decode_np=prefill_runs_as_decode_np,
        decode_graph_eligible=decode_graph_eligible,
        max_seq_len_np=max_seq_len_np,
    )
    return (
        batch_state,
        upstream.get_uniform_decode_token_count(num_reqs, num_toks, max_query_len, decode_graph_eligible),
    )


@torch.inference_mode()
def _execute_round(
    self,
    scheduler_output: SchedulerOutput,
    intermediate_tensors: upstream.IntermediateTensors | None = None,
    dummy_run: bool = False,
    skip_attn_for_dummy_run: bool = False,
    is_profile: bool = False,
    context_len: int = 0,
    num_dummy_reqs: int | None = None,
    valid_dummy_state_slots: bool = False,
    randomize_inputs: bool = False,
) -> ModelRunnerOutput | upstream.IntermediateTensors | None:
    num_reqs = len(scheduler_output.num_scheduled_tokens)
    num_toks = scheduler_output.total_num_scheduled_tokens
    max_query_len: int | None = max(scheduler_output.num_scheduled_tokens.values())
    batch_req_state, uniform_tok_count = self.gather_batch_req_state(scheduler_output, dummy_run)
    if batch_req_state is not None:
        num_toks = batch_req_state.num_tokens
        if not batch_req_state.decode_graph_eligible:
            max_query_len = None
        if self.pcp_manager is not None:
            num_toks = self.pcp_manager.get_num_tokens_for_dispatch(
                batch_req_state.num_scheduled_tokens, batch_req_state.is_prefilling_np
            )
    # Profile and capture call the unmodified runner through execute_dummy.
    # A real virtual round may never accidentally enter the dummy path.
    if dummy_run or self.lora_config:
        raise RuntimeError("Invalid dummy or LoRA request in a virtual pipeline round")
    if self.dp_size != 1 or self.dcp_size > 1 or self.ubatch_runner is not None:
        raise RuntimeError("Virtual pipeline rounds require DP1 without DCP or DBO")
    skip_compiled = self.is_encoder_decoder and bool(scheduler_output.scheduled_encoder_inputs)
    split_graph_size = getattr(scheduler_output, "sawtooth_decode_graph_size", 0)
    if split_graph_size and (
        is_profile
        or uniform_tok_count != 1
        or (batch_req_state is None)
        or batch_req_state.has_prefill
        or (num_reqs > split_graph_size)
    ):
        raise RuntimeError("Invalid padded decode split graph dispatch")
    batch_desc, dp_sync_state = upstream.dispatch_cg_and_sync_dp(
        self.cudagraph_manager,
        split_graph_size or num_reqs,
        split_graph_size or num_toks,
        uniform_tok_count,
        self.dp_size,
        self.dp_rank,
        max_query_len=max_query_len,
        need_eager=is_profile or skip_compiled,
        num_active_loras=0,
        parallel_config=self.parallel_config,
        allow_ubatching=False,
        uniform_decode=uniform_tok_count == self.decode_query_len,
        allow_skip_drafts=scheduler_output.skip_drafts,
    )
    if split_graph_size and (
        batch_desc.cg_mode != upstream.CUDAGraphMode.FULL
        or batch_desc.num_tokens != split_graph_size
        or batch_desc.num_reqs != split_graph_size
    ):
        raise RuntimeError("Padded decode split requires its exact captured graph")
    if batch_desc.num_tokens == 0:
        empty_output = self.kv_connector.no_forward(scheduler_output)
        return self._merge_ec_connector_no_forward(scheduler_output, empty_output)
    assert batch_req_state is not None
    cudagraph_stats = upstream.make_cudagraph_stats(batch_desc, num_toks, batch_req_state.decode_graph_eligible)
    if batch_desc.num_ubatches > 1:
        raise RuntimeError("Unexpected DP microbatch descriptor for a virtual round")
    input_batch = self.prepare_inputs(scheduler_output, batch_req_state, batch_desc, 0)
    block_tables, slot_mappings = self.prepare_attn(input_batch)
    self.model_state.preprocess_state(
        input_batch, block_tables, self.kv_cache_config, self.req_states.num_computed_tokens.gpu
    )
    assert block_tables is not None and slot_mappings is not None
    slot_mappings_by_layer = upstream.build_slot_mappings_by_layer(slot_mappings, self.kv_cache_config)
    attn_metadata = self.model_state.prepare_attn(
        input_batch,
        batch_desc.cg_mode,
        block_tables,
        slot_mappings,
        self.attn_groups,
        self.kv_cache_config,
        for_capture=False,
    )
    input_ids = input_batch.input_ids
    inputs_embeds = None
    ec_connector_output = None
    if self.uses_inputs_embeds and self.is_first_pp_rank:
        with self.ec_connector.maybe_get_output(scheduler_output) as ec_connector_output:
            inputs_embeds = self.model_state.prepare_inputs_embeds(
                scheduler_output.scheduled_encoder_inputs, input_batch, self.req_states
            )
        if inputs_embeds is not None and (not upstream.requires_raw_input_tokens(self.model)):
            input_ids = None
    model_inputs = {
        "input_ids": input_ids,
        "positions": input_batch.positions,
        "inputs_embeds": inputs_embeds,
        "intermediate_tensors": None,
        **self.model_state.prepare_inputs(input_batch, self.req_states),
    }
    if not self.is_first_pp_rank:
        if not upstream.requires_raw_input_tokens(self.model):
            model_inputs["input_ids"] = None
        model_inputs["inputs_embeds"] = None
        assert intermediate_tensors is not None
        assert self.intermediate_tensors is not None
        n = input_batch.num_tokens_after_padding
        new_tensors = copy_stage_inputs(self.intermediate_tensors, intermediate_tensors, n)
        model_inputs["intermediate_tensors"] = upstream.IntermediateTensors(new_tensors)
        del intermediate_tensors
    self.eplb.prepare_forward(self.model_config, input_batch.num_tokens, None, input_batch.has_prefill)
    self.step_timing.record_batch(input_batch, batch_desc.cg_mode == upstream.CUDAGraphMode.FULL)
    self.step_timing.forward_start()
    if batch_desc.cg_mode == upstream.CUDAGraphMode.FULL:
        assert self.cudagraph_manager is not None
        self.kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
        model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
    else:
        batch_descriptor = upstream.BatchDescriptor(
            num_tokens=input_batch.num_tokens_after_padding, num_active_loras=batch_desc.num_active_loras
        )
        with upstream.set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=input_batch.num_tokens_after_padding,
            cudagraph_runtime_mode=batch_desc.cg_mode,
            num_tokens_across_dp=dp_sync_state and dp_sync_state.num_tokens_across_dp,
            batch_descriptor=batch_descriptor,
            ubatch_slices=None,
            slot_mapping=slot_mappings_by_layer,
            skip_compiled=skip_compiled,
            is_padding=input_batch.is_padding,
        ):
            self.kv_connector.pre_forward(scheduler_output, input_batch)
            if batch_desc.cg_mode == upstream.CUDAGraphMode.PIECEWISE:
                assert self.cudagraph_manager is not None
                model_output = self.cudagraph_manager.run_pw_graph(self.model, model_inputs)
            else:
                model_output = self.model(**model_inputs)
    self.kv_connector.finish_forward()
    if self.is_last_pp_rank:
        if self.use_aux_hidden_state_outputs:
            assert isinstance(model_output, tuple)
            hidden_states, aux_hidden_states = model_output
        else:
            assert isinstance(model_output, torch.Tensor)
            hidden_states = model_output
            aux_hidden_states = None
        output_intermediate_tensors = None
    else:
        assert isinstance(model_output, upstream.IntermediateTensors)
        hidden_states = None
        aux_hidden_states = None
        output_intermediate_tensors = model_output
    finished_req_ids = scheduler_output.finished_req_ids
    skip_drafts = dp_sync_state.skip_drafts if dp_sync_state is not None else scheduler_output.skip_drafts
    self.execute_model_state = upstream.ExecuteModelState(
        input_batch=input_batch,
        attn_metadata=attn_metadata,
        slot_mappings_by_layer=slot_mappings_by_layer,
        hidden_states=hidden_states,
        aux_hidden_states=aux_hidden_states,
        dp_sync_state=dp_sync_state,
        finished_req_ids=finished_req_ids,
        ec_connector_output=ec_connector_output,
        cudagraph_stats=cudagraph_stats,
        num_spec_tokens_to_schedule=0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule,
    )
    if not self.is_last_pp_rank:
        assert output_intermediate_tensors is not None
        assert self.pp_handler is not None
        return self.pp_handler.relay_aux_hidden_states(
            model_inputs["intermediate_tensors"], output_intermediate_tensors
        )
    return None


@wraps(_execute)
def execute_model(self, scheduler_output, *args, **kwargs):
    if not getattr(self, "_sawtooth_skip_lifecycle", False):
        if getattr(scheduler_output, "sawtooth_decode_graph_size", 0):
            raise RuntimeError("Invalid padded decode split graph dispatch")
        return _execute(self, scheduler_output, *args, **kwargs)
    if not getattr(self, "_sawtooth_active", False):
        raise RuntimeError("Missing active virtual round")
    return _execute_round(self, scheduler_output, *args, **kwargs)


_runner.gather_batch_req_state = gather_batch_req_state
_runner.execute_model = execute_model
