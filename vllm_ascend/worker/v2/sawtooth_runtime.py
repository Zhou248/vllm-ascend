# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent resources and scoped runner views for fixed sawtooth stages."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import get_pp_group
from vllm.sequence import IntermediateTensors

from vllm_ascend.worker.v2.input_batch import AscendInputBuffers
from vllm_ascend.worker.v2.sawtooth_graph import SawtoothAclGraphManager, make_stage_runner_view
from vllm_ascend.worker.v2.sawtooth_memory import local_stage_rows, share_decode_pool


@dataclass
class SawtoothStageResources:
    stage: Any
    model: Any
    view: Any
    input_buffers: AscendInputBuffers
    intermediate_tensors: IntermediateTensors | None
    manager: SawtoothAclGraphManager | None

    @property
    def model_state(self):
        return self.view.model_state


class SawtoothRunnerRuntime:
    """Graph-manager facade plus one persistent resource set per local group.

    ``activate(round_id)`` changes only runner references. Physical PP request
    admission, token broadcasts and final completion must remain outside this
    scope. The runner is single-threaded and submits all groups to its compute
    stream; transport streams only consume independently leased outputs.
    """

    _RUNNER_FIELDS = (
        "pcp_manager",
        "model",
        "model_state",
        "input_buffers",
        "intermediate_tensors",
        "attn_groups",
        "cudagraph_manager",
        "is_first_pp_rank",
        "is_last_pp_rank",
    )

    def __init__(self, runner, cudagraph_mode, decode_query_len, lora_capture_cases=None, varlen_decode=False):
        if runner.ubatch_runner is not None:
            raise ValueError("Sawtooth stage runtime does not yet support microbatch graph execution")
        self.runner = runner
        self.original_model = runner.model
        self.base_model_state = runner.model_state
        self.plan = self.original_model.sawtooth_plan
        if self.plan is None:
            raise ValueError("Sawtooth stage runtime requires a model with a fixed stage plan")
        parallel = runner.vllm_config.parallel_config
        reuse = (
            (self.plan.config.enable_sas_metadata_reuse or self.plan.config.enable_decode_sas_metadata_reuse)
            and parallel.pipeline_parallel_size == 2
            and parallel.prefill_context_parallel_size in (4, 8)
            and parallel.tensor_parallel_size == 1
        )
        self.sas_metadata_caches = {} if reuse else None
        self.pp_rank = get_pp_group().rank_in_group
        self.stages: dict[int, SawtoothStageResources] = {}
        self._active_round: int | None = None
        self._max_full_descs_to_capture = None
        self._capture_mem_samples = None
        profile_runtime = getattr(runner, "sawtooth_profile_runtime", None)
        if profile_runtime is not None and profile_runtime.plan.plan_id != self.plan.plan_id:
            raise ValueError("Profile and executable sawtooth stage plans differ")
        for stage in self.plan.local_stages(self.pp_rank):
            model = self.original_model.get_sawtooth_stage(stage.group_id)
            profile = profile_runtime.stages[stage.round_id] if profile_runtime is not None else None
            # Builders may register kernel warmup providers during allocation.
            with runner.jit_warmup_registry.activate():
                view = make_stage_runner_view(
                    runner,
                    stage,
                    model,
                    model_state=profile.model_state if profile else None,
                )
            if profile is not None:
                input_buffers = profile.input_buffers
                intermediate = profile.intermediate_tensors
            else:
                input_buffers, intermediate = self._allocate_stage_inputs(stage)
                if intermediate is not None and not intermediate.tensors:
                    raise ValueError(f"Empty incoming carry schema for sawtooth group {stage.group_id}")
            if runner.pcp_manager is not None:
                from vllm.v1.worker.gpu.pcp_manager import maybe_build_pcp_manager

                view.pcp_manager = maybe_build_pcp_manager(
                    runner.vllm_config,
                    runner.device,
                    runner.supports_mm_inputs,
                    runner.block_tables,
                    cls=runner.pcp_manager_cls,
                )
                view.pcp_manager.set_runner_state(runner.vllm_config, runner.kv_cache_config, input_buffers)
                if getattr(runner, "speculator", None) is not None:
                    view.pcp_manager.set_speculator(runner.speculator)
                view.model_state.pcp_manager = view.pcp_manager
                view.pcp_manager.retain_prefill_replay_segments = (
                    getattr(view.model_state, "decoder_replay_state", None) is not None
                    and parallel.data_parallel_size == 1
                )
            # Only the allocator pool is shared. Handles, descriptors, graph
            # outputs and input addresses remain owned by individual stages.
            if self.stages and share_decode_pool(runner.vllm_config):
                view.saw_shared_pool = self.stages[0].manager.pool
            manager = SawtoothAclGraphManager(
                runner.vllm_config,
                runner.device,
                cudagraph_mode,
                decode_query_len,
                view,
                stage=stage,
                plan_version=self.plan.plan_id,
                model=model,
                lora_capture_cases=lora_capture_cases,
                varlen_decode=varlen_decode,
            )
            self.stages[stage.round_id] = SawtoothStageResources(
                stage, model, view, input_buffers, intermediate, manager
            )
        self.refresh_shared_state()

    def _allocate_stage_inputs(self, stage):
        runner = self.runner
        inputs = AscendInputBuffers(runner.max_num_reqs, runner.max_num_tokens, runner.device)
        carry = None
        if not stage.is_first:
            # Incoming tensors belong to the preceding global group.
            rows = local_stage_rows(runner.vllm_config) or runner.max_num_tokens
            schema = self.original_model.get_sawtooth_carry_schema(stage.group_id - 1, rows)
            carry = IntermediateTensors(
                {name: torch.zeros(shape, dtype=dtype, device=runner.device) for name, (shape, dtype) in schema.items()}
            )
        return inputs, carry

    @property
    def stage_states(self):
        """New request lifecycle updates must reach each of these states once."""
        return tuple(resource.model_state for resource in self.stages.values())

    @property
    def _last_manager(self):
        return self.stages[self.plan.virtual_size - 1].manager

    def __getattr__(self, name):
        # This facade is only used outside active group execution. Inside
        # activate the runner directly holds the exact group's manager.
        return getattr(self._last_manager, name)

    @property
    def _capture_descs(self):
        result = {}
        for resource in self.stages.values():
            for mode, descs in resource.manager._capture_descs.items():
                result.setdefault(mode, []).extend(descs)
        return result

    def needs_capture(self):
        return any(resource.manager.needs_capture() for resource in self.stages.values())

    def captured_token_counts(self):
        sizes = [set(resource.manager.captured_token_counts()) for resource in self.stages.values()]
        return sorted(set.intersection(*sizes)) if sizes else []

    def refresh_shared_state(self):
        """Bind controllers installed after the graph-manager factory returns.

        Attention/build buffers are never copied. In particular the base state
        gets its metadata executor later in Ascend.initialize_kv_cache, so each
        group creates its own executor lazily before capture or first use.
        """
        for resource in self.stages.values():
            state = resource.model_state
            state.kv_cache_config = self.runner.kv_cache_config
            state.kvpp_runtime = getattr(self.base_model_state, "kvpp_runtime", None)
            state.kvpp_is_dummy_run = getattr(self.base_model_state, "kvpp_is_dummy_run", False)
            state._offload_live_req_ids = self.runner.req_states.req_id_to_index
            source_metadata = getattr(self.base_model_state, "device_metadata", None)
            if source_metadata is not None and getattr(state, "device_metadata", None) is None:
                state.device_metadata = type(source_metadata)()

    @contextmanager
    def activate(self, round_id):
        if round_id not in self.stages:
            raise ValueError(f"Invalid sawtooth round {round_id}")
        if self._active_round is not None:
            raise RuntimeError("Sawtooth runner stage scopes cannot be nested")
        self.refresh_shared_state()
        resource = self.stages[round_id]
        runner = self.runner
        missing = object()
        previous = {name: getattr(runner, name, missing) for name in self._RUNNER_FIELDS}
        # _dummy_run sets these on the physical runner's input buffers before
        # execute_dummy selects a group. Preserve the same query semantics.
        flags = ("dummy_num_tokens", "profile_cpp")
        previous_flags = {name: getattr(resource.input_buffers, name, missing) for name in flags}
        selected = {
            "pcp_manager": getattr(resource.view, "pcp_manager", None),
            "model": resource.model,
            "model_state": resource.model_state,
            "input_buffers": resource.input_buffers,
            "intermediate_tensors": resource.intermediate_tensors,
            "attn_groups": resource.view.attn_groups,
            "cudagraph_manager": resource.manager,
            "is_first_pp_rank": resource.stage.is_first,
            "is_last_pp_rank": resource.stage.is_last,
        }
        self._active_round = round_id
        try:
            for name in flags:
                if hasattr(runner.input_buffers, name):
                    setattr(resource.input_buffers, name, getattr(runner.input_buffers, name))
            for name, value in selected.items():
                setattr(runner, name, value)
            with resource.manager.activate() if resource.manager is not None else nullcontext():
                yield resource
        finally:
            for name, value in previous.items():
                if value is missing:
                    delattr(runner, name)
                else:
                    setattr(runner, name, value)
            for name, value in previous_flags.items():
                if value is not missing:
                    setattr(resource.input_buffers, name, value)
                elif hasattr(resource.input_buffers, name):
                    delattr(resource.input_buffers, name)
            self._active_round = None

    def capture(self, original_model, *args, **kwargs):
        if original_model is not self.original_model:
            raise ValueError("Sawtooth capture facade received a different root model")
        self.refresh_shared_state()
        # Forward only capture options. Buffer/state arguments from the root
        # runner belong to physical PP and must never enter a stage capture.
        capture_options = {
            name: kwargs[name]
            for name in (
                "has_lora",
                "use_aux_hidden_state_outputs",
                "lora_capture_hook",
                "progress_bar_desc",
            )
            if name in kwargs
        }
        for round_id, resource in self.stages.items():
            resource.manager._max_full_descs_to_capture = self._max_full_descs_to_capture
            resource.manager._capture_mem_samples = self._capture_mem_samples
            with self.activate(round_id):
                pcp_manager = getattr(resource.view, "pcp_manager", None)
                capture_inputs = pcp_manager.input_buffers if pcp_manager is not None else resource.input_buffers
                resource.manager.capture(
                    resource.model,
                    resource.model_state,
                    capture_inputs,
                    resource.intermediate_tensors,
                    self.runner.block_tables,
                    resource.view.attn_groups,
                    self.runner.kv_cache_config,
                    pcp_manager=pcp_manager,
                    **capture_options,
                )
                replay_state = getattr(resource.model_state, "decoder_replay_state", None)
                replay = getattr(replay_state, "layers", None)
                capture_compact = getattr(replay, "capture_compact_graphs", None)
                if capture_compact is not None and self._capture_mem_samples is None:
                    capture_compact()

        # Upstream captures the draft immediately after this facade returns.
        # Keep its state bound to the terminal virtual stage, not the physical
        # runner view restored by activate(). Target and draft graph identities
        # and scratch buffers remain separate.
        if self.plan.config.enable_dspark_draft_graph:
            terminal = self.stages[self.plan.virtual_size - 1]
            speculator = self.runner.speculator
            if terminal.stage.is_last:
                if speculator is None or not hasattr(speculator, "bind_sawtooth_graph_inputs"):
                    raise RuntimeError("Missing DSpark terminal-stage graph adapter")
                speculator.bind_sawtooth_graph_inputs(terminal, self.runner)
            elif speculator is not None:
                raise RuntimeError("Draft graph must be owned by the final PP stage")


class SawtoothProfileRuntime(SawtoothRunnerRuntime):
    """Pre-KV stage resources, reused by the executable runtime after profiling.

    Only skip-attention profile runs may use this scope. No graph manager,
    metadata builder or KV cache is available until initialize_kv_cache.
    """

    def __init__(self, runner):
        self.runner = runner
        self.original_model = runner.model
        self.base_model_state = runner.model_state
        self.plan = runner.model.sawtooth_plan
        self.pp_rank = get_pp_group().rank_in_group
        self.stages = {}
        self._active_round = None
        for stage in self.plan.local_stages(self.pp_rank):
            model = self.original_model.get_sawtooth_stage(stage.group_id)
            with set_current_vllm_config(runner.vllm_config):
                state = type(self.base_model_state)(runner.vllm_config, model, runner.encoder_cache, runner.device)
            inputs, carry = self._allocate_stage_inputs(stage)
            view = SimpleNamespace(model_state=state, attn_groups=[])
            self.stages[stage.round_id] = SawtoothStageResources(stage, model, view, inputs, carry, None)
            if carry is not None and local_stage_rows(runner.vllm_config) is not None:
                # Physical PP1 dummy setup slices the first local input. Real
                # execution always switches to the selected stage via activate().
                if stage.round_id == 0 and not runner.is_first_pp_rank:
                    runner.intermediate_tensors = carry
                print(
                    "COMPACT_STAGE",
                    stage.group_id,
                    carry["hidden_states"].shape[0],
                    sum(t.numel() * t.element_size() for t in carry.tensors.values()),
                    flush=True,
                )

    def refresh_shared_state(self):
        for resource in self.stages.values():
            resource.model_state.kvpp_runtime = getattr(self.base_model_state, "kvpp_runtime", None)


def create_profile_runtime(runner):
    """Call after load_model, before profile_run, to reserve all stage buffers."""
    return SawtoothProfileRuntime(runner)
