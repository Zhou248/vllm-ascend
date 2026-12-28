# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pure accounting for stage resources allocated before memory profiling."""

import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SawtoothMemoryBudget:
    legacy_non_kv: int
    total_consumed: int
    transient_peak_headroom: int
    non_kv: int

    @property
    def persistent_adjustment(self) -> int:
        return self.non_kv - self.legacy_non_kv


def sawtooth_memory_budget(profile: Any, profile_torch_peak: int) -> SawtoothMemoryBudget:
    """Include persistent allocations without adding weights/buffers twice.

    All fields are bytes from MemoryProfilingResult. The explicit peak is taken
    before graph capture; graphs belong to the subsequent warmup accounting.
    Retain the legacy estimate as a floor if device free-memory measurements
    under-report consumption. Older profiling results can reconstruct the total
    from the same snapshots instead of losing persistent allocations.
    """
    legacy = int(profile.non_torch_increase + profile.torch_peak_increase + profile.weights_memory)
    total = getattr(profile, "total_consumed", None)
    if total is None:
        total = profile.before_create.free_memory - profile.after_profile.free_memory
    total = int(total)
    headroom = max(0, int(profile_torch_peak) - int(profile.after_profile.torch_allocated))
    return SawtoothMemoryBudget(legacy, total, headroom, max(legacy, total + headroom))


def sawtooth_warmup_non_kv(profile_non_kv: int, graph_memory: int) -> int:
    """The saved pre-graph budget already includes all persistent resources."""
    return profile_non_kv + graph_memory


def local_stage_rows(config):
    """Opt-in bound for the tested PP2/PCP4 DSpark-3 topology only."""
    if os.getenv("SAW_V41_COMPACT") != "1":
        return None
    from vllm.config import CUDAGraphMode

    from vllm_ascend.utils import get_pcp_profile_num_tokens

    par, spec = config.parallel_config, config.speculative_config
    sched, cg = config.scheduler_config, config.compilation_config
    if (
        (
            par.pipeline_parallel_size,
            par.prefill_context_parallel_size,
            par.decode_context_parallel_size,
            par.tensor_parallel_size,
            par.data_parallel_size,
        )
        != (2, 4, 1, 1, 1)
        or not par.pcp_shard_decode_requests
        or spec is None
        or spec.method != "dspark"
        or spec.num_speculative_tokens != 3
        or spec.enable_adaptive_verification
        or config.model_config.enforce_eager
        or cg.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        or sched.max_num_batched_tokens not in (16384, 32768)
        or sched.max_num_seqs not in (192, 256, 384)
    ):
        return None
    rows = get_pcp_profile_num_tokens(config, sched.max_num_batched_tokens, sched.max_num_seqs)
    # Include explicit warmups and graph padding. Retain full allocation
    # for symbolic warmup grids whose maximum is not known here.
    sizes = list(cg.compile_sizes or []) + list(cg.cudagraph_capture_sizes or [])
    if not all(isinstance(n, int) for n in sizes):
        return None
    return min(sched.max_num_batched_tokens, max(rows, cg.max_cudagraph_capture_size or 0, *sizes))


def share_decode_pool(config):
    return os.getenv("SAW_V41_POOL") == "1" and local_stage_rows(config) is not None
