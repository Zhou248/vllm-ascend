# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Align virtual KV capacity."""

from __future__ import annotations

from functools import wraps

from vllm.v1.core import kv_cache_planning as plan
from vllm.v1.engine import core
from vllm.v1.layered_pp.config import is_sawtooth_enabled

_plan = plan.plan_kv_cache


@wraps(_plan)
def plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
    if not is_sawtooth_enabled(vllm_config) or not global_kv_cache_groups:
        return _plan(vllm_config, layer_configs, available_memory, global_kv_cache_groups)
    cache = vllm_config.cache_config
    override = cache.num_gpu_blocks_override
    if override is not None:
        try:
            cache.num_gpu_blocks_override = override // 4 * 4
            return _plan(vllm_config, layer_configs, available_memory, global_kv_cache_groups)
        finally:
            cache.num_gpu_blocks_override = override
    builder = plan.get_kv_cache_config_builder(vllm_config)
    # Use the same stage projection as the upstream planner, before it
    # performs its null-block reservation, auto-fit and admission checks.
    width = len(layer_configs) // vllm_config.parallel_config.pipeline_parallel_size
    memory = list(available_memory)
    for rank in range(0, len(layer_configs), width):
        layers = frozenset(layer_configs[rank])
        groups = [group.for_layers(layers) for group in global_kv_cache_groups]
        stride = 4 * plan._pool_bytes_per_block_from_builder(builder, vllm_config, groups)
        if stride:
            for worker in range(rank, rank + width):
                memory[worker] -= memory[worker] % stride
    return _plan(vllm_config, layer_configs, memory, global_kv_cache_groups)


plan.plan_kv_cache = core.plan_kv_cache = plan_kv_cache
