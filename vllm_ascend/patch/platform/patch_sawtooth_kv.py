# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Align virtual KV capacity and reuse bounded plain prompt hashes."""

from __future__ import annotations

from copy import copy
from functools import wraps

from vllm.v1.core import kv_cache_planning as plan
from vllm.v1.core import kv_cache_utils as kv
from vllm.v1.engine import core

from vllm_ascend.sawtooth.config import is_sawtooth_enabled

_plan = plan.plan_kv_cache
_hash = kv.get_request_block_hasher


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


def get_request_block_hasher(
    hash_block_size, caching_hash_fn, num_hash_lookahead_tokens=0, *, max_cached_prompt_tokens=0
):
    native = _hash(hash_block_size, caching_hash_fn, num_hash_lookahead_tokens)
    limit = max_cached_prompt_tokens // hash_block_size * hash_block_size
    if limit <= 0 or num_hash_lookahead_tokens:
        return native
    snapshot = None

    def compute(request):
        nonlocal snapshot
        if (
            request.block_hashes
            or request.num_tokens < hash_block_size
            or request.prompt_token_ids is None
            or request.mm_features
            or request.lora_request is not None
            or request.prompt_embeds is not None
            or request.prompt_is_token_ids is not None
        ):
            return native(request)
        key = (kv.NONE_HASH, request.cache_salt)
        prior = snapshot
        tokens = request.all_token_ids
        shared = 0
        if prior is not None and prior[0] == key:
            old = prior[1]
            end = min(len(old), request.num_tokens)
            while shared + 4096 <= end and old[shared : shared + 4096] == tokens[shared : shared + 4096]:
                shared += 4096
            while shared < end and old[shared] == tokens[shared]:
                shared += 1
        count = shared // hash_block_size
        if count:
            # Supply a private prefix to the native incremental hasher.
            view = copy(request)
            view.block_hashes = list(prior[2][:count])
            hashes = view.block_hashes + native(view)
        else:
            hashes = native(request)
        count = min(request.num_prompt_tokens, limit) // hash_block_size
        if count:
            snapshot = (key, tokens[: count * hash_block_size], tuple(hashes[:count]))
        return hashes

    return compute


plan.plan_kv_cache = core.plan_kv_cache = plan_kv_cache
kv.get_request_block_hasher = core.get_request_block_hasher = get_request_block_hasher
