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

_num_blocks = plan.may_override_num_blocks
_plan = plan.get_kv_cache_configs
_hash = kv.get_request_block_hasher


def may_override_num_blocks(vllm_config, num_blocks):
    count = _num_blocks(vllm_config, num_blocks)
    return count // 4 * 4 if is_sawtooth_enabled(vllm_config) else count


@wraps(_plan)
def get_kv_cache_configs(vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups):
    if is_sawtooth_enabled(vllm_config):
        override = vllm_config.cache_config.num_gpu_blocks_override
        if override is not None:
            # Keep the config identity used by backend builders. All startup
            # capacity checks must see the same aligned count, even on errors.
            cache = vllm_config.cache_config
            try:
                cache.num_gpu_blocks_override = override // 4 * 4
                return _plan(vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups)
            finally:
                cache.num_gpu_blocks_override = override
        else:
            builder = plan.get_kv_cache_config_builder(vllm_config)
            available_memory = list(available_memory)
            for rank, spec in enumerate(kv_cache_specs):
                groups = plan._project_kv_cache_groups_to_worker(global_kv_cache_groups, spec)
                if groups:
                    stride = plan._pool_bytes_per_block_from_builder(builder, vllm_config, groups)
                    available_memory[rank] = available_memory[rank] // (4 * stride) * (4 * stride)
    return _plan(vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups)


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


plan.may_override_num_blocks = may_override_num_blocks
plan.get_kv_cache_configs = core.get_kv_cache_configs = get_kv_cache_configs
kv.get_request_block_hasher = core.get_request_block_hasher = get_request_block_hasher
