# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integrate the round engine with the platform plugin before its first step."""

from __future__ import annotations

from functools import wraps

from vllm.config import VllmConfig
from vllm.v1.engine import core, input_processor

from vllm_ascend.sawtooth.compat import verify_vllm
from vllm_ascend.sawtooth.config import SawtoothConfig, is_sawtooth_enabled

_capacity = VllmConfig.max_concurrent_batches
_validate = input_processor.InputProcessor._validate_params
_init = core.EngineCore.__init__
_has_work = core.EngineCoreProc.has_work


def _max_concurrent_batches(self):
    cfg = SawtoothConfig.from_vllm_config(self)
    if cfg.enabled and cfg.max_live_batches is not None:
        return cfg.max_live_batches
    return _capacity.__get__(self, type(self))


@wraps(_validate)
def _validate_params(self, params, supported_tasks):
    if (
        isinstance(params, input_processor.SamplingParams)
        and params.structured_outputs is not None
        and is_sawtooth_enabled(self.vllm_config)
    ):
        raise input_processor.VLLMValidationError(
            "Structured output requests are not yet supported with sawtooth pipeline"
        )
    return _validate(self, params, supported_tasks)


def _bind_engine(self):
    config = self.vllm_config
    self.sawtooth_engine = None
    if not is_sawtooth_enabled(config):
        return
    verify_vllm()
    if not getattr(self.scheduler, "sawtooth_enabled", False):
        raise RuntimeError("The selected scheduler did not initialize sawtooth PP")
    from vllm_ascend.sawtooth.engine import SawtoothEngine

    if config.cache_config.enable_prefix_caching:
        prefix = self.prefix_hash_config
        self.request_block_hasher = core.kv_cache_utils.get_request_block_hasher(
            prefix.hash_block_size,
            core.get_hash_fn_by_name(prefix.hash_algo),
            prefix.num_lookahead_tokens,
            max_cached_prompt_tokens=131072,
        )
    self.sawtooth_engine = SawtoothEngine(self)
    self.step_fn = self.sawtooth_engine.step


@wraps(_init)
def _init_core(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    _bind_engine(self)


@wraps(_has_work)
def _has_pending(self):
    # A spawned EngineCoreProc can load general plugins inside stock __init__.
    if not hasattr(self, "sawtooth_engine"):
        _bind_engine(self)
    return _has_work(self) or bool(self.sawtooth_engine)


VllmConfig.max_concurrent_batches = _capacity.getter(_max_concurrent_batches)
input_processor.InputProcessor._validate_params = _validate_params
core.EngineCore.__init__ = _init_core
core.EngineCoreProc.has_work = _has_pending
