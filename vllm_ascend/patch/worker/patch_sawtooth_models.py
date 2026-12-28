# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Construct only the local layers while keeping checkpoint indices stable."""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps

from vllm.model_executor.models import qwen2, qwen3, qwen3_moe, utils

from vllm_ascend.sawtooth.config import get_sawtooth_plan
from vllm_ascend.sawtooth.model import SawtoothModelMixin, decoder_carry_schema, forward_sawtooth_decoder, make_layers

_plan = ContextVar("sawtooth_qwen_plan", default=None)


def _qwen_layers(num_hidden_layers, layer_fn, prefix):
    return make_layers(num_hidden_layers, layer_fn, prefix, sawtooth_plan=_plan.get())


def _bind_decoder(cls):
    init, forward = cls.__init__, cls.forward

    @wraps(init)
    def initialize(self, *, vllm_config, **kwargs):
        config = vllm_config.model_config
        self.sawtooth_plan = get_sawtooth_plan(vllm_config, config.hf_text_config.num_hidden_layers)
        self.sawtooth_dtype = config.dtype
        token = _plan.set(self.sawtooth_plan)
        try:
            init(self, vllm_config=vllm_config, **kwargs)
        finally:
            _plan.reset(token)

    @wraps(forward)
    def guarded_forward(self, *args, **kwargs):
        if self.sawtooth_plan is not None:
            raise RuntimeError("Sawtooth execution requires a fixed stage callable")
        return forward(self, *args, **kwargs)

    cls.__init__ = initialize
    cls.forward = guarded_forward
    cls.forward_sawtooth_stage = forward_sawtooth_decoder
    cls.get_sawtooth_carry_schema = decoder_carry_schema


def _bind_head(cls):
    init = cls.__init__

    @wraps(init)
    def initialize(self, *, vllm_config, **kwargs):
        init(self, vllm_config=vllm_config, **kwargs)
        self.init_sawtooth_stages(vllm_config)

    cls.__init__ = initialize
    cls.init_sawtooth_stages = SawtoothModelMixin.init_sawtooth_stages
    cls.get_sawtooth_stage = SawtoothModelMixin.get_sawtooth_stage
    cls.get_sawtooth_moe_layers = SawtoothModelMixin.get_sawtooth_moe_layers
    cls.get_sawtooth_moe_mapping = SawtoothModelMixin.get_sawtooth_moe_mapping
    cls.get_sawtooth_carry_schema = SawtoothModelMixin.get_sawtooth_carry_schema


def update_physical_experts_metadata(self, num_physical_experts: int, num_local_physical_experts: int) -> None:
    assert self.num_local_physical_experts == num_local_physical_experts
    self.num_physical_experts = num_physical_experts
    self.num_local_physical_experts = num_local_physical_experts
    self.num_redundant_experts = num_physical_experts - self.num_logical_experts
    for layer in self.model.layers:
        if isinstance(layer, utils.PPMissingLayer):
            continue
        if isinstance(layer.mlp, qwen3_moe.Qwen3MoeSparseMoeBlock):
            moe = layer.mlp
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


qwen2.make_layers = qwen3_moe.make_layers = _qwen_layers
_bind_decoder(qwen2.Qwen2Model)
_bind_decoder(qwen3_moe.Qwen3MoeModel)
_bind_head(qwen2.Qwen2ForCausalLM)
_bind_head(qwen3.Qwen3ForCausalLM)
_bind_head(qwen3_moe.Qwen3MoeForCausalLM)
qwen3_moe.Qwen3MoeForCausalLM.update_physical_experts_metadata = update_physical_experts_metadata
