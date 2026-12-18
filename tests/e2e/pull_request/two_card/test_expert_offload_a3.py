# SPDX-License-Identifier: Apache-2.0
"""A3 two-worker expert offload with small ModelSlim checkpoints."""

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig
from vllm import LLM

from tests.e2e.pull_request.one_card.test_expert_offload_a5 import ExpertOffloadAuditWorker, _generate_batches, _stop
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


class MatchedDispatchWorker:
    """Keep native weights on device and match the offload test's dispatch policy."""

    def match_dispatch(self):
        from vllm_ascend import ascend_forward_context as context
        from vllm_ascend.device.hardware_profile import MoECommPolicy

        # In this fixture prefill is >=32 tokens. With top-k=2 and four
        # global slots, only the one- and two-token decode batches fit MC2.
        def select(num_tokens, *args, **kwargs):
            if num_tokens is not None and 0 < num_tokens <= 2:
                return context.MoECommType.MC2
            return context.MoECommType.ALLTOALL

        context._MOE_COMM_SELECTORS[MoECommPolicy.FUSED_OR_CAPACITY] = select


def build_tiny_checkpoint(tmp_path_factory, kind, hidden=1024):
    """Write ordinary HF shards with per-channel integer experts."""
    root = tmp_path_factory.mktemp(kind.lower())
    intermediate, experts, layers, vocab = 256, 8, 3, 256
    config = Qwen3MoeConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=512,
        moe_intermediate_size=intermediate,
        num_hidden_layers=layers,
        num_attention_heads=hidden // 64,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=experts,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=1,
        architectures=["Qwen3MoeForCausalLM"],
        quantization_config={"quant_method": "ascend", "model_quant_type": kind},
    )
    config.save_pretrained(root)
    generator = torch.Generator().manual_seed(17)
    weights = {}

    def floating(name, shape, *, norm=False):
        weights[name] = (
            torch.ones(shape, dtype=torch.bfloat16)
            if norm
            else (torch.randn(shape, generator=generator) * 0.02).to(torch.bfloat16)
        )

    floating("model.embed_tokens.weight", (vocab, hidden))
    floating("model.norm.weight", (hidden,), norm=True)
    floating("lm_head.weight", (vocab, hidden))
    description = {"group_size": 0, "model_quant_type": kind}
    for index in range(layers):
        prefix = f"model.layers.{index}"
        for name in ("input_layernorm", "post_attention_layernorm"):
            floating(f"{prefix}.{name}.weight", (hidden,), norm=True)
        for name, output in (("q_proj", hidden), ("k_proj", 128), ("v_proj", 128), ("o_proj", hidden)):
            floating(f"{prefix}.self_attn.{name}.weight", (output, hidden))
        for name in ("q_norm", "k_norm"):
            floating(f"{prefix}.self_attn.{name}.weight", (64,), norm=True)
        floating(f"{prefix}.mlp.gate.weight", (experts, hidden))
        for expert in range(experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                output, inputs = (hidden, intermediate) if projection == "down_proj" else (intermediate, hidden)
                name = f"{prefix}.mlp.experts.{expert}.{projection}"
                packed = kind == "W4A8_DYNAMIC"
                rows = output // 2 if packed else output
                weights[name + ".weight"] = torch.randint(
                    -128 if packed else -16, 128 if packed else 16, (rows, inputs), dtype=torch.int8, generator=generator
                )
                dtype = torch.float32 if packed else torch.bfloat16
                weights[name + ".weight_scale"] = torch.full((output, 1), 0.002, dtype=dtype)
                weights[name + ".weight_offset"] = torch.zeros((output, 1), dtype=dtype)
                if packed:
                    groups = 16 if projection == "down_proj" else 1
                    weights[name + ".scale_bias"] = torch.randn((output, groups), generator=generator) * 0.001
                description[name + ".weight"] = kind
    for name in weights:
        if name.endswith(".weight"):
            description.setdefault(name, "FLOAT")
    save_file(weights, root / "model.safetensors", metadata={"format": "pt"})
    (root / "quant_model_description.json").write_text(json.dumps(description), encoding="utf-8")
    return str(root)


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.INT8_ACTIVATION_EXPERT_OFFLOAD),
    reason="requires A3 integer MoE",
)
@pytest.mark.parametrize("kind", ["W8A8_DYNAMIC", "W4A8_DYNAMIC"])
def test_a3_eager(tmp_path_factory, tmp_path, monkeypatch, kind):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    prompts = [[2 + (offset + i) % 200 for i in range(32)] for offset in range(3)]
    batches = [prompts[:1], prompts, prompts[1:2]]
    common = dict(
        model=build_tiny_checkpoint(tmp_path_factory, kind),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        quantization="ascend",
        enforce_eager=True,
        async_scheduling=False,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        max_model_len=128,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        gpu_memory_utilization=0.1,
        kv_cache_memory_bytes=32 * 1024 * 1024,
        enable_prefix_caching=False,
        seed=17,
    )
    config = {"enable_fused_mc2": 0}
    llm = LLM(
        **common,
        worker_extension_cls=f"{ExpertOffloadAuditWorker.__module__}.ExpertOffloadAuditWorker",
        additional_config={
            **config,
            "expert_offload_config": {
                "enabled": True,
                "num_device_experts": 2,
                "host_storage": {"mode": "global_sharded"},
            },
        },
    )
    try:
        before = llm.collective_rpc("expert_offload_test_audit", args=("install",))
        actual = _generate_batches(llm, batches)
        after = llm.collective_rpc("expert_offload_test_audit", args=("snapshot",))
        assert len(after) == 2
        for initial, final in zip(before, after):
            assert initial["addresses"] == final["addresses"]
            assert all(step > 0 for step in final["policy_steps"].values())
            assert any(step["prefill"] for step in final["steps"])
            assert any(not step["prefill"] for step in final["steps"])
            for step in final["steps"]:
                expected = "MC2CommImpl" if 0 < step["tokens"] <= 2 else "AlltoAllCommImpl"
                assert step["comm"] == expected
    finally:
        _stop(llm)
    llm = LLM(
        **common,
        additional_config=config,
        worker_extension_cls="tests.e2e.pull_request.two_card.test_expert_offload_a3.MatchedDispatchWorker",
    )
    try:
        llm.collective_rpc("match_dispatch")
        reference = _generate_batches(llm, batches)
    finally:
        _stop(llm)
    assert len(reference) == len(actual) == 5
    for (ids, probs), (ref_ids, ref_probs) in zip(actual, reference):
        assert ids == ref_ids
        torch.testing.assert_close(torch.tensor(probs), torch.tensor(ref_probs), rtol=1e-3, atol=1e-3)
