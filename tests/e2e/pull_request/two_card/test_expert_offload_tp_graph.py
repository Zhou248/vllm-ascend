# SPDX-License-Identifier: Apache-2.0
"""TP=EP=2 MRV2 FULL replay, including an idle source rank and capacity fallback."""

import pytest
import torch
from vllm import LLM

from tests.e2e.pull_request.one_card.test_expert_offload_a5 import (
    ExpertOffloadAuditWorker,
    _generate_batches,
    _stop,
    build_tiny_checkpoint,
)
from vllm_ascend.utils import is_950


@pytest.mark.skipif(not is_950(), reason="MXFP4 expert offload requires Ascend 950")
def test_tp_full_decode_and_automatic_fallback(tmp_path_factory, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # G=2 covers both B=1 (second TP rank idle) and B=2 (exact capacity).
    # B=3 must run eager ALLTOALL. Re-enter the graph after this fallback.
    prompts = [[2 + (offset + i) % 200 for i in range(32)] for offset in range(3)]
    batches = [prompts[:1], prompts[:2], prompts, prompts[1:2]]
    common = dict(
        model=build_tiny_checkpoint(tmp_path_factory, hidden=1024),
        skip_tokenizer_init=True,
        worker_extension_cls=f"{ExpertOffloadAuditWorker.__module__}.ExpertOffloadAuditWorker",
        dtype="bfloat16",
        quantization="ascend",
        async_scheduling=False,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        max_model_len=128,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        kv_cache_memory_bytes=32 * 1024 * 1024,
        enable_prefix_caching=False,
        seed=17,
        additional_config={
            "enable_fused_mc2": 0,
            "expert_offload_config": {
                "enabled": True,
                "num_device_experts": 2,
                "host_storage": {"mode": "global_sharded"},
            },
        },
    )
    llm = LLM(
        **common,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [2, 4],
        },
    )
    try:
        before = llm.collective_rpc("expert_offload_test_audit", args=("install",))
        actual = _generate_batches(llm, batches)
        after = llm.collective_rpc("expert_offload_test_audit", args=("snapshot",))
        assert len(after) == 2
        for initial, final in zip(before, after):
            assert set(initial["capture_sizes"]) == {2}
            assert set(initial["policy_steps"].values()) == {0}
            assert initial["addresses"] == final["addresses"]
            # Scheduling can stagger requests. Count actual decode rows rather
            # than assuming all prompts in each generate() start together.
            decode = [step for step in final["steps"] if not step["prefill"]]
            full = [step for step in decode if step["mode"] == "FULL"]
            assert final["replays"] == len(full)
            assert {step["real_tokens"] for step in full} == {1, 2}
            assert all(step["tokens"] == 2 for step in full)
            overflow = [step for step in decode if step["real_tokens"] == 3]
            assert overflow and all(step["mode"] == "NONE" and step["comm"] == "AlltoAllCommImpl" for step in overflow)
            assert decode[-1]["mode"] == "FULL"
            assert set(final["policy_steps"].values()) == {sum(step["real_tokens"] for step in decode)}
        closed = llm.collective_rpc("expert_offload_test_audit", args=("close",))
        assert all(state["released"] for state in closed)
    finally:
        _stop(llm)
    reference = LLM(**common, enforce_eager=True)
    try:
        reference.collective_rpc("expert_offload_test_audit", args=("install",))
        expected = _generate_batches(reference, batches)
        for state in reference.collective_rpc("expert_offload_test_audit", args=("close",)):
            assert state["released"] and state["replays"] == 0
            decode = [step for step in state["steps"] if not step["prefill"]]
            assert {step["comm"] for step in decode} == {"MC2CommImpl", "AlltoAllCommImpl"}
            for step in decode:
                assert step["comm"] == ("MC2CommImpl" if step["tokens"] <= 2 else "AlltoAllCommImpl")
    finally:
        _stop(reference)
    assert len(actual) == len(expected)
    for (tokens, probs), (ref_tokens, ref_probs) in zip(actual, expected):
        assert tokens == ref_tokens
        torch.testing.assert_close(torch.tensor(probs), torch.tensor(ref_probs), rtol=1e-3, atol=1e-3)
