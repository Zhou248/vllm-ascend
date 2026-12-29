# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

from vllm_ascend.worker.v2.sawtooth_memory import sawtooth_memory_budget, sawtooth_warmup_non_kv


def profile(*, total=58, allocated=55, peak_increase=4):
    # A weight-only estimate is 40 + 3 + 4 = 47. The current torch
    # allocation also includes 15 persistent units created after load metering.
    return SimpleNamespace(
        weights_memory=40,
        non_torch_increase=3,
        torch_peak_increase=peak_increase,
        total_consumed=total,
        before_create=SimpleNamespace(free_memory=64),
        after_profile=SimpleNamespace(free_memory=64 - total, torch_allocated=allocated, torch_peak=999),
    )


def test_persistent_stage_buffers_are_charged_before_kv_allocation():
    result = sawtooth_memory_budget(profile(), profile_torch_peak=59)
    assert result.legacy_non_kv == 47
    assert result.transient_peak_headroom == 4
    assert result.non_kv == 62
    assert result.persistent_adjustment == 15


def test_legacy_estimate_is_floor_when_free_memory_measurement_is_lower():
    result = sawtooth_memory_budget(profile(total=35), profile_torch_peak=59)
    assert result.non_kv == 47
    assert result.persistent_adjustment == 0


def test_negative_transient_headroom_never_releases_persistent_budget():
    result = sawtooth_memory_budget(profile(allocated=61), profile_torch_peak=59)
    assert result.transient_peak_headroom == 0
    assert result.non_kv == 58


def test_older_profile_reconstructs_consumption_from_free_memory_snapshots():
    data = profile()
    del data.total_consumed
    result = sawtooth_memory_budget(data, profile_torch_peak=59)
    assert result.total_consumed == 58
    assert result.non_kv == 62


def test_profile_peak_and_weights_are_not_added_to_total_twice():
    result = sawtooth_memory_budget(profile(allocated=59), profile_torch_peak=59)
    assert result.non_kv == 58
    # after_profile.torch_peak=999 must not replace the pre-graph peak.
    assert result.transient_peak_headroom == 0


def test_warmup_adds_graph_once_to_saved_profile_base():
    result = sawtooth_memory_budget(profile(), profile_torch_peak=59)
    graph_memory = 3
    non_kv = sawtooth_warmup_non_kv(result.non_kv, graph_memory)
    assert non_kv == 65
    requested, margin = 80, 1
    assert requested - non_kv - margin == 14
    # Eager uses the same persistent budget, with no graph addition.
    assert sawtooth_warmup_non_kv(result.non_kv, 0) == result.non_kv


def test_compact_stage_limit(monkeypatch):
    from types import SimpleNamespace as NS

    from vllm.config import CUDAGraphMode

    from vllm_ascend.worker.v2.sawtooth_memory import local_stage_rows, share_decode_pool

    monkeypatch.delenv("SAW_V41_COMPACT", raising=False)
    assert local_stage_rows(None) is None
    monkeypatch.setenv("SAW_V41_COMPACT", "1")
    c = NS(
        parallel_config=NS(
            pipeline_parallel_size=2,
            prefill_context_parallel_size=4,
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
            data_parallel_size=1,
            pcp_shard_decode_requests=True,
        ),
        speculative_config=NS(method="dspark", num_speculative_tokens=3, enable_adaptive_verification=False),
        scheduler_config=NS(max_num_batched_tokens=16384, max_num_seqs=384),
        compilation_config=NS(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            max_cudagraph_capture_size=1024,
            compile_sizes=[],
            cudagraph_capture_sizes=[4, 1024],
        ),
        model_config=NS(enforce_eager=False),
    )
    for n, rows in [(384, 6016), (256, 5376), (192, 5056)]:
        c.scheduler_config.max_num_seqs = n
        assert local_stage_rows(c) == rows
    c.compilation_config.compile_sizes = [8192]
    assert local_stage_rows(c) == 8192
    monkeypatch.setenv("SAW_V41_POOL", "1")
    assert share_decode_pool(c)
    c.speculative_config.enable_adaptive_verification = True
    assert not share_decode_pool(c)
    assert local_stage_rows(c) is None
