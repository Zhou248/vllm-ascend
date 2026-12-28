# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm_ascend.patch.platform import patch_sawtooth_kv as patch


@pytest.mark.parametrize("override", [None, 10])
def test_aligned_pool_passes_config_to_platform_helper(monkeypatch, override):
    config = NS(
        additional_config={"sawtooth_pipeline": {"enabled": True}},
        cache_config=NS(num_gpu_blocks_override=override),
        parallel_config=NS(pipeline_parallel_size=2),
    )
    group = Mock()
    group.for_layers.side_effect = lambda layers: layers
    builder = object()
    monkeypatch.setattr(patch.plan, "get_kv_cache_config_builder", lambda cfg: builder)
    pool = Mock(return_value=10)
    monkeypatch.setattr(patch.plan, "_pool_bytes_per_block_from_builder", pool)
    observed = []

    def upstream(cfg, layers, available, groups):
        observed.append((list(available), cfg.cache_config.num_gpu_blocks_override))
        return "scheduler", "workers"

    monkeypatch.setattr(patch, "_plan", upstream)
    layers = [{"a": object()}, {"b": object()}]
    budget = [103, 129]
    assert patch.plan_kv_cache(config, layers, budget, [group]) == ("scheduler", "workers")
    assert config.cache_config.num_gpu_blocks_override == override
    assert budget == [103, 129]
    assert observed == [([80, 120], None) if override is None else (budget, 8)]
    if override is None:
        assert pool.call_count == 2
        pool.assert_called_with(builder, config, [frozenset({"b"})])
    else:
        pool.assert_not_called()
