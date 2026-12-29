# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check native and virtual output types and worker serialization."""

import pickle
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest


def test_registered_methods():
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.layered_pp.scheduling import SawtoothSchedulerOutput

    from vllm_ascend.sawtooth.compat import verify_vllm

    verify_vllm()
    assert hasattr(Scheduler, "sawtooth_can_schedule")
    assert not hasattr(SchedulerOutput.make_empty(), "sawtooth_execution")
    out = replace(SawtoothSchedulerOutput.make_empty(), sawtooth_decode_graph_size=32)
    assert pickle.loads(pickle.dumps(out)).sawtooth_decode_graph_size == 32


def test_scheduler_imported_before_ascend_registration():
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    from vllm_ascend.patch.platform.patch_balance_schedule import BalanceScheduler
    from vllm_ascend.patch.platform.patch_balance_schedule import Scheduler as early

    assert all(hasattr(cls, "sawtooth_can_schedule") for cls in (early, BalanceScheduler, AsyncScheduler))


def test_async_worker_does_not_start_another_pump(monkeypatch):
    from vllm_ascend.patch.platform import patch_sawtooth_rpc as p

    monkeypatch.setattr(p, "_worker_init", lambda *args: None)
    worker = NS(use_async_scheduling=True, async_output_queue=object())
    orig = worker.async_output_queue
    p._init_worker(worker, None, NS(scheduler_config=NS(async_scheduling=True)))
    assert worker.use_async_output and worker.async_output_queue is orig


def test_sync_worker_spawns_one_pump(monkeypatch):
    from vllm_ascend.patch.platform import patch_sawtooth_rpc as p

    events = []
    worker = NS(use_async_scheduling=False, async_output_busy_loop=lambda: None)
    monkeypatch.setattr(p, "_worker_init", lambda *args: events.append("queues"))
    monkeypatch.setattr(p.mp, "Thread", lambda **kw: NS(start=lambda: events.append("pump")))
    p._init_worker(
        worker,
        None,
        NS(scheduler_config=NS(async_scheduling=False), additional_config={"sawtooth_pipeline": {"enabled": True}}),
    )
    assert events == ["queues", "pump"] and worker.use_async_output and not worker.use_async_scheduling


def test_repeated_platform_registration():
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_ascend.utils import adapt_patch

    methods = (EngineCore.__init__, GPUModelRunner.execute_model)
    adapt_patch(is_global_patch=True)
    adapt_patch()
    assert methods == (EngineCore.__init__, GPUModelRunner.execute_model)


def test_restore_override_after_planning_failure(monkeypatch):
    from vllm_ascend.patch.platform import patch_sawtooth_kv as p

    config = NS(cache_config=NS(num_gpu_blocks_override=11), additional_config={"sawtooth_pipeline": {"enabled": True}})

    def fail(cfg, *args):
        assert cfg is config and cfg.cache_config.num_gpu_blocks_override == 8
        raise ValueError("capacity")

    monkeypatch.setattr(p, "_plan", fail)
    with pytest.raises(ValueError, match="capacity"):
        p.plan_kv_cache(config, [{"layer": object()}], [103], [object()])
    assert config.cache_config.num_gpu_blocks_override == 11


def test_version_drift_rejected(monkeypatch):
    from vllm_ascend.sawtooth import compat

    with monkeypatch.context() as m:
        m.setitem(compat._EXPECTED, "v1/core/sched/scheduler.py", "bad")
        compat.verify_vllm.cache_clear()
        with pytest.raises(ImportError, match="scheduler.py"):
            compat.verify_vllm()
    compat.verify_vllm()


def test_config_preserves_native_fallback_and_checks_slots():
    from vllm.config import VllmConfig

    capacity = VllmConfig.max_concurrent_batches.fget
    cfg = NS(
        additional_config={}, parallel_config=NS(pipeline_parallel_size=2), scheduler_config=NS(async_scheduling=False)
    )
    assert capacity(cfg) == 2
    cfg.additional_config = {"sawtooth_pipeline": {"enabled": True}}
    assert capacity(cfg) == 3
    cfg.additional_config = {"sawtooth_pipeline": {"enabled": True, "max_live_batches": 3}}
    assert capacity(cfg) == 3
    cfg.additional_config["sawtooth_pipeline"]["max_live_batches"] = True
    with pytest.raises(ValueError, match="max_live_batches"):
        capacity(cfg)


@pytest.mark.parametrize("enabled", [True, False])
def test_draft_preserves_target_configuration(monkeypatch, enabled):
    from vllm_ascend.patch.worker import patch_dspark as p

    plan = {"enabled": enabled, "virtual_size": 2}
    config = NS(
        additional_config={"sawtooth_pipeline": plan, "other": 4},
        model_config=NS(model="target"),
        speculative_config=NS(draft_model_config=NS(model="draft")),
    )
    monkeypatch.setattr(p, "resolve_spec_pp_support", lambda config: None)
    monkeypatch.setattr(p, "_original_load_dspark_model", lambda model, cfg: cfg)
    draft = p._load_dspark_model_with_target_quant(None, config)
    assert not draft.additional_config["sawtooth_pipeline"]["enabled"]
    assert draft.additional_config["other"] == 4
    assert config.additional_config["sawtooth_pipeline"] == {"enabled": enabled, "virtual_size": 2}
    assert (draft is config) == (not enabled)
