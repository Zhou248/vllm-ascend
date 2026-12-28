# SPDX-License-Identifier: Apache-2.0
"""Check both import paths against one built vLLM installation."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

patch = pytest.importorskip("patch_sawtooth", reason="Use tools/sawtooth/check_cpu.py --full")


@pytest.mark.parametrize("enable_hook", [False, True])
def test_runtime_module_contract(enable_hook, tmp_path):
    source = """
import inspect
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

from vllm.config import VllmConfig
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm_ascend.patch.sawtooth.patch_sawtooth import installed, verify_loaded

enabled = sys.argv[1] == 'True'
assert (installed() is not None) == enabled
verify_loaded()
assert Path(inspect.getfile(VllmConfig)).samefile(sys.argv[2])
config = SimpleNamespace(
    additional_config={},
    parallel_config=SimpleNamespace(pipeline_parallel_size=2),
    scheduler_config=SimpleNamespace(async_scheduling=True),
)
# A non-default sentinel distinguishes an active hook from the stock PP2 + async capacity.
assert VllmConfig.max_concurrent_batches.__get__(config) == 3
config.additional_config = {'sawtooth_pipeline': {'enabled': True, 'max_live_batches': 4}}
assert VllmConfig.max_concurrent_batches.__get__(config) == (4 if enabled else 3)
assert ('sawtooth_execution' in {f.name for f in fields(SchedulerOutput)}) == enabled
assert hasattr(Scheduler, 'sawtooth_can_schedule') == enabled
assert ('sawtooth' in inspect.getsource(VllmConfig.max_concurrent_batches.fget)) == enabled
"""
    env = os.environ.copy()
    if not enable_hook:
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in env["PYTHONPATH"].split(os.pathsep) if Path(p).resolve() != patch.BASE.parent
        )
    config_path, _ = patch.installed().modules["vllm.config.vllm"]
    subprocess.run(
        [sys.executable, "-c", source, str(enable_hook), str(config_path)],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=120,
    )
