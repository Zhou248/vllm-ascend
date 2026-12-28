# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reject drift of vLLM 0.34 interfaces before activating virtual rounds."""

from __future__ import annotations

import sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import vllm

# Reviewed vLLM 0.34 inputs. Only validate files, never load or transform them.
_EXPECTED = {
    "config/vllm.py": "d1bbad8d631ad301d32b8b7fe85128124fe8ab2b63bb831c66c0685696098fdc",
    "distributed/device_communicators/shm_broadcast.py": (
        "3e472784cd080689361170f364b6b7b00e80a225dffe0e08ff83e7c2733d99c8"
    ),
    "model_executor/models/qwen2.py": "a8b43941b72f50c590852924a78cc10284d398e8f8a4f727603c2f922a4edaae",
    "model_executor/models/qwen3.py": "cd70c0de4ae6364ea3ebc560c023d340adff93639967b4952ff9fced91021261",
    "model_executor/models/qwen3_moe.py": "4710723deacd3c00e1fcd5e8b1a70474e6860d18dea9aeda2700c115795f4b40",
    "model_executor/models/utils.py": "9b7418ae50f752c03f14f79c242284223afea3369a125ecafd2184c58860b06f",
    "v1/core/kv_cache_planning.py": "d2640a9172cd03eb1b1b904877481f57f4b0070967f11f064ed8e2529381ef3b",
    "v1/core/kv_cache_utils.py": "f39250b18c59aeafa8f53d6be0e589ab704e6bc9023f073d4fba7718c915cb5f",
    "v1/core/sched/async_scheduler.py": "b797541a3f4eada0d3efaa5c143901f2e579c9d32a57fba22cefd6ee9a5733ee",
    "v1/core/sched/output.py": "490cd26bed5d76a1b096a500856f249362ea2cf9d14347989fd0295f7b828ff0",
    "v1/core/sched/scheduler.py": "8f5bd5d0a4ee344d23466fdb842716042673f6c9a081d5c80bae565a9d514b41",
    "v1/engine/core.py": "246bfaa944c6229aa5c75a66a0cfa94152014cfc1cb696a61e4bdbb1f5ac5bae",
    "v1/engine/input_processor.py": "620637105de76b66ec7a33fb75c61c262446947c14a029672bac575d082a4207",
    "v1/executor/multiproc_executor.py": "dda5920286f3ab242e0312479a47608d45f4eba1f5967f8fd051c1dbafb88c6c",
    "v1/worker/gpu/model_runner.py": "25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2",
    "v1/worker/gpu/pp_utils.py": "cad8abbdfa94d52d541adb39c0f06b5d24f8d4f31c5953efb2376c4ca17bd4c7",
    "v1/worker/gpu/spec_decode/dspark/utils.py": "49c08ff8de103b7eb07906bcff31bebf88c5cf532fd938a20ab46943b1d929d4",
}


@lru_cache(maxsize=1)
def verify_vllm():
    root = Path(vllm.__file__).resolve().parent
    for relative, digest in _EXPECTED.items():
        path = root / relative
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ImportError(f"Unsupported vLLM file for sawtooth PP: {path}")
        name = "vllm." + relative[:-3].replace("/", ".")
        loaded = sys.modules.get(name)
        if loaded is not None and Path(loaded.__file__).resolve() != path.resolve():
            raise ImportError(f"{name} resolved outside the selected vLLM installation")
