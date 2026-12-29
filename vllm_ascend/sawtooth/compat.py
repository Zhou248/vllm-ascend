# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reject drift of vLLM main interfaces before activating virtual rounds."""

from __future__ import annotations

import sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import vllm

# Source guard for the matching Layered PP interfaces.
_EXPECTED = {
    "v1/layered_pp/scheduling.py": "30d13592defabee99f1586b0126d6305a0dad458d6506dcf72de2c718ab45633",
    "v1/layered_pp/engine.py": "a3f4de29650b61cf1f4175c9179e9046315101a53dd2c15bb2e5a9bad958e553",
    "v1/layered_pp/protocol.py": "13fe74f6e4e8555ed606875149ca90378041557a91ebaeb570738e68c82bca43",
    "v1/layered_pp/config.py": "a87cfa1224a97aa4be937b95eebc59543174d042fffb2f375840859fb986e7c9",
    "platforms/interface.py": "a5a26e28171cbe3d6375da929c8abdd9aeb584e610ebab3435fb8c7c2151ef70",
    "config/vllm.py": "b1baa218733153aff8d30dec75cd09101238773e2eed90dd85f234f082e9b66a",
    "distributed/device_communicators/shm_broadcast.py": (
        "134e60fbd180ffe1eb5b15be9e35e4efb8e76eb466bd09137074b2dafa044458"
    ),
    "model_executor/models/qwen3.py": "7fd388992fa32bdc578c6336191147f2ba70f4821330c08ba9c517c048b7ee71",
    "model_executor/models/qwen3_moe.py": "a9591a8f1c9f2c58bfbebd9e3060979648a0367a0cfd24e01e8ea4acbb96e865",
    "model_executor/models/utils.py": "6987dc918e8e6a4c442d7d31d48a2dc1a05cc17041da01054558dab364502f34",
    "v1/core/kv_cache_planning.py": "3e42ad530742fdec7c11f17c768c423e1017135fa62470016d658b308e2acec9",
    "v1/core/kv_cache_utils.py": "5541e2eb2c816fa057ef811a72795f551dd696cd357db105ab29f7c56001afbc",
    "v1/core/sched/async_scheduler.py": "6f20da13862bb0ddb071ad8e661c9d63cc88ced2434ea0cdbdd4a9f224d05b25",
    "v1/core/sched/output.py": "be33c93e10b0774f8f30e893cee897f590beae6e959e62f76ff93f904b05e1ff",
    "v1/core/sched/scheduler.py": "e570b83ff3ced0d59c31da6a1ba217f798e841ad05402e08e919d52742d3d124",
    "v1/engine/core.py": "47aae500f55cf565eece75e636172f2626b23e3091e4f33b20babe894e2e41e7",
    "v1/engine/input_processor.py": "85a470fa449fe68e5a3b1b4ce9a8837171f3120e24e6da279c0a90a550316ecf",
    "v1/executor/multiproc_executor.py": "714e4b797d1899f55b090f367dbb1543917fea04810562c9f89ce03cb8a6b0a7",
    "v1/worker/gpu/model_runner.py": "1899c4164984a61b6dc1456e7dd86a998e87cd3db1807548c02d06af9ee27518",
    "v1/worker/gpu/pp_utils.py": "77b608b6f85a79dee6433bdcace1d66c917412837bfc47024e528caa62e42c78",
    "v1/worker/gpu/spec_decode/dspark/utils.py": "6c7ad351846d909dabaaf0fc1e2069896e3c3ab03b56a73e5cdcd07c4bcecf1f",
    "distributed/pp_transport/__init__.py": "4238972a46679ce0171c1666343ab513a2003d04228f488dfc0fc824717651be",
    "v1/worker/gpu/pcp_manager.py": "0ab289c6a0f5fc4a1d2d10912ab4867018d6f288fd0351369ca209ba33baafa7",
    "v1/worker/gpu/cudagraph_utils.py": "1e609599a196ea0906616d7546a2aa0c9ca84fe7cc72a881ec75f031f402eddc",
    "v1/worker/gpu/input_batch.py": "90201f14c0f538f470c20f003797406137d99386322a3abda11ed7bb9c22e4c3",
    "v1/worker/gpu/states.py": "3a80134c79365e8ce711f79b1e1c8fbb926663eb1090c8690204c6dfb1c3515e",
    "v1/request.py": "3b244e6c10811894b4aca6ca62f7a416ab15ee78dd9eff7131e0a637785b9f1b",
}


@lru_cache(maxsize=1)
def verify_vllm():
    root = Path(vllm.__file__).resolve().parent
    if not (root / "v1/layered_pp/config.py").is_file():
        raise ImportError("Layered PP requires a matching vLLM build with vllm.v1.layered_pp")
    for relative, digest in _EXPECTED.items():
        path = root / relative
        if not path.is_file() or sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ImportError(f"Unsupported vLLM file for sawtooth PP: {path}")
        name = "vllm." + relative[:-3].replace("/", ".")
        loaded = sys.modules.get(name)
        if loaded is not None and Path(loaded.__file__).resolve() != path.resolve():
            raise ImportError(f"{name} resolved outside the selected vLLM installation")


def supports_layered_pp() -> bool:
    """Register only on a reviewed upstream tree. Native users can use other pins."""
    try:
        verify_vllm()
    except ImportError:
        return False
    return True


# Model definitions and the worker are imported even for native PP. Do not
# import a partially installed or incompatible virtual-stage implementation.
if supports_layered_pp():
    from vllm.v1.layered_pp.config import StageSpec as StageSpec
    from vllm.v1.layered_pp.config import get_sawtooth_plan as get_sawtooth_plan
    from vllm.v1.layered_pp.config import is_sawtooth_enabled as is_sawtooth_enabled
    from vllm.v1.layered_pp.input_plan import get_cpu_input_plan as get_cpu_input_plan
    from vllm.v1.layered_pp.protocol import SawtoothRoundSubmitted as SawtoothRoundSubmitted
else:
    from typing import Any

    # Annotation-only names in the model and worker.
    StageSpec = SawtoothRoundSubmitted = Any

    def is_sawtooth_enabled(vllm_config):
        extra = getattr(vllm_config, "additional_config", None)
        options = extra.get("sawtooth_pipeline", {}) if isinstance(extra, dict) else {}
        if not isinstance(options, dict) or options.get("enabled", False) is not False:
            raise ImportError("Layered PP requires the matching vLLM build")
        return False

    def get_sawtooth_plan(vllm_config, *args, **kwargs):
        is_sawtooth_enabled(vllm_config)
        return None

    def get_cpu_input_plan(output, decode_query_len=1):
        if getattr(output, "sawtooth_cpu_input_plan", None) is not None:
            raise RuntimeError("Unexpected virtual-stage input plan in native PP")
        return None
