# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reject drift of vLLM main interfaces before activating virtual rounds."""

from __future__ import annotations

import sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import vllm

# Source guard for vllm-project/vllm@15ed2a49b51113cbb94e5f10b1c2ad35ef31a034.
_EXPECTED = {
    "config/vllm.py": "94bfa8006b87b20d0fecb9d04db9dccd19e9e9fe51cbea6f7621c6c64c6e777f",
    "distributed/device_communicators/shm_broadcast.py": (
        "134e60fbd180ffe1eb5b15be9e35e4efb8e76eb466bd09137074b2dafa044458"
    ),
    "model_executor/models/qwen3.py": "db46b3d52495d6a28750aa4086fa5fbda3e010043a63f45f54e5a29e2a1dae77",
    "model_executor/models/qwen3_moe.py": "a9591a8f1c9f2c58bfbebd9e3060979648a0367a0cfd24e01e8ea4acbb96e865",
    "model_executor/models/utils.py": "6987dc918e8e6a4c442d7d31d48a2dc1a05cc17041da01054558dab364502f34",
    "v1/core/kv_cache_planning.py": "d1d161119be2af53a0556523b86adb05112de03354e3072242c69ef313181ef3",
    "v1/core/kv_cache_utils.py": "0866bb296f1a74e8b7d29e776afd0ac673f2541fb1244b5778ca877c86c6af63",
    "v1/core/sched/async_scheduler.py": "e5bbb50bffd21672493288361160354938fd0c45588ab6ae2197ab7d7dfcba91",
    "v1/core/sched/output.py": "be33c93e10b0774f8f30e893cee897f590beae6e959e62f76ff93f904b05e1ff",
    "v1/core/sched/scheduler.py": "0762cb27b4770eb78754752803c68aee296de0f56ecbc5c500397943ad6af58f",
    "v1/engine/core.py": "248a9bd656b5c3fe7bef1f9b6f2246872f6fa7813f2282839b656a2c53720aaf",
    "v1/engine/input_processor.py": "4723b58bb1ca5c16c6f5bab6592bb25a0d7d7c2fb697a6ea3ae02390341a3d24",
    "v1/executor/multiproc_executor.py": "714e4b797d1899f55b090f367dbb1543917fea04810562c9f89ce03cb8a6b0a7",
    "v1/worker/gpu/model_runner.py": "a9c33ec1cb8c80dac59f0b09e5ce5a4075b905147f5f8d43239d03381e3b84b4",
    "v1/worker/gpu/pp_utils.py": "77b608b6f85a79dee6433bdcace1d66c917412837bfc47024e528caa62e42c78",
    "v1/worker/gpu/spec_decode/dspark/utils.py": "6c7ad351846d909dabaaf0fc1e2069896e3c3ab03b56a73e5cdcd07c4bcecf1f",
    "distributed/pp_transport/__init__.py": "4238972a46679ce0171c1666343ab513a2003d04228f488dfc0fc824717651be",
    "v1/worker/gpu/pcp_manager.py": "a92f5cdceafac073d3e3aada550c5b471334e08ee4c9b1cd63332007aa106351",
    "v1/worker/gpu/cudagraph_utils.py": "1e609599a196ea0906616d7546a2aa0c9ca84fe7cc72a881ec75f031f402eddc",
    "v1/worker/gpu/input_batch.py": "90201f14c0f538f470c20f003797406137d99386322a3abda11ed7bb9c22e4c3",
    "v1/worker/gpu/states.py": "3a80134c79365e8ce711f79b1e1c8fbb926663eb1090c8690204c6dfb1c3515e",
    "v1/request.py": "3b244e6c10811894b4aca6ca62f7a416ab15ee78dd9eff7131e0a637785b9f1b",
}


@lru_cache(maxsize=1)
def verify_vllm():
    root = Path(vllm.__file__).resolve().parent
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
