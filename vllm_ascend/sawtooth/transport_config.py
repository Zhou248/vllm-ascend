# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transport options shared by native and interleaved pipeline execution."""

from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class PPTransportConfig:
    """Pack non-speculative sampled-token broadcasts without changing ordering."""

    pack_samples: bool = False

    def __post_init__(self) -> None:
        if type(self.pack_samples) is not bool:
            raise ValueError("pp_transport.pack_samples must be a boolean")

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> "PPTransportConfig":
        raw = (vllm_config.additional_config or {}).get("pp_transport", {})
        if not isinstance(raw, dict):
            raise ValueError("pp_transport must be an object")
        unknown = set(raw) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown pp_transport options: {sorted(unknown)}")
        return cls(**raw)
