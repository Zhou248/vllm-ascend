# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm_ascend.sawtooth.transport_config import PPTransportConfig


@pytest.mark.parametrize("enabled", [True, False])
def test_transport_configuration_is_independent_of_sawtooth(enabled):
    for sawtooth in (True, False):
        config = SimpleNamespace(
            additional_config={
                "sawtooth_pipeline": {"enabled": sawtooth},
                "pp_transport": {"pack_samples": enabled},
            }
        )
        assert PPTransportConfig.from_vllm_config(config).pack_samples is enabled


@pytest.mark.parametrize(
    "raw", [None, [], {"typo": True}, {"pack_samples": "false"}, {"pack_samples": 1}]
)
def test_invalid_transport_configuration_fails_before_collectives(raw):
    with pytest.raises(ValueError):
        PPTransportConfig.from_vllm_config(
            SimpleNamespace(additional_config={"pp_transport": raw})
        )


def test_transport_environment_is_not_a_configuration_source(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_PACKED_PP_SAMPLES", "1")
    assert not PPTransportConfig.from_vllm_config(
        SimpleNamespace(additional_config={})
    ).pack_samples
