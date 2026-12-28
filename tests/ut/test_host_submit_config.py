# SPDX-License-Identifier: Apache-2.0
"""Validate launch configuration without initializing a device or communicator."""

from dataclasses import FrozenInstanceError, fields

import pytest
from pydantic import ValidationError

from vllm_ascend.host_submit_config import HostSubmitConfig


@pytest.mark.parametrize("field", [field.name for field in fields(HostSubmitConfig)])
def test_switches_are_explicit_strict_and_frozen(field):
    assert not getattr(HostSubmitConfig(), field)
    cfg = HostSubmitConfig(**{field: True})
    assert getattr(cfg, field) is True
    with pytest.raises(ValidationError):
        HostSubmitConfig(**{field: "false"})
    with pytest.raises(FrozenInstanceError):
        setattr(cfg, field, False)


def test_unknown_host_submit_option_is_rejected():
    with pytest.raises(ValidationError):
        HostSubmitConfig(packed_input=True)


def test_legacy_environment_cannot_override_config(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_SAWTOOTH_PACKED_INPUTS", "1")
    assert HostSubmitConfig().packed_inputs is False
    monkeypatch.setenv("VLLM_ASCEND_SAWTOOTH_PACKED_INPUTS", "0")
    assert HostSubmitConfig(packed_inputs=True).packed_inputs is True
