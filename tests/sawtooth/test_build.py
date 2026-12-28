# SPDX-License-Identifier: Apache-2.0
"""Build-time failure paths. No accelerator or server imports."""
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def builder():
    path = Path(__file__).resolve().parents[2] / "tools/sawtooth/prepare.py"
    spec = importlib.util.spec_from_file_location("sawtooth_prepare_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def stock(tmp_path):
    root = tmp_path / "vllm"
    (root / "config").mkdir(parents=True)
    (root / "__init__.py").touch()
    (root / "config/vllm.py").write_bytes(b"unsupported = 1\n")
    return root


def test_source_mismatch_publishes_nothing(builder, stock, tmp_path):
    target = tmp_path / "candidate"
    with pytest.raises(ValueError, match="incompatible"):
        builder.prepare(stock, target)
    assert not target.exists()
    assert (stock / "config/vllm.py").read_bytes() == b"unsupported = 1\n"


def test_never_overwrite(builder, stock, tmp_path):
    target = tmp_path / "existing"
    target.mkdir()
    marker = target / "keep"
    marker.write_bytes(b"unchanged")
    with pytest.raises(ValueError, match="new runtime"):
        builder.prepare(stock, target)
    assert marker.read_bytes() == b"unchanged"


def test_never_stage_inside_installation(builder, stock):
    with pytest.raises(ValueError, match="new runtime"):
        builder.prepare(stock, stock / "nested")
    assert not (stock / "nested").exists()


def test_crlf_is_deterministic(builder, tmp_path):
    path = tmp_path / "file.py"
    path.write_bytes(b"a\r\nb\r\n")
    assert builder.normalized(path) == b"a\nb\n"
