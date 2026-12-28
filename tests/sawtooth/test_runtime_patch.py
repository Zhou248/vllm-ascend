# SPDX-License-Identifier: Apache-2.0
"""Exercise the real startup adapter in a separate Python process."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

patch = pytest.importorskip("patch_sawtooth", reason="Run using tools/sawtooth/check_cpu.py with stock vLLM")
if patch.installed() is None:
    pytest.skip("Requires the opt-in sawtooth import hook", allow_module_level=True)


def test_all_targets_in_memory():
    finder = patch.installed()
    assert finder is not None
    patch.install()
    assert patch.installed() is finder
    manifest = json.loads((patch.BASE / "sources.json").read_text())
    assert len(finder.modules) == len(manifest) == 17
    for mod, (path, text) in finder.modules.items():
        hashes = manifest[mod.replace(".", "/") + ".py"]
        assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == hashes["input"]
        assert hashlib.sha256(text.encode()).hexdigest() == hashes["output"]
        spec = finder.find_spec(mod, [str(path.parent)])
        assert Path(spec.origin).samefile(path)
        assert spec.loader.get_code(mod).co_filename == spec.origin
    assert finder.find_spec("vllm.envs") is None
    patch.verify_loaded()


def test_incompatible_install_rejected(tmp_path):
    path = tmp_path / "x.py"
    path.write_text("stock")
    with pytest.raises(ImportError, match="stock"):
        patch.adapt(path, None, {"input": "not the expected hash"})
    assert path.read_text() == "stock"


def test_corrupt_patch_cannot_be_silently_accepted(tmp_path):
    path = tmp_path / "input.py"
    path.write_bytes(b"one\n")
    file = tmp_path / "source.patch"
    file.write_bytes(b"--- a\n+++ b\n@@ -1,1 +1,1 @@\n-one\n+two\n")
    with pytest.raises(ImportError, match="output digest"):
        patch.adapt(path, file, {"input": hashlib.sha256(path.read_bytes()).hexdigest(), "output": ""})


def test_refuse_wrong_module_location(tmp_path):
    name = next(iter(patch.installed().modules))
    (tmp_path / (name.rsplit(".", 1)[1] + ".py")).touch()
    with pytest.raises(ImportError, match="outside"):
        patch.installed().find_spec(name, [str(tmp_path)])


def test_spawn_and_native():
    source = """import sys
assert not any(getattr(f,'marker',None)=='ascend.sawtooth.v034' for f in sys.meta_path)
"""
    env = os.environ.copy()
    paths = env["PYTHONPATH"].split(os.pathsep)
    env["PYTHONPATH"] = os.pathsep.join(p for p in paths if Path(p).resolve() != patch.BASE.parent)
    subprocess.run([sys.executable, "-c", source], env=env, check=True)
    subprocess.run(
        [sys.executable, "-c", "import patch_sawtooth as p; assert len(p.installed().modules)==17"], check=True
    )


def test_preimport_rejected_without_publishing_partial_finder():
    source = """import sys
import patch_sawtooth as p
finder = p.installed()
sys.meta_path.remove(finder)
sys.modules['vllm.v1.engine.core'] = object()
try:
    p.install()
except ImportError as exc:
    assert 'before importing' in str(exc)
else:
    raise AssertionError("late registration succeeded")
assert p.installed() is None
"""
    subprocess.run([sys.executable, "-c", source], check=True)


def test_source_loader_ignores_stale_bytecode(tmp_path):
    import linecache
    import py_compile

    path = tmp_path / "example.py"
    path.write_bytes(b"value = 'stock'\n")
    bytecode = Path(py_compile.compile(str(path), doraise=True))
    before = bytecode.read_bytes()
    text = "value = 'adapted'\n"
    loader = patch.AdapterLoader("example", str(path), text)
    scope = {}
    try:
        exec(loader.get_code("example"), scope)
        assert scope["value"] == "adapted"
        assert loader.get_source("example") == linecache.getline(str(path), 1) == text
        assert path.read_bytes() == b"value = 'stock'\n"
        assert bytecode.read_bytes() == before
    finally:
        linecache.cache.pop(str(path), None)


def test_repeated_install_and_mixed_worker(monkeypatch):
    finder = patch.installed()
    patch.install()
    assert patch.installed() is finder
    target = next(iter(finder.modules))
    monkeypatch.setitem(sys.modules, target, object())
    with pytest.raises(ImportError, match="Unpatched"):
        patch.verify_loaded()


def test_hunks_reject_wrong_context_and_offset():
    sample = b"--- a\n+++ b\n@@ -1,1 +1,1 @@\n-a\n+b\n"
    assert patch.apply_hunks(b"a\n", sample) == b"b\n"
    with pytest.raises(ImportError, match="context"):
        patch.apply_hunks(b"c\n", sample)
    with pytest.raises(ImportError, match="offset"):
        patch.apply_hunks(b"a\n", sample.replace(b"+1,1", b"+2,1"))
