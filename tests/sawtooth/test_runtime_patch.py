# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The PR must contain plain Python bindings only."""

import ast
from pathlib import Path


def test_uses_ascend_registration():
    root = Path(__file__).resolve().parents[2] / "vllm_ascend"
    assert not (root / "patch/sawtooth").exists()
    for side in ("worker", "platform"):
        base = root / "patch" / side
        registry = (base / "__init__.py").read_text(encoding="utf8")
        for path in base.glob("patch_sawtooth*.py"):
            assert f"import vllm_ascend.patch.{side}.{path.stem}" in registry
            tree = ast.parse(path.read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    assert ast.unparse(node.func) not in ("compile", "exec", "eval", "inspect.getsource")
                if isinstance(node, ast.Attribute):
                    assert node.attr not in ("meta_path", "__code__", "__loader__")
