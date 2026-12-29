# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the reviewed upstream files without importing vLLM or opening a device."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path


def verify(root: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    manifest = repo / "vllm_ascend/sawtooth/compat.py"
    tree = ast.parse(manifest.read_text(encoding="utf-8"))
    entries = next(n.value for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_EXPECTED")
    expected = ast.literal_eval(entries)
    for name, digest in expected.items():
        path = root / "vllm" / name
        if not path.is_file() or sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise SystemExit(f"vLLM interface mismatch at {path}")
    print(f"Verified {len(expected)} vLLM files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    verify(parser.parse_args().stock)
