# SPDX-License-Identifier: Apache-2.0
"""Prepare a private, opt-in runtime for the v0.34.0 Ascend adapters.

Only the new runtime is writable. No in-place patch, .pth, import hook,
or source transformation in serving processes. Use an installed, built
vLLM package with its native extensions available.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ASCEND = HERE.parents[1]
COMPAT = HERE / "v034"
UPSTREAM = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"


def normalized(path):
    # Files from Git for Windows can have CRLF endings.
    return path.read_bytes().replace(b"\r\n", b"\n")


def check(data, expected, path):
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"{path}: expected {expected}, got {digest}. Refusing incompatible vLLM.")


def prepare(source, target):
    source, target = source.resolve(strict=True), target.resolve()
    if source.name != "vllm" or not (source / "__init__.py").is_file():
        raise ValueError("Pass the package directory containing vllm/__init__.py")
    if target.exists() or source in target.parents or (ASCEND / "vllm_ascend") in target.parents:
        raise ValueError("Choose a new runtime directory outside both Python packages")
    manifest = json.loads((COMPAT / "sources.json").read_text(encoding="utf-8"))
    patches = []
    for name, hashes in manifest.items():
        rel = Path(name).relative_to("vllm")
        if ".." in rel.parts:
            raise ValueError(name)
        check(normalized(source / rel), hashes["input"], name)
        patches.append(normalized(COMPAT / (rel.as_posix() + ".patch")))
    if (source / "distributed/sawtooth.py").exists():
        raise ValueError("Use stock vLLM, not the previous two-repository build")
    if os.name == "nt" and not str(target).startswith("\\\\?\\"):
        # vLLM ships long tuning-table names on Windows.
        target = Path("\\\\?\\" + str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".ascend-pp-") as tmp:
        stage = Path(tmp) / "runtime"
        # Copy rather than hardlink. Applying a patch must never write through
        # to another container's package or a shared source checkout.
        shutil.copytree(source, stage / "vllm", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
        for name, hashes in manifest.items():
            data = normalized(stage / name)
            check(data, hashes["input"], name)
            (stage / name).write_bytes(data)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CEILING_DIRECTORIES"] = str(stage.parent)
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "apply", "--no-index", "--whitespace=nowarn", "-"],
            cwd=stage,
            env=env,
            input=b"".join(patches),
            check=True,
        )
        for name, hashes in manifest.items():
            data = normalized(stage / name)
            check(data, hashes["output"], name)
            compile(data, name, "exec")
        for path in (ASCEND / "vllm_ascend/sawtooth").rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
        (stage / "ascend-sawtooth.json").write_text(
            json.dumps({"vllm_base": UPSTREAM, "source": str(source), "adapters": manifest}, indent=2), encoding="utf-8"
        )
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
    print(f"Prepared {args.target.resolve()} for vLLM {UPSTREAM}")
