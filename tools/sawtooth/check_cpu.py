# SPDX-License-Identifier: Apache-2.0
"""Run portable tests against unmodified vLLM and the Ascend import adapter in a fresh process."""

import os
import subprocess
import sys
from pathlib import Path

SUITE = [
    "test_runtime_patch.py",
    "distributed/test_pp_config.py",
    "distributed/test_sawtooth.py",
    "v1/core/test_sawtooth_phase_cost.py",
    "v1/core/test_sawtooth_request_ledger.py",
    "v1/core/test_sawtooth_trace.py",
    "v1/engine/test_sawtooth_engine.py",
    "v1/engine/test_sawtooth_pd_prepare.py",
    "v1/worker/test_sawtooth.py",
]


def main():
    root = Path(__file__).resolve().parents[2]
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path, help="Repository root of unmodified v0.34.0")
    parser.add_argument(
        "--full", action="store_true", help="Include scheduler, KV and RPC suites with vLLM test fixtures"
    )
    args = parser.parse_args()
    stock = args.stock.resolve()
    if not (stock / "vllm/__init__.py").is_file():
        raise SystemExit("Expected the root containing the original vllm package")
    if args.full and not (stock / "tests/v1/core/utils.py").is_file():
        raise SystemExit("--full needs the upstream tests in the selected vLLM checkout")
    env = os.environ.copy()
    bootstrap = root / "vllm_ascend/patch/sawtooth"
    env["PYTHONPATH"] = os.pathsep.join([str(bootstrap), str(stock), str(root), *filter(None, [env.get("PYTHONPATH")])])
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    tests = root / "tests/sawtooth"
    selected = [tests] if args.full else [tests / p for p in SUITE]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--noconftest",
            "-o",
            "addopts=",
            "-q",
            "-p",
            "no:cacheprovider",
            "--tb=short",
            *[str(p) for p in selected],
        ],
        cwd=root.parent,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
