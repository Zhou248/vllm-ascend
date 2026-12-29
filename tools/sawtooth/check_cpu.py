# SPDX-License-Identifier: Apache-2.0
"""Run portable tests against the paired vLLM checkout and the Ascend platform and worker patches in a fresh process."""

import os
import subprocess
import sys
from pathlib import Path

SUITE = {
    "test_runtime_patch.py",
    "test_pp_config.py",
    "test_sawtooth.py",
    "test_sawtooth_phase_cost.py",
    "test_sawtooth_request_ledger.py",
    "test_sawtooth_trace.py",
    "test_sawtooth_engine.py",
    "test_sawtooth_pd_prepare.py",
    "test_graph_split_contract.py",
    "test_sawtooth_decode_pad_split.py",
}


def main():
    root = Path(__file__).resolve().parents[2]
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path, help="Repository root of the paired vLLM checkout")
    parser.add_argument(
        "--full", action="store_true", help="Include scheduler, KV and RPC suites with vLLM test fixtures"
    )
    parser.add_argument(
        "--offline-a5",
        action="store_true",
        help="Use the A5 target for Triton imports in an unprivileged CPU-only test container",
    )
    args = parser.parse_args()
    stock = args.stock.resolve()
    if not (stock / "vllm/__init__.py").is_file():
        raise SystemExit("Expected the root containing the matching vllm package")
    if args.full and not (stock / "tests/v1/core/utils.py").is_file():
        raise SystemExit("--full needs the upstream tests in the selected vLLM checkout")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(stock), str(root), *filter(None, [env.get("PYTHONPATH")])])
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    tests = root / "tests/sawtooth"
    shared = stock / "tests/v1/layered_pp"
    if not shared.is_dir():
        raise SystemExit("Missing Layered PP tests in the selected vLLM checkout")
    selected = (
        [tests, shared, stock / "tests/v1/core/test_layered_pp_scheduler.py"]
        if args.full
        else [
            p
            for folder in (tests, shared)
            for p in sorted(folder.rglob("test_*.py"))
            if p.name in SUITE and p.parent.name != "models"
        ]
    )
    subprocess.run(
        [
            sys.executable,
            *(
                [
                    "-c",
                    "import sys, pytest, triton\n"
                    "triton.runtime.driver.active.utils.get_arch=lambda: 'Ascend950'\n"
                    "sys.exit(pytest.main(sys.argv[1:]))",
                ]
                if args.offline_a5
                else ["-m", "pytest"]
            ),
            *(["-p", "vllm_ascend.patch.platform", "-p", "vllm_ascend.patch.worker"] if args.full else []),
            "--noconftest",
            "--import-mode=importlib",
            "-o",
            "addopts=",
            "-o",
            "markers=cpu_test: tests that do not require an accelerator",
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
