# SPDX-License-Identifier: Apache-2.0
"""Run portable tests against the prepared runtime in a fresh process."""

import os
from pathlib import Path
import subprocess
import sys

SUITE = [
    "test_build.py",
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
    runtime = Path(sys.argv[1]).resolve()
    if not (runtime / "ascend-sawtooth.json").is_file():
        raise SystemExit("Expected a prepared private runtime")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(runtime), str(root), *filter(None, [env.get("PYTHONPATH")])])
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    tests = root / "tests/sawtooth"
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
            *[str(tests / p) for p in SUITE],
        ],
        cwd=runtime,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
