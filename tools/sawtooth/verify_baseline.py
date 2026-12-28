# SPDX-License-Identifier: Apache-2.0
"""Offline check for the reviewed upstream inputs and migrated policy bodies."""

import ast
import sys
from hashlib import sha256
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "vllm_ascend/sawtooth"
MOVED = {
    "distributed/pp_config": "transport_config",
    "distributed/sawtooth": "config",
    "model_executor/models/sawtooth": "model",
    "v1/core/sched/saw_phase_cost": "scheduler/cost",
    "v1/engine/sawtooth_decode_split": "decode_split",
    "v1/engine/sawtooth": "engine",
    "v1/sawtooth_prepare": "input_plan",
    "v1/sawtooth_trace": "trace",
    "v1/sawtooth": "protocol",
    "v1/worker/gpu/sawtooth": "pp_handler",
}


def tree(path):
    t = path.read_text(encoding="utf-8")
    for old, new in MOVED.items():
        t = t.replace("vllm." + old.replace("/", "."), "vllm_ascend.sawtooth." + new.replace("/", "."))
    t = t.replace("from .sawtooth import", "from vllm_ascend.sawtooth.model import")
    return ast.parse(t)


def bodies(module):
    return [n for n in module.body if not isinstance(n, (ast.ImportFrom, ast.Import))]


def named(module, name):
    return next(n for n in module.body if getattr(n, "name", None) == name)


def check(name, before, after):
    def dump(nodes):
        return [ast.dump(n) for n in nodes]

    if dump(before) != dump(after):
        for a, b in zip(before, after):
            if ast.dump(a) != ast.dump(b):
                raise AssertionError(f"{name} differs: {ast.unparse(a)[:100]} vs {ast.unparse(b)[:100]}")
        raise AssertionError(f"{name}: different number of statements")


def verify(ref, stock):
    expected = next(
        stmt.value
        for stmt in tree(BASE / "compat.py").body
        if isinstance(stmt, ast.Assign) and stmt.targets[0].id == "_EXPECTED"
    )
    digests = ast.literal_eval(expected)
    for rel, expected_hash in digests.items():
        data = (stock / "vllm" / rel).read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != expected_hash:
            raise ValueError(f"Unsupported vLLM input {rel}")
    for old, new in MOVED.items():
        before = bodies(tree(ref / f"vllm/{old}.py"))
        after = bodies(tree(BASE / f"{new}.py"))
        if new == "model":
            after = [n for n in after if getattr(n, "name", None) != "make_layers"]
        check(old, before, after)
    check(
        "RPC future",
        [named(tree(ref / "vllm/v1/executor/multiproc_executor.py"), "FutureWrapper")],
        [named(tree(BASE / "rpc.py"), "FutureWrapper")],
    )
    print(f"Verified {len(digests)} upstream files, {len(MOVED)} migrated modules and the RPC future")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
