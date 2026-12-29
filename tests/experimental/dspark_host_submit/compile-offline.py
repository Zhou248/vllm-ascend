import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from vllm_ascend.ops.triton.target_metadata_prepare import _target_ring, _target_slots

target = GPUTarget("npu", "Ascend910_9391", 0)
results = []
for dtype in ("i32", "i64"):
    for ratio in (1, 2, 128):
        sig = {k: "*" + dtype for k in ("S", "P", "Q", "O", "F")}
        const = dict(
            N=257,
            ACTUAL=4,
            TOKENS=249,
            RATIO=ratio,
            CACHE=128,
            C2=ratio == 2,
            HAS_POS=True,
            SKIP=False,
            OS=2,
            BLOCK=256,
        )

        for k in ("N", "ACTUAL", "TOKENS"):
            const.pop(k)
            sig[k] = "i32"
        sig["O"] = "*i32"
        c = triton.compile(ASTSource(_target_slots, sig, const), target=target)
        results.append(dict(kernel="target_slots", dtype=dtype, ratio=ratio, artifacts=list(c.asm)))
    for skip in (False, True):
        sig = {k: "*" + dtype for k in ("Q", "L", "P", "BT", "R", "SP")}
        sig["M"] = "*i1"
        const = dict(NR=16, NT=257, ACTUAL=15, TOKENS=249, SKIP=skip, BS=1024, RS=16, BLOCK=256)

        for k in ("NR", "NT", "ACTUAL", "TOKENS"):
            const.pop(k)
            sig[k] = "i32"
        sig["Q"] = "*i32"
        sig["L"] = "*i32"
        sig["BT"] = "*i32"
        c = triton.compile(ASTSource(_target_ring, sig, const), target=target)
        results.append(dict(kernel="target_ring", dtype=dtype, skip=skip, artifacts=list(c.asm)))
Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2))
print(json.dumps(results))
