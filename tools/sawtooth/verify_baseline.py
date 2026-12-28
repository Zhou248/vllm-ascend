# SPDX-License-Identifier: Apache-2.0
"""Compare the in-memory integration and extracted policy bodies to the A5 1214 baseline."""

import ast
import sys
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


def tree(path, source=None):
    t = source if source is not None else path.read_text(encoding="utf-8")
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


def scheduler(before, after):
    old, new = named(before, "Scheduler"), named(after, "Scheduler")
    methods = {}
    attrs = {}
    for part in ["admission", "decode", "eligibility", "handoff", "prefill"]:
        mod = tree(BASE / f"scheduler/{part}.py")
        for cls in mod.body:
            if not isinstance(cls, ast.ClassDef):
                continue
            for n in cls.body:
                if isinstance(n, ast.FunctionDef):
                    if n.name in methods:
                        raise AssertionError(n.name)
                    methods[n.name] = n
                elif isinstance(n, ast.Assign):
                    attrs[n.targets[0].id] = n

    class Expand(ast.NodeTransformer):
        def expand(self, node):
            call = node.value
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                return self.generic_visit(node)
            key = call.func.attr
            if key not in (
                "_init_sawtooth",
                "_init_sawtooth_graphs",
                "_sawtooth_admission",
                "_record_sawtooth_admission",
            ):
                return self.generic_visit(node)
            fn = methods.pop(key)
            if (
                ast.unparse(call.func.value) != "self"
                or call.keywords
                or [ast.unparse(a) for a in call.args] != [a.arg for a in fn.args.args[1:]]
            ):
                raise AssertionError(key)
            if isinstance(node, ast.Assign):
                if ast.unparse(node.targets[0]) != ast.unparse(fn.body[-1].value):
                    raise AssertionError(key)
                return fn.body[:-1]
            return fn.body

        visit_Expr = expand
        visit_Assign = expand

    Expand().visit(new)
    if [ast.unparse(b) for b in new.bases] != ["SawtoothAdmission", "SchedulerInterface"]:
        raise AssertionError("Scheduler MRO")
    for node in old.body:
        if isinstance(node, ast.FunctionDef):
            check(node.name, [node], [methods.pop(node.name) if node.name in methods else named(new, node.name)])
        elif isinstance(node, ast.Assign):
            check("policy class state", [node], [attrs.pop(node.targets[0].id)])
        else:
            raise AssertionError(ast.dump(node))
    if methods or attrs:
        raise AssertionError("Unverified policy members")
    print(f"Scheduler: {len(old.body)} original members matched after expanding four hook calls")


def rpc(before, after):
    rpc_module = tree(BASE / "rpc.py")
    check("FutureWrapper", [named(before, "FutureWrapper")], [named(rpc_module, "FutureWrapper")])
    fn = named(rpc_module, "validate_rpc_result")
    fn.name = "_sawtooth_rpc_result"
    executor = named(after, "MultiprocExecutor")
    idx = next(
        i
        for i, n in enumerate(executor.body)
        if ast.unparse(n).startswith("_sawtooth_rpc_result = validate_rpc_result")
    )
    executor.body[idx] = fn
    check("RPC", [n for n in bodies(before) if getattr(n, "name", None) != "FutureWrapper"], bodies(after))


def verify(ref, stock):
    sys.path.insert(0, str(BASE.parent / "patch/sawtooth"))
    from patch_sawtooth import AdapterFinder

    finder = AdapterFinder(stock / "vllm")
    for old, new in MOVED.items():
        check(old, bodies(tree(ref / f"vllm/{old}.py")), bodies(tree(BASE / f"{new}.py")))
    for name, (path, source) in finder.modules.items():
        rel = name.replace(".", "/") + ".py"
        a, b = tree(ref / rel), tree(path, source)
        if rel.endswith("sched/scheduler.py"):
            scheduler(a, b)
        elif rel.endswith("executor/multiproc_executor.py"):
            rpc(a, b)
        else:
            check(rel, a.body, b.body)
    print(f"Matched {len(MOVED)} migrated module bodies and {len(finder.modules)} integration modules")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
