# SPDX-License-Identifier: Apache-2.0
"""Opt-in, process-local v0.34 adapters. Import before loading vllm.config."""

import hashlib
import json
import linecache
import re
import sys
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path

BASE = Path(__file__).resolve().parent / "v034"
MARK = "ascend.sawtooth.v034"
HEADER = re.compile(rb"@@ -(\d+),(\d+) \+(\d+),(\d+) @@")


def apply_hunks(source, patch):
    """Apply only contiguous, exact-context, version-locked hunks. Never fuzz or search."""
    old = source.splitlines(keepends=True)
    result = []
    pos = 0
    changes = patch.splitlines(keepends=True)
    i = 2
    while i < len(changes):
        header = HEADER.fullmatch(changes[i].rstrip())
        if not header:
            raise ImportError(f"Unsupported hunk at line {i + 1}")
        start, removed, new_start, added = map(int, header.groups())
        if start <= pos or start > len(old) + 1:
            raise ImportError("Unordered patch")
        result.extend(old[pos : start - 1])
        if len(result) != new_start - 1:
            raise ImportError("Unexpected destination offset")
        pos = start - 1
        i += 1
        while i < len(changes) and not changes[i].startswith(b"@@ "):
            row = changes[i]
            i += 1
            if row == b"\n":
                row = b" \n"
            if row[:1] not in (b"+", b"-", b" "):
                raise ImportError("Invalid patch operation")
            if row[:1] != b"+":
                if pos >= len(old) or row[1:] != old[pos]:
                    raise ImportError("Patch context mismatch")
                pos += 1
            if row[:1] != b"-":
                result.append(row[1:])
        if pos != start - 1 + removed or len(result) != new_start - 1 + added:
            raise ImportError("Invalid patch size")
    result.extend(old[pos:])
    return b"".join(result)


def adapt(path, patch, hashes):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != hashes["input"]:
        raise ImportError(f"{path} is not the supported stock vLLM source")
    result = apply_hunks(data, patch.read_bytes().replace(b"\r\n", b"\n"))
    if hashlib.sha256(result).hexdigest() != hashes["output"]:
        raise ImportError(f"{path} adapter output digest mismatch")
    return result.decode("utf-8")


class AdapterLoader(SourceFileLoader):
    """Bypass stock pyc for these modules only. Preserve tracebacks and inspect source."""

    def __init__(self, name, path, source):
        super().__init__(name, path)
        self.source = source

    def get_source(self, fullname):
        return self.source

    def get_code(self, fullname):
        code = self.source_to_code(self.source, self.path)
        linecache.cache[self.path] = (len(self.source), None, self.source.splitlines(True), self.path)
        return code


class AdapterFinder:
    marker = MARK

    def __init__(self, root):
        self.modules = {}
        manifest = json.loads((BASE / "sources.json").read_text(encoding="utf8"))
        for file, hashes in manifest.items():
            rel = Path(file).relative_to("vllm")
            name = file[:-3].replace("/", ".")
            if name in sys.modules:
                raise ImportError(f"Install sawtooth before importing {name}")
            path = root / rel
            self.modules[name] = (path, adapt(path, BASE / (rel.as_posix() + ".patch"), hashes))

    def find_spec(self, fullname, path=None, target=None):
        entry = self.modules.get(fullname)
        if entry is None:
            return None
        expected, source = entry
        spec = PathFinder.find_spec(fullname, path)
        if spec is None or not spec.origin or Path(spec.origin).resolve() != expected.resolve():
            raise ImportError(f"{fullname} resolved outside the selected vLLM installation")
        spec.loader = AdapterLoader(fullname, spec.origin, source)
        return spec


def installed():
    return next((f for f in sys.meta_path if getattr(f, "marker", None) == MARK), None)


def install():
    if installed() is not None:
        return
    spec = PathFinder.find_spec("vllm")
    if not spec or not spec.origin:
        raise ImportError("Stock vLLM must be on PYTHONPATH before registration")
    # Validate every target first so no partially patched process is published.
    sys.meta_path.insert(0, AdapterFinder(Path(spec.origin).parent))


def verify_loaded():
    finder = installed()
    if finder is None:
        return
    for name, (_, source) in finder.modules.items():
        module = sys.modules.get(name)
        loader = getattr(module, "__loader__", None)
        if module is not None and getattr(loader, "source", None) != source:
            raise ImportError(f"Unpatched module in sawtooth process: {name}")
