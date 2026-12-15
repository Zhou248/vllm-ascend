# SPDX-License-Identifier: Apache-2.0
"""Byte-accurate CPU/native tests with deferred DMA and event retirement."""

import ctypes
import importlib.util
import logging
import mmap
import os
import random
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# Load the CPU packing module without importing the NPU plugin bootstrap.
MODULE_PATH = Path(__file__).resolve().parents[4] / "vllm_ascend/distributed/expert_transfer/staged_transfer.py"
MODULE_SPEC = importlib.util.spec_from_file_location("staged_transfer_cpu_test", MODULE_PATH)
mod = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(mod)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    compiler = [shutil.which("c++")] if shutil.which("c++") else None
    if compiler is None and importlib.util.find_spec("ziglang") is not None:
        compiler = [sys.executable, "-m", "ziglang", "c++"]
    if compiler is None:
        pytest.skip("native CPU packing tests require a C++17 compiler")
    source = Path(mod.__file__).with_name("batch_copy.cpp")
    target = tmp_path_factory.mktemp("expert-native") / ("batch.dll" if sys.platform == "win32" else "batch.so")
    platform_flags = [] if sys.platform == "win32" else ["-fPIC", "-pthread"]
    subprocess.run(
        [
            *compiler,
            "-std=c++17",
            "-O2",
            "-shared",
            *platform_flags,
            "-DEXPERT_BATCH_CPU_TEST",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(source),
            "-o",
            str(target),
        ],
        check=True,
        capture_output=True,
    )
    return ctypes.CDLL(str(target))


@pytest.fixture
def native(library):
    copy = mod.NativeBatchCopy(library)
    try:
        yield copy
    finally:
        copy.close()


class DeferredStream:
    npu_stream = 123

    def __init__(self):
        self.pending = []
        self.completed = 0
        self.syncs = 0

    def drain(self, end):
        while self.completed < end:
            target, source, size, _ = self.pending[self.completed]
            ctypes.memmove(target, source, size)
            self.completed += 1

    def synchronize(self):
        self.syncs += 1
        self.drain(len(self.pending))


class DeferredEvent:
    def record(self, stream):
        self.stream = stream
        self.end = len(stream.pending)

    def synchronize(self):
        self.stream.drain(self.end)


@pytest.fixture
def pipeline(native, monkeypatch):
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(Event=DeferredEvent, stream=lambda _: nullcontext()), raising=False
    )
    transfer = mod.StagedExpertTransfer(torch.empty(256, dtype=torch.uint8), native)
    # Deliberately consume source pointers only at an event/stream fence.
    monkeypatch.setattr(native, "submit", lambda copies, stream: stream.pending.extend(copies))
    try:
        yield transfer
    finally:
        transfer.close()


@pytest.mark.parametrize("size", [1, 63, 64, 127, 128, 129, 1024 * 1024 + 7])
def test_native_pack_splits_one_span_without_touching_guards(native, size):
    source = (ctypes.c_ubyte * size)(*(i % 251 for i in range(size)))
    destination = (ctypes.c_ubyte * (size + 128))(*([197] * (size + 128)))
    native.fill(ctypes.addressof(destination) + 53, [(0, ctypes.addressof(source), size, 1)])
    assert bytes(destination)[:53] == bytes([197]) * 53
    assert bytes(destination)[53 : 53 + size] == bytes(source)
    assert bytes(destination)[53 + size :] == bytes([197]) * 75


def test_native_random_spans_and_repeated_helper_lifetime(native):
    generator = random.Random(1101)
    for _ in range(100):
        sources = [bytes([i + 1]) * generator.randrange(1, 4096) for i in range(generator.randrange(1, 10))]
        buffers = [ctypes.create_string_buffer(value) for value in sources]
        result = ctypes.create_string_buffer(sum(map(len, sources)))
        copies = [(0, ctypes.addressof(buf), len(value), 1) for buf, value in zip(buffers, sources)]
        native.fill(ctypes.addressof(result), copies)
        assert result.raw == b"".join(sources)
    native.fill(0, [])


def test_native_batch_submission_preserves_raw_bytes(native):
    source = ctypes.create_string_buffer(b"NZ padding and packed scales")
    destination = ctypes.create_string_buffer(len(source))
    native.submit([(ctypes.addressof(destination), ctypes.addressof(source), len(source), 1)], DeferredStream())
    assert destination.raw == source.raw


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_staging_size_rejects_invalid_experts(size):
    with pytest.raises(ValueError):
        mod.staging_bytes(size, 2)
    with pytest.raises(ValueError, match="experts_per_bank"):
        mod.staging_bytes(128, size)


@pytest.mark.parametrize("count", [1, 2, 4])
def test_staging_capacity_keeps_two_banks(count):
    assert mod.BANK_COUNT == 2
    assert mod.staging_bytes(65, count) == 2 * count * 128


def test_staging_budget_and_plan_boundaries():
    assert mod.staging_bytes(13369344, 2) == 53477376
    plans = mod.plan_batches([(2000, 1000, 300, 1), (5000, 4000, 20, 3), (8000, 7000, 7, 1)], 128)
    assert plans == [
        (True, ((2000, 1000, 128, 1),)),
        (True, ((2128, 1128, 128, 1),)),
        (True, ((2256, 1256, 44, 1),)),
        (False, ((5000, 4000, 20, 3),)),
        (True, ((8000, 7000, 7, 1),)),
    ]


def test_event_initialization_failure_closes_native_helper(monkeypatch):
    released = []

    def fail():
        raise RuntimeError("event initialization failed")

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=fail), raising=False)
    native = SimpleNamespace(close=lambda: released.append(True))
    with pytest.raises(RuntimeError, match="event initialization failed"):
        mod.StagedExpertTransfer(torch.empty(256, dtype=torch.uint8), native)
    assert released == [True]


def test_resident_only_copy_preserves_order_without_cpu_fill(pipeline, monkeypatch):
    source = ctypes.create_string_buffer(b"resident-only")
    target = ctypes.create_string_buffer(len(source))

    def fail(*_):
        raise AssertionError("resident bytes must not be staged")

    monkeypatch.setattr(pipeline.native, "fill", fail)
    pipeline.copy([(ctypes.addressof(target), ctypes.addressof(source), len(source), 3)], DeferredStream())
    assert target.raw == source.raw


@pytest.mark.parametrize("descriptor", [(1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 0, 1), (1, 1, 1, 2)])
def test_invalid_descriptor_is_rejected_before_submission(descriptor):
    with pytest.raises(ValueError):
        mod.plan_batches([descriptor], 128)


def test_pipeline_preserves_multiple_bank_reuse_and_d2d_order(pipeline):
    source = ctypes.create_string_buffer(bytes(i % 251 for i in range(1041)))
    resident = ctypes.create_string_buffer(b"resident-padding")
    target = ctypes.create_string_buffer(1041 + len(resident))
    stream = DeferredStream()
    parameters = [
        (ctypes.addressof(target), ctypes.addressof(source), 521, 1),
        (ctypes.addressof(target) + 521, ctypes.addressof(resident), len(resident), 3),
        (ctypes.addressof(target) + 521 + len(resident), ctypes.addressof(source) + 521, 520, 1),
    ]
    pipeline.copy(parameters, stream)
    assert target.raw == source.raw[:521] + resident.raw + source.raw[521:1041]
    assert stream.syncs == 1
    assert not any(pipeline.in_flight)
    pipeline.copy([], stream)
    assert stream.syncs == 1


def test_partial_submit_failure_drains_and_poison_prevents_reuse(pipeline, monkeypatch):
    source = ctypes.create_string_buffer(b"physical-padding" * 50)
    target = ctypes.create_string_buffer(len(source))
    stream = DeferredStream()

    def fail(copies, stream):
        stream.pending.extend(copies[:1])
        raise RuntimeError("partial submission")

    monkeypatch.setattr(pipeline.native, "submit", fail)
    parameters = [(ctypes.addressof(target), ctypes.addressof(source), len(source), 1)]
    with pytest.raises(RuntimeError, match="partial submission"):
        pipeline.copy(parameters, stream)
    assert stream.completed == len(stream.pending) == 1
    assert target.raw[:128] == source.raw[:128]
    with pytest.raises(RuntimeError, match="closed or failed"):
        pipeline.copy(parameters, stream)


def test_fill_failure_is_drained_and_close_is_idempotent(pipeline, monkeypatch):
    def fail(*_):
        raise RuntimeError("packing failure")

    monkeypatch.setattr(pipeline.native, "fill", fail)
    stream = DeferredStream()
    with pytest.raises(RuntimeError, match="packing failure"):
        pipeline.copy([(1, 1, 128, 1)], stream)
    assert not stream.pending
    assert stream.syncs == 1
    pipeline.close()
    pipeline.close()


def test_event_record_failure_drains_partial_dma(pipeline, monkeypatch):
    source = ctypes.create_string_buffer(b"x" * 256)
    target = ctypes.create_string_buffer(256)

    def fail(_):
        raise RuntimeError("record failure")

    monkeypatch.setattr(pipeline.events[0], "record", fail)
    stream = DeferredStream()
    with pytest.raises(RuntimeError, match="record failure"):
        pipeline.copy([(ctypes.addressof(target), ctypes.addressof(source), 256, 1)], stream)
    assert target.raw[:128] == source.raw[:128]
    assert stream.completed == len(stream.pending)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux RUSAGE_THREAD and anonymous mappings")
def test_four_copy_threads_measure_each_fill(native):
    size = 256 * mmap.PAGESIZE
    source = ctypes.create_string_buffer(b"x" * size)
    copies = [(0, ctypes.addressof(source), size, 1)]
    with mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as destination:
        destination.madvise(mmap.MADV_NOHUGEPAGE)
        address = ctypes.addressof(ctypes.c_char.from_buffer(destination))
        cold = native.fill(address, copies, True)
        warm = native.fill(address, copies, True)
        assert destination[:] == source.raw[:size]
        for stats in (cold, warm):
            assert len(stats.copy_ns) == 4
            assert min(stats.copy_ns) > 0
            assert all(cpu >= 0 for cpu in stats.cpu)
            assert max(stats.copy_ns) <= stats.h2h_ns <= stats.pack_ns
        # First write faults in each worker's own quarter of the destination.
        assert all(count >= 64 for count in cold.minor_faults)
        assert all(0 <= b < a for a, b in zip(cold.minor_faults, warm.minor_faults))
        assert native.fill(address, copies) is None


def test_h2h_stats_per_fill_only(pipeline, monkeypatch):
    source = ctypes.create_string_buffer(b"x" * 300)
    target = ctypes.create_string_buffer(300)
    stream = DeferredStream()
    records = []
    monkeypatch.setattr(
        logging.getLogger("vllm"), "info", lambda msg, *args: records.append((stream.syncs, msg % args))
    )
    params = [(ctypes.addressof(target), ctypes.addressof(source), 300, 1)]
    pipeline.copy(params, stream)
    assert not records
    pipeline.log_h2h_stats = True
    pipeline.rank = 1
    pipeline.copy(params, stream)
    pipeline.copy([(ctypes.addressof(target), ctypes.addressof(source), 300, 3)], stream)
    assert len(records) == 3
    for index, (syncs, line) in enumerate(records):
        assert syncs == 2
        assert f"rank=1 seq={index + 1} bank={index % 2} bytes={min(128, 300 - 128 * index)} " in line
        assert all(key in line for key in ("h2h_us=", "pack_us=", "copy_us=", "minor_faults=", "cpu="))


@pytest.mark.skipif(sys.platform != "linux", reason="native Linux thread IDs")
def test_packing_thread_ids_include_packer_and_helpers(pipeline):
    ids = pipeline.thread_ids
    assert len(ids) == len(set(ids)) == mod.PACK_THREADS
    assert ids[0] == pipeline.packer.submit(mod.threading.get_native_id).result()
    assert mod.threading.get_native_id() not in ids
    assert all(os.path.isdir(f"/proc/self/task/{tid}") for tid in ids)
    pipeline.close()
    assert pipeline.thread_ids == ()
