# SPDX-License-Identifier: Apache-2.0
"""Bounded two-bank H2D pipeline with two resident CPU packing threads."""

from __future__ import annotations

import ctypes
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

BANK_COUNT = 2
EXPERTS_PER_BANK = 2
STAGING_ALIGNMENT = 64
HOST_TO_DEVICE = 1
DEVICE_TO_DEVICE = 3


def staging_bytes(expert_bytes):
    """Reserve two complete experts per bank, including physical field padding."""
    if type(expert_bytes) is not int or expert_bytes <= 0:
        raise ValueError("staging requires a positive physical expert byte count")
    aligned = (expert_bytes + STAGING_ALIGNMENT - 1) // STAGING_ALIGNMENT * STAGING_ALIGNMENT
    return BANK_COUNT * EXPERTS_PER_BANK * aligned


class NativeBatchCopy:
    """Own a helper thread and the native batch ABI; no per-call thread creation."""

    def __init__(self, library=None):
        if library is None:
            # Compile only at coordinator startup, never during graph callbacks.
            import torch_npu
            from torch.utils.cpp_extension import load

            npu = Path(torch_npu.__file__).parent
            path = load(
                name="ascend_expert_batch",
                sources=[str(Path(__file__).with_name("batch_copy.cpp"))],
                extra_cflags=["-O2", "-pthread"],
                extra_include_paths=[str(npu / "include")],
                extra_ldflags=[f"-L{npu / 'lib'}", f"-Wl,-rpath,{npu / 'lib'}", "-ltorch_npu", "-ldl", "-pthread"],
                is_python_module=False,
            )
            library = ctypes.CDLL(path)
        self.library = library
        pointer = ctypes.c_void_p
        library.expert_batch_create.restype = pointer
        library.expert_batch_destroy.argtypes = [pointer]
        library.expert_batch_pack.argtypes = [pointer, pointer, pointer, pointer, ctypes.c_size_t]
        library.expert_batch_pack.restype = ctypes.c_int
        library.expert_batch_submit.argtypes = [pointer, pointer, pointer, pointer, pointer, ctypes.c_size_t, pointer]
        library.expert_batch_submit.restype = ctypes.c_int
        self.context = library.expert_batch_create()
        if not self.context:
            raise RuntimeError("Cannot create expert batch copy helper or load CANN")

    @staticmethod
    def _arrays(copies):
        pointers = ctypes.c_size_t * len(copies)
        return pointers(*(c[1] for c in copies)), pointers(*(c[0] for c in copies)), pointers(*(c[2] for c in copies))

    def fill(self, address, copies):
        offset = 0
        spans = []
        for _, source, size, _ in copies:
            spans.append((address + offset, source, size))
            offset += size
        if self.library.expert_batch_pack(self.context, *self._arrays(spans), len(spans)):
            raise RuntimeError("Native expert bank packing failed")

    def submit(self, copies, stream):
        kinds = (ctypes.c_int * len(copies))(*(c[3] for c in copies))
        error = self.library.expert_batch_submit(
            self.context, *self._arrays(copies), kinds, len(copies), stream.npu_stream
        )
        if error:
            raise RuntimeError(f"Native expert batch submission failed: ACL error {error}")

    def close(self):
        if self.context:
            self.library.expert_batch_destroy(self.context)
            self.context = None


def plan_batches(parameters, capacity):
    """Keep descriptor order and allocation boundaries; split oversized physical fields."""
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("staging bank capacity must be positive")
    plans, batch, used = [], [], 0
    for target, source, size, direction in parameters:
        if size <= 0 or source <= 0 or target <= 0 or direction not in (HOST_TO_DEVICE, DEVICE_TO_DEVICE):
            raise ValueError("invalid expert copy descriptor")
        if direction == DEVICE_TO_DEVICE:
            if batch:
                plans.append((True, tuple(batch)))
                batch, used = [], 0
            plans.append((False, ((target, source, size, direction),)))
            continue
        offset = 0
        while offset < size:
            count = min(size - offset, capacity - used)
            batch.append((target + offset, source + offset, count, direction))
            used += count
            offset += count
            if used == capacity:
                plans.append((True, tuple(batch)))
                batch, used = [], 0
    if batch:
        plans.append((True, tuple(batch)))
    return plans


class StagedExpertTransfer:
    """Coordinator-owned banks; serialize transfers and retire DMA before reuse."""

    def __init__(self, staging, native=None):
        if staging.numel() % (BANK_COUNT * STAGING_ALIGNMENT):
            raise ValueError("staging must contain two equally sized aligned banks")
        if not staging.numel():
            raise ValueError("staging must not be empty")
        self.staging = staging
        self.capacity = staging.numel() // BANK_COUNT
        self.native = native if native is not None else NativeBatchCopy()
        self.lock = threading.Lock()
        self.failed = False
        self.closed = False
        self.stream = None
        self.in_flight = [False] * BANK_COUNT
        self.packer = None
        try:
            self.events = [torch.npu.Event() for _ in range(BANK_COUNT)]
            self.packer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="expert-bank-fill")
            self.packer.submit(lambda: None).result()
        except BaseException:
            if self.packer is not None:
                self.packer.shutdown(wait=True)
            self.native.close()
            raise

    def copy(self, parameters, stream):
        # All descriptors come from the existing full-bundle validation first.
        plans = plan_batches(parameters, self.capacity)
        fills = [batch for staged, batch in plans if staged]
        with self.lock:
            if self.closed or self.failed:
                raise RuntimeError("expert staging is closed or failed; restart the worker")
            if not plans:
                return
            self.stream = stream
            pending = None
            index = 0
            try:
                with torch.npu.stream(stream):
                    for staged, batch in plans:
                        if not staged:
                            self.native.submit(batch, stream)
                            continue
                        bank = index % BANK_COUNT
                        address = self.staging.data_ptr() + bank * self.capacity
                        if pending is None:
                            pending = self.packer.submit(self.native.fill, address, batch)
                        pending.result()
                        pending = None
                        offset = 0
                        copies = []
                        for target, _, size, direction in batch:
                            copies.append((target, address + offset, size, direction))
                            offset += size
                        self.native.submit(copies, stream)
                        self.events[bank].record(stream)
                        self.in_flight[bank] = True
                        index += 1
                        if index < len(fills):
                            other = index % BANK_COUNT
                            # Submit current bank before waiting to recycle the next.
                            if self.in_flight[other]:
                                self.events[other].synchronize()
                                self.in_flight[other] = False
                            pending = self.packer.submit(
                                self.native.fill, self.staging.data_ptr() + other * self.capacity, fills[index]
                            )
            except BaseException:
                self.failed = True
                raise
            finally:
                # Also drain partial submissions and pending fills on every failure.
                try:
                    if pending is not None:
                        pending.result()
                finally:
                    try:
                        stream.synchronize()
                    except BaseException:
                        self.failed = True
                        raise
                    self.in_flight = [False] * BANK_COUNT

    def close(self):
        with self.lock:
            if self.closed:
                return
            if self.stream is not None:
                self.stream.synchronize()
            self.packer.shutdown(wait=True)
            self.native.close()
            self.closed = True
