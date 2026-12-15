# SPDX-License-Identifier: Apache-2.0
"""Single-container canonical byte mappings, without network weight copies."""

from __future__ import annotations

import ctypes
import mmap
import os
from dataclasses import dataclass

import torch

from ..expert_offload_utils import PreparedExpertTensor
from .owner import ExpertOwnerLayout
from .provider import GlobalExpertSourceProvider
from .types import ExpertLayerKey, NativeExpertLayout


# Linux UAPI (asm-generic/mman-common.h). Python 3.12 may omit the constant.
_MADV_POPULATE_READ = getattr(mmap, "MADV_POPULATE_READ", 22)


@dataclass(frozen=True)
class SharedShardDescriptor:
    layer_key: ExpertLayerKey
    owner_layout: ExpertOwnerLayout
    path: str
    nbytes: int
    fields: tuple[tuple[str, NativeExpertLayout, int], ...]


class MappedExpertShard:
    """Retain an OS mapping and exact native fields until all DMA is drained."""

    def __init__(self, descriptor, fd, region):
        self.descriptor = descriptor
        self.owner_layout = descriptor.owner_layout
        self.fd = fd
        self.region = region
        self.prepared = {}
        data = torch.frombuffer(region, dtype=torch.uint8, count=descriptor.nbytes)
        intervals = []
        for name, layout, offset in descriptor.fields:
            size = self.owner_layout.num_owned_experts * layout.expert_bytes
            if name in self.prepared or offset < 0 or offset + size > descriptor.nbytes:
                raise ValueError("shared canonical fields exceed their region or repeat a name")
            intervals.append((offset, offset + size))
            rows = data.narrow(0, offset, size).view(self.owner_layout.num_owned_experts, layout.expert_bytes)
            self.prepared[name] = PreparedExpertTensor(rows, layout.expert_bytes, layout=layout)
        intervals.sort()
        if not intervals or any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("shared canonical fields must be nonempty and disjoint")

    @classmethod
    def publish(cls, layer_key, store, *, local_touch=False):
        fields = []
        size = 0
        for name, item in store.prepared.items():
            if item.layout is None:
                raise ValueError("shared publication requires prepared native layouts")
            fields.append((name, item.layout, size))
            size += store.num_experts * item.expert_bytes
        if not size:
            raise ValueError("shared publication requires a prepared owner shard")
        fd = os.memfd_create("vllm-expert-owner", os.MFD_CLOEXEC)
        region = None
        try:
            os.ftruncate(fd, size)
            region = mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
            descriptor = SharedShardDescriptor(
                layer_key, store.owner_layout, f"/proc/{os.getpid()}/fd/{fd}", size, tuple(fields)
            )
            mapped = cls(descriptor, fd, region)
            for name, item in mapped.prepared.items():
                for row, expert_id in enumerate(store.owner_layout.expert_ids):
                    source = store.source(expert_id, name)
                    if local_touch:
                        # Keep first writes on the affinity-scoped owner thread, outside
                        # PyTorch's process-wide intra-op pool. Both spans are CPU bytes.
                        target = item.source_span(row)
                        if source.nbytes != target.nbytes:
                            raise ValueError("canonical expert byte counts differ")
                        ctypes.memmove(target.data_ptr, source.data_ptr, source.nbytes)
                    else:
                        item.data[row].copy_(source.byte_view)
            return mapped
        except BaseException:
            if region is not None:
                region.close()
            os.close(fd)
            raise

    @classmethod
    def open(cls, descriptor):
        fd = os.open(descriptor.path, os.O_RDONLY | os.O_CLOEXEC)
        region = None
        try:
            if os.fstat(fd).st_size != descriptor.nbytes:
                raise ValueError("shared canonical region length differs from its manifest")
            # A private writable view avoids read-only tensor warnings. Canonical
            # bytes are immutable: no page is written or privately copied here.
            region = mmap.mmap(fd, descriptor.nbytes, access=mmap.ACCESS_COPY)
            return cls(descriptor, fd, region)
        except BaseException:
            if region is not None:
                region.close()
            os.close(fd)
            raise

    def prefault_read(self) -> bool:
        """Populate this process's peer PTEs without writing the private mapping."""
        try:
            self.region.madvise(_MADV_POPULATE_READ)
            return True
        except (AttributeError, OSError, ValueError):
            # Older kernels or restricted containers may reject the advice.
            # Read one byte per page, including any partial last page, without
            # materializing the shard or triggering a private copy on write.
            for offset in range(0, len(self.region), mmap.PAGESIZE):
                _ = self.region[offset]
            return False

    def source(self, expert_id, name):
        return self.prepared[name].source_span(self.owner_layout.local_row(expert_id))

    def close(self):
        self.prepared.clear()
        if self.region is not None:
            self.region.close()
            self.region = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class StagedExpertSourceProvider(GlobalExpertSourceProvider):
    """Mapped bytes with the coordinator's double-buffered NPU transfer."""

    def __init__(self, directory, batch_transfer):
        super().__init__(directory)
        self.batch_transfer = batch_transfer
