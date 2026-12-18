# SPDX-License-Identifier: Apache-2.0
"""Staging topology and owner first-touch tests without NPU hardware."""

import mmap
import os
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.expert_transfer import eager_coordinator as coordinator
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import packing_thread_ids
from vllm_ascend.distributed.expert_transfer.global_store.shared import MappedExpertShard


def test_staging_cpus_intersect_and_partition():
    topology = {0: range(8), 2: range(8, 32), 3: range(8, 32)}
    allowed = set(range(20))
    assert coordinator._staging_cpus(2, topology, allowed) == set(range(8, 14))
    assert coordinator._staging_cpus(3, topology, allowed) == set(range(14, 20))
    assert coordinator._staging_cpus(1, topology, allowed) == set()
    assert coordinator._staging_cpus(2, topology, {8, 9}) == set()
    assert coordinator._staging_cpus(2, topology, set(range(8, 12))) == set(range(8, 12))


def test_resolve_physical_device_and_restore_on_error(monkeypatch):
    monkeypatch.setattr(
        coordinator, "current_platform", SimpleNamespace(visible_device_id_to_physical_device_id=lambda idx: idx + 2)
    )
    monkeypatch.setattr(coordinator.subprocess, "check_output", lambda *a, **kw: "NPU2 X UB 8-23\nNPU3 UB X 8-23")
    allowed = set(range(32))
    masks = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda tid: allowed)
    monkeypatch.setattr(os, "sched_setaffinity", lambda tid, cpus: masks.append((tid, cpus)))
    cpus = coordinator._resolve_staging_cpus(SimpleNamespace(index=1))
    assert cpus == set(range(16, 24))
    with pytest.raises(RuntimeError, match="allocation"):
        with coordinator._staging_affinity(cpus):
            raise RuntimeError("allocation")
    assert masks == [(0, cpus), (0, allowed)]

    def absent(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(coordinator.subprocess, "check_output", absent)
    assert not coordinator._resolve_staging_cpus(SimpleNamespace(index=0))


def test_local_touch_preserves_owner_bytes(expert_factory, native_runtime):
    layer, _ = expert_factory(experts=12, ep_size=2, ep_rank=1, log_h2h_stats=True)
    binding = layer._expert_offload_binding
    assert binding.log_h2h_stats
    binding.initialize_storage(layer)
    store = binding.host_store
    store.convert_to_native_layout(binding.adapter, "cpu")
    shard = MappedExpertShard.publish(binding.layer_key, store, local_touch=True)
    try:
        for name in store.prepared:
            for expert in store.owner_layout.expert_ids:
                assert torch.equal(shard.source(expert, name).byte_view, store.source(expert, name).byte_view)
    finally:
        shard.close()


def test_packing_ids_only_for_active_staging():
    runner = SimpleNamespace(model=SimpleNamespace())
    assert not packing_thread_ids(runner)
    manager = runner.model._expert_offload_manager = SimpleNamespace(eager_coordinator=None)
    assert not packing_thread_ids(runner)
    manager.eager_coordinator = SimpleNamespace(batch_transfer=None)
    assert not packing_thread_ids(runner)
    manager.eager_coordinator.batch_transfer = SimpleNamespace(thread_ids=(10, 11, 12, 13))
    assert packing_thread_ids(runner) == (10, 11, 12, 13)


@pytest.mark.parametrize("supported", [True, False])
def test_peer_prefault_is_read_only_and_includes_partial_page(supported):
    reads = []

    class Region:
        def madvise(self, advice):
            assert advice == getattr(mmap, "MADV_POPULATE_READ", 22)
            if not supported:
                raise OSError("unsupported")

        def __len__(self):
            return 2 * mmap.PAGESIZE + 1

        def __getitem__(self, offset):
            reads.append(offset)
            return 1

    shard = object.__new__(MappedExpertShard)
    shard.region = Region()
    assert shard.prefault_read() is supported
    assert reads == ([] if supported else [0, mmap.PAGESIZE, 2 * mmap.PAGESIZE])


def test_peer_prefault_preserves_shared_mapping(expert_factory, native_runtime):
    layer, _ = expert_factory(experts=12, ep_size=2, ep_rank=1)
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    store = binding.host_store
    store.convert_to_native_layout(binding.adapter, "cpu")
    owner = MappedExpertShard.publish(binding.layer_key, store)
    try:
        peer = MappedExpertShard.open(owner.descriptor)
        try:
            expected = owner.region[:]
            peer.prefault_read()
            assert peer.region[:] == owner.region[:] == expected
            # A private write on the peer would break visibility of the owner's change.
            owner.region[0] ^= 1
            assert peer.region[0] == owner.region[0]
        finally:
            peer.close()
    finally:
        owner.close()


def test_physical_link_matrix_uses_disjoint_slices(monkeypatch):
    monkeypatch.setattr(
        coordinator, "current_platform", SimpleNamespace(visible_device_id_to_physical_device_id=lambda idx: 1 - idx)
    )
    topology = "  Phy-ID0 Phy-ID1\nPhy-ID0 X SIO\nPhy-ID1 SIO X"
    monkeypatch.setattr(coordinator.subprocess, "check_output", lambda *a, **kw: topology)
    monkeypatch.setattr(os, "sched_getaffinity", lambda tid: set(range(8, 24)))
    assert coordinator._resolve_staging_cpus(SimpleNamespace(index=0)) == set(range(16, 24))
    assert coordinator._resolve_staging_cpus(SimpleNamespace(index=1)) == set(range(8, 16))
    monkeypatch.setattr(os, "sched_getaffinity", lambda tid: set(range(4)))
    assert not coordinator._resolve_staging_cpus(SimpleNamespace(index=0))
