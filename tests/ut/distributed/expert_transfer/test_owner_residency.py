# SPDX-License-Identifier: Apache-2.0
"""Owner storage and residency are independent through the real MXFP adapters."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer.expert_offload_config import ExpertOffloadTopology
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import FullExpertPool, LayerOffloadBinding
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import (
    ACL_MEMCPY_DEVICE_TO_DEVICE,
    ACL_MEMCPY_HOST_TO_DEVICE,
    TorchExpertTransfer,
)
from vllm_ascend.distributed.expert_transfer.global_store.directory import CanonicalExpertDirectory
from vllm_ascend.distributed.expert_transfer.global_store.provider import GlobalExpertSourceProvider


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8", "w4a8", "w8a8"])
@pytest.mark.parametrize("use_dp", [False, True], ids=["TP2-DP1", "TP1-DP2"])
@pytest.mark.parametrize("resident_ids", [(2, 7), (2, 5), (6, 7)])
def test_remote_residency_does_not_change_owner_or_complete_owner_pool(
    expert_factory, manager_factory, native_runtime, monkeypatch, kind, use_dp, resident_ids
):
    layers = [expert_factory(kind, experts=12, ep_size=2, ep_rank=rank, use_dp=use_dp)[0] for rank in range(2)]
    layers[0]._expert_offload_binding.initialize_storage(layers[0])
    manager = manager_factory(layers[1])
    peers = [layer._expert_offload_binding for layer in layers]
    binding = peers[1]
    expected = binding.adapter.load_experts(binding.host_store, tuple(binding.owner_layout.expert_ids), "cpu")
    assert binding.num_experts == 12
    assert binding.num_owned_experts == binding.host_store.num_experts == 6
    assert binding.num_slots == 2 and binding.slot_to_expert == (6, 7)
    assert binding.mapping.host_map.numel() == binding.lrc.num_experts == 12
    assert all(tensor.shape[0] == 6 for tensor in manager.full_pool.tensors.values())
    directory = CanonicalExpertDirectory(binding.layer_key, 12, 2, binding.adapter.output_names)
    for peer in peers:
        peer.host_store.convert_to_native_layout(peer.adapter, "cpu")
        directory.publish(peer.layer_key, peer.host_store)
    directory.seal()
    provider = GlobalExpertSourceProvider(directory)
    binding.set_source_provider(provider)
    canonical_before = {
        name: tuple(chunk.clone() for chunk in (item.data, *item.extra_data))
        for name, item in binding.host_store.prepared.items()
    }
    canonical_pointer = provider.source(2, binding.adapter.output_names[0]).data_ptr
    resident_addresses = {name: tensor.data_ptr() for name, tensor in binding.resident.items()}
    loads = tuple((eid, slot) for slot, eid in enumerate(resident_ids) if binding.slot_to_expert[slot] != eid)
    binding.load_resident(resident_ids, loads)
    assert tuple(binding.owner_layout.expert_ids) == tuple(range(6, 12))
    assert provider.directory.bundle(2).owner == 0
    assert provider.source(2, binding.adapter.output_names[0]).data_ptr == canonical_pointer
    assert binding.mapping.host_map[list(resident_ids)].tolist() == [0, 1]
    for name, tensor in binding.resident.items():
        assert tensor.data_ptr() == resident_addresses[name]
        storage = tensor.untyped_storage()
        bytes_view = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
        size = binding.host_store.prepared[name].expert_bytes
        for slot, expert_id in enumerate(resident_ids):
            torch.testing.assert_close(
                bytes_view[slot * size : (slot + 1) * size], provider.source(expert_id, name).byte_view
            )
    for name, chunks in canonical_before.items():
        prepared = binding.host_store.prepared[name]
        for before, actual in zip(chunks, (prepared.data, *prepared.extra_data)):
            torch.testing.assert_close(actual, before)

    native_runtime.calls.clear()
    transfer = Mock(wraps=TorchExpertTransfer.copy_experts)
    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", transfer)
    full, host_loads = manager.full_pool.load_layer(binding)
    owned_residents = [(slot, eid - 6) for slot, eid in enumerate(resident_ids) if eid >= 6]
    assert host_loads == 6 - len(owned_residents)
    assert transfer.call_args.kwargs["resident_loads"] == tuple(owned_residents)
    assert all(eid >= 6 and row == eid - 6 for eid, row in transfer.call_args.args[3])
    expert_bytes = sum(item.expert_bytes for item in binding.host_store.prepared.values())
    assert sum(size for direction, size in native_runtime.calls[:-1] if direction == ACL_MEMCPY_HOST_TO_DEVICE) == (
        host_loads * expert_bytes
    )
    assert sum(size for direction, size in native_runtime.calls[:-1] if direction == ACL_MEMCPY_DEVICE_TO_DEVICE) == (
        len(owned_residents) * expert_bytes
    )
    for name in expected:
        torch.testing.assert_close(full[name].float(), expected[name].float())
    assert binding.slot_to_expert == resident_ids
    transfer.reset_mock()
    assert manager.full_pool.load_layer(binding)[1] == 0
    transfer.assert_not_called()
    # Storage/pool support must not accidentally enable worker-local EP dispatch.
    with pytest.raises(NotImplementedError, match="distributed expert dispatch"):
        binding.prepare(layers[1], None)


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
def test_unmapped_remote_expert_never_aliases_an_owner_local_row(expert_factory, native_runtime, kind):
    layer, _ = expert_factory(kind, experts=12, ep_size=2, ep_rank=1)
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    before = {name: tensor.clone() for name, tensor in binding.resident.items()}
    with pytest.raises(KeyError, match="not owned"):
        binding.load_resident((2, 7), ((2, 0),))
    assert binding.slot_to_expert == (6, 7)
    for name, tensor in binding.resident.items():
        torch.testing.assert_close(tensor.float(), before[name].float())


def test_source_provider_attachment_checks_namespace_and_native_layout(expert_factory, native_runtime):
    layer, _ = expert_factory(experts=12, ep_size=2, ep_rank=1)
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    initial = binding.source_provider
    provider = SimpleNamespace(
        layer_key=replace(binding.layer_key, role="draft"),
        num_experts=12, ep_size=2, is_prepared=True, tensor_names=binding.adapter.output_names,
        field_layout=lambda name: binding.host_store.prepared[name].layout,
    )
    with pytest.raises(ValueError, match="namespace"):
        binding.set_source_provider(provider)
    provider.layer_key = binding.layer_key
    provider.field_layout = lambda name: replace(binding.host_store.prepared[name].layout, storage_format=2)
    with pytest.raises(ValueError, match="incompatible native"):
        binding.set_source_provider(provider)
    assert binding.source_provider is initial and binding.slot_to_expert == (6, 7)


def test_global_top_k_can_exceed_one_workers_resident_slots(expert_factory):
    layer, _ = expert_factory(experts=12, ep_size=2, ep_rank=1, top_k=2, slots=1)
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    assert binding.top_k == 2 and binding.num_slots == 1
    assert binding.slot_to_expert == (6,)
    assert binding.host_store.num_experts == 6 and binding.num_experts == 12


def test_checkpoint_owner_count_is_validated_before_host_store_publication(expert_factory):
    layer, _ = expert_factory(experts=12, ep_size=2, ep_rank=1)
    binding = layer._expert_offload_binding
    layer.w2_weight.data = layer.w2_weight[:2].clone()
    with pytest.raises(ValueError, match="canonical CPU shard"):
        binding.initialize_storage(layer)
    assert binding.host_store.tensors == {}
    assert binding.resident == {}


def test_npu_transfer_requires_registered_or_pinned_host_sources(expert_factory, native_runtime, monkeypatch):
    layer, _ = expert_factory()
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _: False)
    native_runtime.calls.clear()
    with pytest.raises(ValueError, match="pinned canonical or staged"):
        binding.load_resident((4, 1), ((4, 0),))
    assert native_runtime.calls == []
    assert binding.slot_to_expert == (0, 1)


@pytest.mark.parametrize(
    "changes",
    [
        {"ep_rank": 0}, {"ep_size": 4}, {"global_num_experts": 16}, {"local_num_experts": 2},
        {"placement_strategy": "round_robin"}, {"tp_size": 2}, {"num_fused_shared_experts": 1},
    ],
)
def test_binding_rejects_checkpoint_maps_that_cannot_define_complete_contiguous_owners(expert_factory, changes):
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import LayerOffloadBinding

    layer, scheme = expert_factory(experts=12, ep_size=2, ep_rank=1)
    binding = layer._expert_offload_binding
    for name, value in changes.items():
        setattr(layer.expert_map_manager, name, value)
    with pytest.raises(ValueError, match="canonical|complete experts"):
        LayerOffloadBinding(
            layer, scheme,
            ExpertOffloadConfig(enabled=True, num_device_experts=2, host_storage={"mode": "global_sharded"}),
            topology=ExpertOffloadTopology(2, 1), ep_rank=1, layer_key=binding.layer_key,
        )


@pytest.mark.parametrize(
    "mapping,loads",
    [((4, 1), ()), ((4, 1), ((5, 0),)), ((4, 4), ((4, 0), (4, 1))), ((4,), ((4, 0),))],
)
def test_binding_rejects_resident_maps_without_matching_loads_before_mutation(
    expert_factory, manager_factory, mapping, loads
):
    layer, _ = expert_factory()
    manager_factory(layer)
    binding = layer._expert_offload_binding
    before = {name: tensor.clone() for name, tensor in binding.resident.items()}
    with pytest.raises(ValueError, match="resident"):
        binding.load_resident(mapping, loads)
    assert binding.slot_to_expert == (0, 1)
    for name, tensor in binding.resident.items():
        torch.testing.assert_close(tensor.float(), before[name].float())


def test_full_pool_cannot_mix_layers_from_different_canonical_owners(expert_factory):
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import FullExpertPool

    first, _ = expert_factory(experts=12, ep_size=2, ep_rank=0)
    second, _ = expert_factory(experts=12, ep_size=2, ep_rank=1, layer_name="model.layers.1.mlp.experts")
    bindings = [layer._expert_offload_binding for layer in (first, second)]
    for layer, binding in zip((first, second), bindings):
        binding.initialize_storage(layer)
    with pytest.raises(ValueError, match="identical expert layouts"):
        FullExpertPool().allocate(bindings)
