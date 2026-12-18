# SPDX-License-Identifier: Apache-2.0
"""Real N-rank Gloo exchanges with native-layout/ACL doubles; no NPU is acquired."""

import multiprocessing as mp
import traceback
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer.eager_coordinator import (
    EagerExpertCoordinator,
    ExpertOffloadControl,
    TransferWaitStats,
)
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import requires_dp_sync


def test_transfer_wait_alternating_fast_rank_and_all_hits(monkeypatch):
    stats = TransferWaitStats(2)
    stats.record([(1_000_000, 0), (4_000_000, 3)])
    stats.record([(12_500_000, 2), (12_000_000, 1)])
    stats.record([(14_000_000, 0), (24_000_000, 0)])
    assert stats.rounds == 3 and stats.transfer_rounds == 2
    assert stats.loads == [2, 4]
    assert stats.wait_ns == [3_000_000, 500_000]
    logs = []
    monkeypatch.setattr("vllm_ascend.distributed.expert_transfer.eager_coordinator.logger.info",
                        lambda fmt, *args: logs.append(fmt % args))
    stats.log(True)
    assert "fast_rank_wait_total_ms=3.500" in logs[0]


def test_transfer_wait_sums_each_early_rank():
    stats = TransferWaitStats(3)
    stats.record([(100, 1), (200, 2), (400, 3)])
    stats.record([(500, 1), (500, 0), (500, 1)])
    assert stats.wait_ns == [300, 200, 0]


def _physical_signatures(binding, view, count):
    values = torch.zeros(count, dtype=torch.float64)
    for name, prepared in binding.host_store.prepared.items():
        tensor = getattr(view, name)
        storage = tensor.untyped_storage()
        data = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(), ), (1, ))
        rows = data[:count * prepared.expert_bytes].reshape(count, prepared.expert_bytes)
        values += rows.to(torch.float64).sum(dim=1)
    return values


def _alltoall_reference(x, ids, weights, signatures):
    """Exchange actual N-rank tensor payloads and combine weighted results."""
    local_count = len(signatures)
    flat_ids = ids.reshape(-1)
    owners = flat_ids // local_count
    order = torch.argsort(owners, stable=True)
    counts = torch.bincount(owners, minlength=dist.get_world_size())
    received = torch.empty_like(counts)
    dist.all_to_all_single(received, counts)
    send_splits, recv_splits = counts.tolist(), received.tolist()
    send_x = (x.repeat_interleave(ids.shape[1], dim=0) * weights.reshape(-1, 1))[order]
    send_ids = (flat_ids % local_count)[order]
    recv_x = torch.empty(sum(recv_splits), x.shape[1], dtype=x.dtype)
    recv_ids = torch.empty(sum(recv_splits), dtype=ids.dtype)
    dist.all_to_all_single(recv_x, send_x, recv_splits, send_splits)
    dist.all_to_all_single(recv_ids, send_ids, recv_splits, send_splits)
    calculated = recv_x * signatures[recv_ids, None]
    returned = torch.empty_like(send_x)
    dist.all_to_all_single(returned, calculated, send_splits, recv_splits)
    ordered = torch.empty_like(returned)
    ordered[order] = returned
    return ordered.reshape(len(x), ids.shape[1], x.shape[1]).sum(dim=1)


def _partition_tokens(total, size):
    rows = (total + size - 1) // size
    return tuple(max(0, min(rows, total - rank * rows)) for rank in range(size))


def _rounds(size, use_dp):
    uneven = tuple((rank + 1) % 4 for rank in range(size)) if use_dp else _partition_tokens(2 * size + 1, size)
    single = (1, ) + (0, ) * (size - 1)
    last_active = (0, ) * (size - 1) + (size + 1, ) if use_dp else _partition_tokens(size - 1, size)
    # Each tuple is counts, route family, prefill ranks, complete-owner mode.
    return [
        (single, "hot", (), False),
        (single, "hot", (), False),
        (uneven, "churn", (), False),
        ((3, ) * size, "overflow", (), True),
        (uneven, "churn", (next(rank for rank, count in enumerate(uneven) if count), ), True),
        (single, "hot", (), False),
        (last_active, "hot", (), False),
        ((0, ) * size, "profile", (), True),
    ]


def _route_ids(counts, family, rank, size, use_dp):
    total = sum(counts)
    rows = max(1, counts[rank]) if use_dp else max(1, (total + size - 1) // size)
    if family == "profile":
        rows = 3
    offset = sum(counts[:rank])
    result = []
    for index in range(rows):
        token = offset + index
        if family == "hot":
            pair = [6 * size - 2, 6 * size - 1]
        elif family == "churn":
            owner = (token + 1) % size
            pair = [owner * 6 + 4, owner * 6 + 5]
        else:
            pair = [(2 * token) % (6 * size), (2 * token + 1) % (6 * size)]
        result.append(pair)
    return torch.tensor(result, dtype=torch.int64)


def _verify_native_rows(binding, view, expert_ids):
    for name, prepared in binding.host_store.prepared.items():
        storage = getattr(view, name).untyped_storage()
        data = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(), ), (1, ))
        for row, expert_id in enumerate(expert_ids):
            actual = data.narrow(0, row * prepared.expert_bytes, prepared.expert_bytes)
            expected = binding.source_provider.source(expert_id, name).byte_view
            torch.testing.assert_close(actual, expected)


def _run_rounds(binding, layer, manager, runtime, control, rank, size, use_dp):
    canonical = torch.tensor([
        sum(
            binding.source_provider.source(eid, name).byte_view.to(torch.float64).sum().item()
            for name in binding.adapter.output_names) for eid in range(binding.num_experts)
    ], dtype=torch.float64)
    expected_step = 0
    first_residency = None
    for step, (counts, family, prefill_ranks, owner_mode) in enumerate(_rounds(size, use_dp)):
        ids = _route_ids(counts, family, rank, size, use_dp)
        weights = torch.tensor([[0.6, 0.4]] * len(ids), dtype=torch.float64)
        local_tokens = counts[rank] if use_dp else sum(counts)
        manager.prepare_eager_batch(
            num_tokens=local_tokens,
            has_prefill=bool(prefill_ranks) if not use_dp else rank in prefill_ranks,
            is_dummy=local_tokens == 0,
        )
        view, physical, actual_weights, _ = binding.prepare(layer, ids, weights)
        count = binding.num_owned_experts if owner_mode else binding.num_slots
        assert view.local_num_experts == count
        assert view.global_num_experts == size * count
        if owner_mode:
            torch.testing.assert_close(physical, ids)
        assert torch.all((physical >= 0) & (physical < size * count))
        assert torch.all(actual_weights[counts[rank]:] == 0)
        x = torch.arange(len(ids) * 4, dtype=torch.float64).reshape(-1, 4) / 10 + rank
        result = _alltoall_reference(x, physical, actual_weights, _physical_signatures(binding, view, count))
        expected_weights = weights.clone()
        expected_weights[counts[rank]:] = 0
        expected = x * (canonical[ids] * expected_weights).sum(dim=1, keepdim=True)
        torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-8)
        if not prefill_ranks and family != "profile":
            expected_step += sum(counts)
        assert binding.lrc.layer_step(0) == expected_step
        states = control.gather(("test-state", step), runtime.previous[binding.layer_name])
        assert all(state == states[0] for state in states)
        if step == 0:
            first_residency = states[0]
        if step == 1:
            assert states[0] == first_residency
        expert_ids = binding.owner_layout.expert_ids if owner_mode else binding.slot_to_expert
        _verify_native_rows(binding, view, expert_ids)
        if not owner_mode:
            torch.testing.assert_close(_physical_signatures(binding, view, count),
                                       canonical[list(binding.slot_to_expert)])


def _verify_tp_graph_rounds(binding, layer, manager, runtime, rank, size):
    # Native runtime double executes the stream callback synchronously.
    # One fixed descriptor, changing real row counts and invalid padded IDs.
    before = binding.lrc.layer_step(0)
    observed = 0
    for real in (0, 1, size, 1):
        manager.prepare_cache_observation(real, has_prefill=False)
        manager.prepare_eager_batch(num_tokens=999, has_prefill=True, is_dummy=False)
        logical = torch.tensor([[rank * 6 + 4, rank * 6 + 5] if rank < real else [-999, 999]])
        weights = torch.tensor([[0.6, 0.4]])
        view, ids, scores, _ = binding.prepare_tp_graph(layer, logical, weights)
        observed += real
        assert binding.lrc.layer_step(0) == before + observed
        assert view.ascend_mc2_mask.tolist() == [rank < real]
        assert view.ascend_expert_map.numel() == size * binding.num_slots
        assert view.global_redundant_expert_num == 0
        assert view.ascend_expert_map[rank * 2 : rank * 2 + 2].tolist() == [0, 1]
        if rank < real:
            mapping = runtime.previous[binding.layer_name].log2phy
            assert ids.tolist() == [[mapping[e] for e in logical[0].tolist()]]
            torch.testing.assert_close(scores, weights)
        else:
            assert ids.tolist() == [[0, 0]]
            assert scores.tolist() == [[0.0, 0.0]]
        _verify_native_rows(binding, view, binding.slot_to_expert)


def _verify_tp2_staging(expert_factory, kind, rank):
    layer, _ = expert_factory(kind, experts=12, ep_size=2, ep_rank=rank, experts_per_bank=1)
    binding = layer._expert_offload_binding
    binding.initialize_storage(layer)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    expert_bytes = sum(item.expert_bytes for item in binding.host_store.prepared.values())
    binding.device = SimpleNamespace(type="npu")
    module = "vllm_ascend.distributed.expert_transfer.staged_transfer"
    with patch(f"{module}.NativeBatchCopy") as native, patch.object(torch.npu, "Event", create=True):
        runtime = EagerExpertCoordinator.bootstrap([binding], ExpertOffloadControl(dist.group.WORLD))
        try:
            transfer = runtime.batch_transfer
            assert transfer.capacity == (expert_bytes + 63) // 64 * 64
            assert transfer.staging.numel() == 2 * transfer.capacity
            # Two remote experts must use both banks even at the minimum capacity.
            start = (1 - rank) * binding.num_owned_experts
            binding.materialize_resident((start, start + 1), ((start, 0), (start + 1, 1)))
            base = transfer.staging.data_ptr()
            addresses = [call.args[0] for call in native.return_value.fill.call_args_list]
            assert addresses == [base, base + transfer.capacity]
            assert native.return_value.submit.call_count == 2
        finally:
            runtime.close()


def _verify_tp2_dspark(expert_factory, manager_factory, kind, rank, *, log_wait):
    # K=5 plus the anchor. One request can replay the two-request graph,
    # leaving rank 1 entirely padded while both ranks still load experts.
    layer, _ = expert_factory(
        kind, experts=96, top_k=6, slots=42, ep_size=2, ep_rank=rank, balance_transfers=True, log_transfer_wait=log_wait
    )
    manager = manager_factory(layer)
    manager.tp_verify_width = 6
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    control = ExpertOffloadControl(dist.group.WORLD)
    runtime = EagerExpertCoordinator.bootstrap([binding], control)
    manager.eager_coordinator = runtime
    observed = 0
    try:
        for step, (real, padded, graph) in enumerate(((6, 6, False), (6, 12, True), (12, 12, True), (6, 6, False))):
            rows = padded // 2
            active = (rank * rows + torch.arange(rows)) < real
            logical = (torch.arange(rows * 6).view(rows, 6) + rank * rows * 6 + step * 19) % 96
            logical[~active] = -999
            weights = torch.full((rows, 6), 1 / 6)
            manager.prepare_cache_observation(real, has_prefill=False)
            manager.prepare_eager_batch(num_tokens=real, has_prefill=False, is_dummy=False)
            if graph:
                view, ids, scores, _ = binding.prepare_tp_graph(layer, logical, weights)
            else:
                view, ids, scores, _ = binding.prepare(layer, logical, weights, use_mc2=True)
            observed += real
            assert binding.lrc.layer_step(0) == observed
            if log_wait and rank == 0:
                assert runtime.wait_stats.rounds == step + 1
                if step == 1:
                    assert runtime.wait_stats.loads == [3, 3]
            else:
                assert runtime.wait_stats is None
            assert torch.equal(view.ascend_mc2_mask, active)
            mapping = torch.tensor(runtime.previous[binding.layer_name].log2phy)
            assert torch.equal(ids[active], mapping[logical[active]])
            assert torch.all(ids[~active] == 0)
            assert torch.all(scores[~active] == 0)
            torch.testing.assert_close(scores[active], weights[active])
            _verify_native_rows(binding, view, binding.slot_to_expert)
    finally:
        manager.shutdown()


def _verify_failed_round(binding, layer, manager, runtime, rank, size, use_dp):
    old_rounds = runtime.wait_stats.rounds if rank == 0 else None
    old_slots = binding.slot_to_expert
    old_global = runtime.previous[binding.layer_name]
    resident_ids = {eid for row in old_global.per_rank_experts for eid in row}
    missing = [eid for eid in range(binding.num_experts) if eid not in resident_ids]
    real_load = binding.materialize_resident

    def fail_after_write(*args):
        assert args[1], "the failing worker must actually overwrite resident weights"
        real_load(*args)
        raise RuntimeError("injected materialization failure after write")

    if rank == size - 1:
        binding.materialize_resident = fail_after_write
    ids = torch.tensor([missing[2 * rank:2 * rank + 2]])
    weights = torch.tensor([[0.6, 0.4]])
    manager.prepare_eager_batch(num_tokens=1 if use_dp else size, has_prefill=False, is_dummy=False)
    with pytest.raises(RuntimeError, match="injected materialization failure"):
        binding.prepare(layer, ids, weights)
    if rank == 0:
        assert runtime.wait_stats.rounds == old_rounds
    assert binding.slot_to_expert == old_slots
    assert runtime.previous[binding.layer_name] == old_global
    with pytest.raises(RuntimeError, match="partially overwritten"):
        binding.prepare(layer, ids, weights)


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8", "w4a8", "w8a8"])
@pytest.mark.parametrize("size", [2, 3, 4, 8], ids=lambda size: f"EP{size}")
@pytest.mark.parametrize("use_dp", [False, True], ids=["TP-only", "DP-only"])
def test_eager_ep_real_processes(expert_factory, manager_factory, native_runtime, tmp_path, kind, size, use_dp):
    # Fork only CPU doubles. Each child owns its Gloo group and memfd mappings.
    context = mp.get_context("fork")
    queue = context.Queue()
    rendezvous = str(tmp_path / "gloo")

    def worker(rank):
        manager = None
        try:
            torch.set_num_threads(1)
            dist.init_process_group(
                "gloo",
                init_method="file://" + rendezvous,
                rank=rank,
                world_size=size,
                timeout=timedelta(seconds=45),
            )
            layer, _ = expert_factory(
                kind, experts=6 * size, ep_size=size, ep_rank=rank, use_dp=use_dp, log_transfer_wait=True
            )
            manager = manager_factory(layer)
            binding = layer._expert_offload_binding
            binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
            control = ExpertOffloadControl(dist.group.WORLD)
            runtime = EagerExpertCoordinator.bootstrap([binding], control)
            manager.eager_coordinator = runtime
            _run_rounds(binding, layer, manager, runtime, control, rank, size, use_dp)
            if not use_dp:
                _verify_tp_graph_rounds(binding, layer, manager, runtime, rank, size)
            _verify_failed_round(binding, layer, manager, runtime, rank, size, use_dp)
            shards = list(runtime.shards)
            manager.shutdown()
            manager = None
            assert all(shard.fd is None and shard.region is None for shard in shards)
            if size == 2 and not use_dp:
                _verify_tp2_staging(expert_factory, kind, rank)
                _verify_tp2_dspark(expert_factory, manager_factory, kind, rank, log_wait=True)
                module = "vllm_ascend.distributed.expert_transfer.eager_coordinator"
                with patch(f"{module}.monotonic_ns") as clock, patch(f"{module}.logger.info") as log:
                    _verify_tp2_dspark(expert_factory, manager_factory, kind, rank, log_wait=False)
                    clock.assert_not_called()
                    log.assert_not_called()
            queue.put((rank, None))
        except BaseException:
            queue.put((rank, traceback.format_exc()))
        finally:
            if manager is not None:
                manager.shutdown()
            if dist.is_initialized():
                dist.destroy_process_group()

    children = [context.Process(target=worker, args=(rank, )) for rank in range(size)]
    for child in children:
        child.start()
    try:
        results = [queue.get(timeout=120) for _ in children]
        assert all(error is None for _, error in results), "\n".join(str(item) for item in results)
        for child in children:
            child.join(timeout=5)
            assert child.exitcode == 0
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join(timeout=5)
        queue.close()


@pytest.mark.parametrize("tp_size,num_tokens",
                         [(size, tokens) for size in (1, 2, 3, 4, 8)
                          for tokens in sorted({0, 1, size - 1, size, size + 1, 2 * size, 2 * size + 1})])
def test_alltoall_tp_padding_round_trip(monkeypatch, tp_size, num_tokens):
    from vllm_ascend.ops.fused_moe import prepare_finalize as module

    hidden = torch.arange(num_tokens * 4).reshape(num_tokens, 4).float()
    logits = torch.ones(num_tokens, 8)
    ids = torch.arange(num_tokens)
    instances, outputs, split_ids = [], [], []
    for rank in range(tp_size):
        instance = module.PrepareAndFinalizeWithAll2All.__new__(module.PrepareAndFinalizeWithAll2All)
        instance.tp_size, instance.tp_rank = tp_size, rank
        instance.lora_context = None
        instance.moe_config = SimpleNamespace(tp_group=SimpleNamespace(device_group=object()))
        output = instance.prepare(hidden, logits)
        instances.append(instance)
        outputs.append(output)
        split_ids.append(instance.pad_and_split_input_ids(ids))
        assert split_ids[-1].shape[0] == output.hidden_states.shape[0]
    assert all(output.hidden_states.shape == outputs[0].hidden_states.shape for output in outputs)
    torch.testing.assert_close(torch.cat(split_ids)[:num_tokens], ids)

    def gather(pieces, value, group):
        for piece, output in zip(pieces, outputs):
            piece.copy_(output.hidden_states)

    monkeypatch.setattr(module.dist, "all_gather", gather)
    for instance, output in zip(instances, outputs):
        actual = instance.finalize(output.hidden_states, False, output.padded_hidden_states_shape)
        torch.testing.assert_close(actual, hidden)


def test_only_global_offload_requires_dp_coordination():
    assert not requires_dp_sync(SimpleNamespace())
    assert not requires_dp_sync(SimpleNamespace(expert_offload_config=ExpertOffloadConfig()))
    assert requires_dp_sync(
        SimpleNamespace(expert_offload_config=ExpertOffloadConfig(enabled=True, num_device_experts=2,
                                                                  host_storage={"mode": "global_sharded"})))


def test_global_offload_without_active_batch_uses_alltoall(monkeypatch):
    from vllm_ascend import ascend_forward_context as afc

    monkeypatch.setattr(afc, "is_moe_model", lambda _: True)
    monkeypatch.setattr(
        afc, "get_ascend_config", lambda: SimpleNamespace(expert_offload_config=ExpertOffloadConfig(
            enabled=True, num_device_experts=2, host_storage={"mode": "global_sharded"})))
    assert afc.select_moe_comm_method(1, SimpleNamespace()) == afc.MoECommType.ALLTOALL


@pytest.mark.parametrize("difference", ["tokens", "prompt", "nonfinite", "missing", "logprob"])
def test_accuracy_driver_rejects_output_differences(difference):
    import copy
    import runpy
    from pathlib import Path

    namespace = runpy.run_path(
        str(Path(__file__).resolve().parents[4] / "examples/offline_inference/expert_offload_eager_accuracy.py"))
    compare = namespace["compare_results"]
    expected = [{"index": 0, "prompt_token_ids": [1], "token_ids": [2], "selected_logprobs": [-0.1]}]
    actual = copy.deepcopy(expected)
    assert compare(expected, actual, atol=0, rtol=0)["token_ids_equal"]
    if difference == "tokens":
        actual[0]["token_ids"] = [3]
    elif difference == "prompt":
        actual[0]["prompt_token_ids"] = [3]
    elif difference == "nonfinite":
        actual[0]["selected_logprobs"] = [float("nan")]
    elif difference == "missing":
        actual[0]["selected_logprobs"] = []
    else:
        actual[0]["selected_logprobs"] = [-1.0]
    with pytest.raises(AssertionError):
        compare(expected, actual, atol=0.01, rtol=0.01)


@pytest.mark.parametrize("tp,dp", [(2, 1), (3, 1), (4, 1), (8, 1), (1, 2), (1, 3), (1, 4), (1, 8)])
def test_accuracy_driver_accepts_n_rank_topologies(tp, dp):
    import runpy
    from pathlib import Path

    namespace = runpy.run_path(
        str(Path(__file__).resolve().parents[4] / "examples/offline_inference/expert_offload_eager_accuracy.py"))
    namespace["validate_topology"](tp, dp, ",".join(str(rank) for rank in range(tp * dp)))


@pytest.mark.parametrize("tp,dp,devices", [
    (1, 1, "0"),
    (2, 2, "0,1,2,3"),
    (4, 1, "0,1"),
    (1, 4, "0,1,2,2"),
    (1, 4, "0,1,2,"),
    (1, 4, ""),
    (True, 1, "0"),
    (1, 0, ""),
])
def test_accuracy_driver_rejects_invalid_topology_or_devices(tp, dp, devices):
    import runpy
    from pathlib import Path

    namespace = runpy.run_path(
        str(Path(__file__).resolve().parents[4] / "examples/offline_inference/expert_offload_eager_accuracy.py"))
    with pytest.raises(ValueError):
        namespace["validate_topology"](tp, dp, devices)


@pytest.mark.parametrize("tp,dp", [(2, 1), (3, 1), (4, 1), (8, 1), (1, 2), (1, 3), (1, 4), (1, 8)])
def test_runtime_control_preserves_actual_ep_rank_order(monkeypatch, tp, dp):
    from unittest.mock import Mock

    import vllm.distributed as parallel

    size = tp * dp
    ranks = [2 + 3 * index for index in range(size)]
    ep = SimpleNamespace(world_size=size, rank_in_group=size - 1, ranks=ranks)
    monkeypatch.setattr(parallel, "get_ep_group", lambda: ep)
    monkeypatch.setattr("vllm_ascend.distributed.parallel_state.get_mc2_group", lambda: ep)
    monkeypatch.setattr(parallel, "get_tp_group", lambda: SimpleNamespace(ranks=ranks if tp > 1 else [ranks[-1]]))
    group = object()
    create = Mock(return_value=group)
    destroy = Mock()
    monkeypatch.setattr(dist, "new_group", create)
    monkeypatch.setattr(dist, "get_rank", lambda actual: size - 1 if actual is group else -1)
    monkeypatch.setattr(dist, "get_world_size", lambda actual: size if actual is group else -1)
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    binding = SimpleNamespace(
        owner_layout=SimpleNamespace(ep_size=size, ep_rank=size - 1),
        topology=SimpleNamespace(tensor_parallel_size=tp),
    )
    control = ExpertOffloadControl.from_runtime([binding])
    assert control.size == size and control.rank == size - 1
    assert create.call_args.kwargs["ranks"] == ranks
    assert create.call_args.kwargs["backend"] == "gloo"
    assert create.call_args.kwargs["use_local_synchronization"]
    control.close()
    destroy.assert_called_once_with(group)


@pytest.mark.parametrize("mismatch", ["owner_size", "owner_rank", "tp_order", "mc2_order"])
def test_runtime_control_rejects_native_ownership_or_tp_order_mismatch(monkeypatch, mismatch):
    from unittest.mock import Mock

    import vllm.distributed as parallel

    ranks = [0, 1, 2, 3]
    monkeypatch.setattr(parallel, "get_ep_group", lambda: SimpleNamespace(
        world_size=4,
        rank_in_group=3,
        ranks=ranks,
    ))
    monkeypatch.setattr(parallel, "get_tp_group",
                        lambda: SimpleNamespace(ranks=list(reversed(ranks)) if mismatch == "tp_order" else ranks, ))
    monkeypatch.setattr(
        "vllm_ascend.distributed.parallel_state.get_mc2_group",
        lambda: SimpleNamespace(ranks=ranks[::-1] if mismatch == "mc2_order" else ranks),
    )
    create = Mock()
    monkeypatch.setattr(dist, "new_group", create)
    binding = SimpleNamespace(
        owner_layout=SimpleNamespace(
            ep_size=8 if mismatch == "owner_size" else 4,
            ep_rank=0 if mismatch == "owner_rank" else 3,
        ),
        topology=SimpleNamespace(tensor_parallel_size=4),
    )
    with pytest.raises(ValueError):
        ExpertOffloadControl.from_runtime([binding])
    create.assert_not_called()
