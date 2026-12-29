# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections import defaultdict, deque
from threading import Event as HostEvent
from threading import Thread
from types import SimpleNamespace

import pytest
import torch
from vllm.config import SpeculativeConfig, VllmConfig
from vllm.sequence import IntermediateTensors
from vllm.v1.layered_pp.config import SawtoothConfig, StagePlan
from vllm.v1.layered_pp.protocol import SawtoothExecution
from vllm.v1.outputs import AsyncModelRunnerOutput

from vllm_ascend.worker.v2 import sawtooth_transport
from vllm_ascend.worker.v2.sawtooth_transport import RoundLedger, SawtoothTransport


def command(plan, batch, round_id, sequence, generation=0, slots=2):
    return SawtoothExecution(
        batch_id=batch,
        round_id=round_id,
        num_rounds=plan.virtual_size,
        command_seq=sequence,
        slot_id=batch % slots,
        slot_generation=generation,
        plan_id=plan.plan_id,
    )


def test_round_ledger_rejects_replay_and_live_slot_reuse():
    plan = StagePlan.build(SawtoothConfig(True, 3), 12, 2)
    ledger = RoundLedger(plan.plan_id, 3, 2)
    ledger.accept(command(plan, 0, 0, 0))
    ledger.accept(command(plan, 1, 0, 1))
    with pytest.raises(ValueError, match="Duplicate"):
        ledger.accept(command(plan, 0, 0, 0))
    with pytest.raises(ValueError, match="live"):
        ledger.accept(command(plan, 2, 0, 2, generation=1))
    with pytest.raises(ValueError, match="predecessor"):
        ledger.accept(command(plan, 0, 2, 2))
    ledger.accept(command(plan, 0, 1, 2))
    ledger.accept(command(plan, 0, 2, 3))
    ledger.accept(command(plan, 2, 0, 4, generation=1))
    assert len(ledger.slots) == 2


@pytest.mark.parametrize(
    "preferred,legacy,valid",
    [
        (None, None, True),
        (None, "0", True),
        ("0", "1", True),
        ("1", "0", False),
        (None, "1", False),
        ("yes", None, False),
    ],
)
def test_hccl_wait_guard_respects_torch_npu_environment_precedence(monkeypatch, preferred, legacy, valid):
    monkeypatch.setattr(
        sawtooth_transport,
        "envs",
        SimpleNamespace(TORCH_HCCL_BLOCKING_WAIT=preferred, HCCL_BLOCKING_WAIT=legacy),
    )
    if valid:
        sawtooth_transport._validate_nonblocking_hccl()
    else:
        with pytest.raises(ValueError, match="nonblocking"):
            sawtooth_transport._validate_nonblocking_hccl()


class Event:
    def record(self, stream):
        pass


class Stream:
    def wait_event(self, event):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class Work:
    def __init__(self):
        self.done = False

    def is_completed(self):
        return self.done

    def block_current_stream(self):
        raise RuntimeError("Failed to create StreamBlock")

    def wait(self):
        assert self.done, "Mock attempted to consume an unmatched receive"


class Fabric:
    """FIFO peers without message tags; intentionally catches V>2 misordering."""

    def __init__(self):
        self.rank = 0
        self.send_queues = defaultdict(deque)
        self.recv_queues = defaultdict(deque)
        self.posts = []

    def match(self, key):
        while self.send_queues[key] and self.recv_queues[key]:
            source, send_work = self.send_queues[key].popleft()
            target, recv_work = self.recv_queues[key].popleft()
            target.copy_(source)
            send_work.done = recv_work.done = True

    def isend(self, tensor, dst, group):
        work = Work()
        key = group, self.rank, dst
        self.send_queues[key].append((tensor, work))
        self.posts.append(("send", key))
        self.match(key)
        return work

    def irecv(self, tensor, src, group):
        work = Work()
        key = group, src, self.rank
        self.recv_queues[key].append((tensor, work))
        self.posts.append(("recv", key))
        self.match(key)
        return work


@pytest.fixture
def npu_stream(monkeypatch):
    stream = Stream()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(Event=Event, stream=lambda value: value, current_stream=lambda device: stream),
        raising=False,
    )


@pytest.fixture
def fabric(monkeypatch, npu_stream):
    fabric = Fabric()
    monkeypatch.setattr(torch.distributed, "isend", fabric.isend)
    monkeypatch.setattr(torch.distributed, "irecv", fabric.irecv)
    return fabric


def make_transport(plan, rank, slots=2):
    transport = SawtoothTransport.__new__(SawtoothTransport)
    transport.device = torch.device("cpu")
    transport.config = VllmConfig()
    transport.pp = SimpleNamespace(ranks=list(range(plan.pipeline_size)))
    transport.tp = None
    transport.rank = rank
    transport.size = plan.pipeline_size
    transport.plan = plan
    transport.enable_round_slot_scheduling = False
    transport.capacity = slots
    transport.max_tokens = 7
    transport.ledger = RoundLedger(plan.plan_id, plan.virtual_size, slots)
    transport.groups = {"ordinary": "ordinary", "wrap": "wrap"}
    transport.send_streams = {name: Stream() for name in transport.groups}
    transport.recv_streams = {name: Stream() for name in transport.groups}
    transport.buffers = {}
    transport.recv_wire_buffers = {}
    transport.transfers = {}
    transport.channel_sequences = {}
    model = SimpleNamespace(get_sawtooth_carry_schema=lambda group_id, count: {"hidden": ((count, 1), torch.float32)})
    transport.initialize_buffers(model)
    return transport


@pytest.mark.parametrize("round_id", [0, 1])
def test_round_slots_return_deferred_device_completion_for_every_round(npu_stream, round_id):
    """Neither a submitted first round nor final None can release execution capacity."""
    plan = StagePlan.build(SawtoothConfig(True, 2), 4, 2)
    transport = make_transport(plan, 1)
    transport.enable_round_slot_scheduling = True
    transport.completion_stream = Stream()
    if round_id:
        transport.ledger.accept(command(plan, 0, 0, 0))
    cmd = command(plan, 0, round_id, round_id)
    scheduled = SimpleNamespace(sawtooth_execution=cmd, total_num_scheduled_tokens=0)
    result = transport.execute_round(scheduled, SimpleNamespace(execute_sawtooth_round=lambda *_: None))
    assert isinstance(result, AsyncModelRunnerOutput)


def test_round_completion_waits_for_compute_and_send_without_fencing_compute_stream(monkeypatch):
    """Dropping the send dependency would release a round while its carry is live."""
    compute_done, send_done, waiter_started, returned = (HostEvent() for _ in range(4))
    current = []

    class DependencyStream:
        def __init__(self, gates=()):
            self.gates = list(gates)

        def wait_event(self, event):
            self.gates.extend(event.gates)

        def __enter__(self):
            current.append(self)
            return self

        def __exit__(self, *_):
            current.pop()

    class DeviceEvent:
        def record(self, stream):
            self.gates = list(stream.gates)

        def synchronize(self):
            waiter_started.set()
            for gate in self.gates:
                assert gate.wait(3), "Timed out waiting for simulated device work"

    compute = DependencyStream([compute_done])
    completion = DependencyStream()
    current.append(compute)

    class SendWork:
        def wait(self):
            assert current[-1] is completion, "Round completion fenced the compute stream"
            current[-1].gates.append(send_done)

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(Event=DeviceEvent, stream=lambda value: value, current_stream=lambda device: current[-1]),
        raising=False,
    )
    plan = StagePlan.build(SawtoothConfig(True, 2), 4, 2)
    transport = make_transport(plan, 1)
    transport.enable_round_slot_scheduling = True
    transport.completion_stream = completion
    cmd = command(plan, 0, 0, 0)
    tensor = torch.zeros(3, 1)
    incoming = sawtooth_transport._Transfer(cmd, {"hidden": tensor}, {}, [])
    monkeypatch.setattr(transport, "_post_receive", lambda *_, **kwargs: incoming)

    def send(*_, **kwargs):
        transport.transfers[0, 0, "send"] = sawtooth_transport._Transfer(cmd, {"hidden": tensor}, {}, [SendWork()])

    monkeypatch.setattr(transport, "_send", send)
    result = transport.execute_round(
        SimpleNamespace(sawtooth_execution=cmd, total_num_scheduled_tokens=3),
        SimpleNamespace(execute_sawtooth_round=lambda *_: IntermediateTensors({"hidden": tensor})),
    )
    assert isinstance(result, AsyncModelRunnerOutput)
    outputs = []

    def materialize():
        outputs.append(result.get_output())
        returned.set()

    thread = Thread(target=materialize)
    thread.start()
    try:
        assert waiter_started.wait(1)
        assert not returned.is_set()
        compute_done.set()
        assert not returned.wait(0.05), "Compute completion incorrectly retired an unfinished send"
        send_done.set()
        assert returned.wait(1)
        assert type(outputs[0]).__name__ == "SawtoothRoundCompleted"
        assert outputs[0].execution == cmd
        assert compute.gates == [compute_done]
    finally:
        compute_done.set()
        send_done.set()
        thread.join(3)


def test_close_releases_full_and_wire_receive_pools(monkeypatch):
    events = []
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda device: SimpleNamespace(synchronize=lambda: events.append("sync"))),
        raising=False,
    )
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda group: events.append(group))
    plan = StagePlan.build(SawtoothConfig(True, 2), 4, 2)
    transport = make_transport(plan, 1)
    transport.tp = SimpleNamespace(world_size=4, rank_in_group=0)
    transport.initialize_buffers(
        SimpleNamespace(get_sawtooth_carry_schema=lambda group_id, count: {"hidden": ((count, 4), torch.float32)})
    )
    assert transport.recv_wire_buffers and transport.reserved_bytes > 0
    transport.close()
    assert events == ["sync", "ordinary", "wrap"]
    assert not transport.groups and not transport.transfers
    assert not transport.buffers and not transport.recv_wire_buffers
    assert transport.reserved_bytes == 0


@pytest.mark.parametrize("pipeline_size", [2, 3, 4])
@pytest.mark.parametrize("virtual_size", [2, 3, 4])
@pytest.mark.parametrize("slots", [2, 3])
def test_interleaved_wraps_match_fifo_and_preserve_batch_buffers(fabric, pipeline_size, virtual_size, slots):
    """A.r0/B.r0/A.r1 must progress, including arbitrary further wraps."""
    plan = StagePlan.build(SawtoothConfig(True, virtual_size), pipeline_size * virtual_size, pipeline_size)
    transports = [make_transport(plan, rank, slots) for rank in range(pipeline_size)]
    capacities = [item.reserved_bytes for item in transports]
    results = {}
    sequence = 0
    for generation in range(3):
        for round_id in range(virtual_size):
            for slot in range(slots):
                batch = generation * slots + slot
                cmd = command(plan, batch, round_id, sequence, generation, slots)
                sequence += 1
                count = 7 if slot == 0 else 3
                scheduler_output = SimpleNamespace(sawtooth_execution=cmd, total_num_scheduled_tokens=count)
                for rank, transport in enumerate(transports):
                    fabric.rank = rank

                    def execute(output, incoming, rank=rank, cmd=cmd, count=count, batch=batch):
                        group_id = cmd.round_id * pipeline_size + rank
                        if incoming is None:
                            carry = torch.full((count, 1), batch * 100, dtype=torch.float32)
                        else:
                            carry = incoming.tensors["hidden"]
                            assert torch.all(carry == batch * 100 + group_id)
                        carry = carry + 1
                        if cmd.is_last_round and rank == pipeline_size - 1:
                            results[batch] = carry.clone()
                            return None
                        return IntermediateTensors({"hidden": carry})

                    transport.execute_round(scheduler_output, SimpleNamespace(execute_sawtooth_round=execute))
                if round_id == 0:
                    # One wrap recv per executed command, never V-1 per batch.
                    posts = [p for p in fabric.posts if p[0] == "recv" and p[1][0] == "wrap"]
                    assert len(posts) == generation * slots * (virtual_size - 1) + slot + 1
    assert all(not values for values in fabric.send_queues.values())
    assert all(not values for values in fabric.recv_queues.values())
    assert [item.reserved_bytes for item in transports] == capacities
    for batch, result in results.items():
        assert torch.all(result == batch * 100 + pipeline_size * virtual_size)
    for transport in transports:
        assert len(transport.transfers) <= slots * (2 * virtual_size)


def test_sharding_uses_numel_divisibility_and_preserves_unsharded_tensor():
    transport = SawtoothTransport.__new__(SawtoothTransport)
    transport.tp = SimpleNamespace(world_size=4, rank_in_group=2)
    replicated = torch.arange(24).reshape(3, 8)
    assert torch.equal(transport._wire_tensor(replicated), torch.arange(12, 18))
    not_divisible = torch.arange(7)
    assert transport._wire_tensor(not_divisible) is not_divisible
    transport.tp = SimpleNamespace(world_size=1, rank_in_group=0)
    assert transport._wire_tensor(replicated) is replicated


@pytest.mark.parametrize("count, exceptional", [(1, False), (4, False), (7, False), (7, True), (8, True)])
def test_receive_gather_storage_and_fences(monkeypatch, count, exceptional):
    stream = Stream()
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(stream=lambda value: value, current_stream=lambda device: stream), raising=False
    )
    plan = StagePlan.build(SawtoothConfig(True, 2), 4, 2)
    transport = make_transport(plan, 1)
    transport.tp = SimpleNamespace(world_size=4, rank_in_group=2, device_group="tp")
    model = SimpleNamespace(
        get_sawtooth_carry_schema=lambda edge, tokens: {
            "hidden": ((tokens, 8), torch.float32),
            "input_ids": ((tokens,), torch.int32),
        }
    )
    if exceptional:
        transport.max_tokens = 16
        transport.config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=1), speculative_config=None)
        transport.initialize_buffers(model, SimpleNamespace(pcp_world_size=8, dcp_world_size=1))
    else:
        transport.initialize_buffers(model)
    reserved = transport.reserved_bytes
    targets = {
        torch.float32: torch.arange(count * 8, dtype=torch.float32).reshape(count, 8),
        torch.int32: torch.arange(count, dtype=torch.int32),
    }
    gathered = []
    gathers = []

    def receive(tensor, src, group):
        expected = targets[tensor.dtype]
        value = expected.reshape(4, -1)[2] if expected.numel() % 4 == 0 else expected
        tensor.copy_(value)
        work = Work()
        work.done = True
        return work

    def gather(output, input_, group, async_op):
        assert group == "tp" and async_op
        assert output.untyped_storage().data_ptr() != input_.untyped_storage().data_ptr()
        expected = targets[output.dtype]
        assert torch.equal(input_, expected.reshape(4, -1)[2])
        output.copy_(expected.reshape(-1))
        work = SimpleNamespace(done=False, wait=lambda: gathered.append(True), is_completed=lambda: work.done)
        gathers.append(work)
        return work

    monkeypatch.setattr(torch.distributed, "irecv", receive)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: pytest.fail("Hot receive/gather allocated a tensor"))
    if not exceptional:
        monkeypatch.setattr(torch.Tensor, "new_empty", lambda *a, **kw: pytest.fail("Unexpected overflow allocation"))
    cmd = command(plan, 0, 0, 0)
    transfer = transport._post_receive(cmd, 0, count, "ordinary")
    incoming = transport._consume(transfer)
    assert torch.equal(incoming["hidden"], targets[torch.float32])
    assert torch.equal(incoming["input_ids"], targets[torch.int32])
    assert len(gathered) == (2 if count % 4 == 0 else 1)
    assert not transfer.communication_done(), "Gather input remains leased through asynchronous completion"
    with pytest.raises(RuntimeError, match="terminal communication fence"):
        transport._buffer(command(plan, 2, 0, 1, generation=1), 0, "recv", count)
    for work in gathers:
        work.done = True
    assert transfer.communication_done()
    transport._buffer(command(plan, 2, 0, 1, generation=1), 0, "recv", count)
    assert transport.reserved_bytes == reserved


@pytest.mark.parametrize("virtual_size", [2, 3, 4])
def test_future_wrap_is_posted_after_forward_and_ordinary_send(fabric, virtual_size):
    """A forward/device sync must never depend on its own unsent output."""
    plan = StagePlan.build(SawtoothConfig(True, virtual_size), 2 * virtual_size, 2)
    transports = [make_transport(plan, rank) for rank in range(2)]
    for round_id in range(virtual_size):
        cmd = command(plan, 0, round_id, round_id)
        output = SimpleNamespace(sawtooth_execution=cmd, total_num_scheduled_tokens=3)
        for rank, transport in enumerate(transports):
            fabric.rank = rank
            start = len(fabric.posts)

            def execute(scheduled, incoming, rank=rank, start=start, cmd=cmd):
                # Models/allocators can synchronize the entire device. No
                # receive relying on this forward's future send may exist.
                assert not fabric.posts[start:]
                if cmd.is_last_round and rank == 1:
                    return None
                return IntermediateTensors({"hidden": torch.zeros(3, 1)})

            # Rank1 must enqueue its current incoming receive before compute;
            # only rank0 can own an outgoing future wrap.
            if rank == 0:
                runner = SimpleNamespace(execute_sawtooth_round=execute)
            else:
                runner = SimpleNamespace(
                    execute_sawtooth_round=lambda *_args, cmd=cmd: (
                        None if cmd.is_last_round else IntermediateTensors({"hidden": torch.zeros(3, 1)})
                    )
                )
            transport.execute_round(output, runner)
            if rank == 0:
                actions = [(kind, key[0]) for kind, key in fabric.posts[start:]]
                expected = [("send", "ordinary")]
                if not cmd.is_last_round:
                    expected.append(("recv", "wrap"))
                assert actions == expected


@pytest.mark.parametrize("pipeline_size", [2, 3, 4])
def test_startup_visits_matching_p2p_edges_before_early_receives(monkeypatch, pipeline_size):
    """A collective-only warmup does not create HCCL's per-peer communicator."""
    events = []
    rank = 0

    def post(kind, peer, group):
        events.append((rank, kind, peer, group))
        return SimpleNamespace(wait=lambda: events.append((rank, "dependency")))

    monkeypatch.setattr(torch.distributed, "isend", lambda tensor, dst, group: post("send", dst, group))
    monkeypatch.setattr(torch.distributed, "irecv", lambda tensor, src, group: post("recv", src, group))
    monkeypatch.setattr(torch.distributed, "barrier", lambda group: events.append((rank, "barrier", group)))
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            current_stream=lambda device: SimpleNamespace(synchronize=lambda: events.append((rank, "synchronize")))
        ),
        raising=False,
    )
    for rank in range(pipeline_size):
        transport = SawtoothTransport.__new__(SawtoothTransport)
        transport.device = torch.device("cpu")
        transport.rank = rank
        transport.size = pipeline_size
        transport.pp = SimpleNamespace(ranks=list(range(pipeline_size)), cpu_group="control")
        transport.groups = {"ordinary": "ordinary", "wrap": "wrap"}
        transport._initialize_p2p_channels()
        local = [event for event in events if event[0] == rank]
        assert sum(event[1] == "barrier" for event in local) == pipeline_size
        assert local[-1] == (rank, "synchronize")
        for index, event in enumerate(local):
            if event[1] in ("send", "recv"):
                assert local[index + 1] == (rank, "dependency")
                assert local[index + 2] == (rank, "barrier", "control")
    sends = {(event[0], event[2], event[3]) for event in events if event[1] == "send"}
    receives = {(event[2], event[0], event[3]) for event in events if event[1] == "recv"}
    assert (
        sends
        == receives
        == {
            *((rank, rank + 1, "ordinary") for rank in range(pipeline_size - 1)),
            (pipeline_size - 1, 0, "wrap"),
        }
    )


@pytest.mark.parametrize(
    "pcp,query,expected",
    [
        (4, 10240, 2560),
        (4, 5120, 1280),
        (4, 4179, 1046),
        (4, 1, 1),
        (4, 7, 2),
        (8, 10240, 1280),
        (8, 5120, 640),
        (8, 4179, 524),
        (8, 1, 1),
        (8, 7, 1),
    ],
)
@pytest.mark.parametrize("cached", [False, True])
def test_pcp_transport_uses_largest_rank_local_extent(pcp, query, expected, cached):
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager

    manager = object.__new__(AscendPCPManager)
    manager.shard_decode_requests = False
    manager.pcp_world_size = pcp
    manager.dcp_world_size = 1
    manager.vllm_config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, decode_context_parallel_size=1, pcp_shard_decode_requests=True
        ),
    )
    # Pure prefill uses the inherited DualChunkSwap partition policy.
    output = SimpleNamespace(
        total_num_scheduled_tokens=query,
        num_scheduled_tokens={"r": query},
        scheduled_new_reqs=[SimpleNamespace(req_id="r", prefill_token_ids=list(range(query)))],
        sawtooth_request_steps={"r": SimpleNamespace(token_start=0)},
    )
    runner = SimpleNamespace(
        pcp_manager=manager,
        req_states=SimpleNamespace(
            req_id_to_index={"r": 0},
            prefill_len=SimpleNamespace(np=[query * 2]),
        ),
    )
    if cached:
        output.scheduled_new_reqs = []
        output.sawtooth_request_steps["r"].token_start = query
    assert sawtooth_transport.pcp_transport_num_tokens(output, runner) == expected
    if cached:
        output.num_scheduled_tokens = {"r": 1}
        output.total_num_scheduled_tokens = 1
        output.sawtooth_request_steps["r"].token_start = query * 2
        assert sawtooth_transport.pcp_transport_num_tokens(output, runner) == 1


@pytest.mark.parametrize("wire_sharded", [False, True])
def test_receive_wait_follows_preparation_and_precedes_activation_read(monkeypatch, wire_sharded):
    events = []
    stream = Stream()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=Event, current_stream=lambda device: stream), raising=False)
    plan = StagePlan.build(SawtoothConfig(True, 2), 4, 2)
    transport = make_transport(plan, 1)
    cmd = command(plan, 0, 0, 0)
    tensor = torch.ones(3, 1)
    wire = tensor[:1] if wire_sharded else tensor
    transfer = sawtooth_transport._Transfer(
        cmd, {"hidden": tensor}, {"hidden": wire}, [SimpleNamespace(wait=lambda: events.append("recv_wait"))]
    )
    monkeypatch.setattr(transport, "_post_receive", lambda *_args, **kwargs: transfer)
    monkeypatch.setattr(transport, "_send", lambda *_args, **kwargs: events.append("send"))
    if wire_sharded:
        transport.tp = object()

        def gather(wire, group, output):
            events.append("gather")
            return output, SimpleNamespace(wait=lambda: events.append("gather_wait"))

        monkeypatch.setattr(sawtooth_transport, "all_gather_async", gather)

    def execute(scheduled, incoming):
        assert events == []
        events.append("prepare")
        assert incoming.tensors["hidden"] is tensor
        events.append("copy")
        # A second tensor lookup must not repeat waits or collectives.
        assert incoming.tensors["hidden"] is tensor
        return IntermediateTensors({"hidden": tensor})

    transport.execute_round(
        SimpleNamespace(sawtooth_execution=cmd, total_num_scheduled_tokens=3),
        SimpleNamespace(execute_sawtooth_round=execute),
    )
    expected = ["prepare", "recv_wait"]
    if wire_sharded:
        expected += ["gather", "gather_wait"]
    assert events == expected + ["copy", "send"]
    assert transfer.consumer_done is not None


@pytest.mark.parametrize(
    "counts,prefills",
    [([10240], [True]), ([4179], [True]), ([7], [True]), ([1], [True]), ([10240, 8, 7], [True, False, True])],
)
def test_pcp8_partition_preserves_all_real_tokens(counts, prefills):
    import numpy as np

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager

    manager = object.__new__(AscendPCPManager)
    manager.shard_decode_requests = True
    manager.pcp_world_size = 8
    manager.dcp_world_size = 1
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=8, decode_context_parallel_size=1)
    )
    counts = np.asarray(counts, dtype=np.int32)
    prefills = np.asarray(prefills, dtype=np.bool_)
    extents = [sum(size for _, _, size in manager._iter_rank_chunks(rank, counts, prefills)) for rank in range(8)]
    # PCP decode sharding assigns each request to one owner, including mixed batches.
    expected = int(counts.sum())
    assert sum(extents) == expected
    assert max(extents) == manager.get_num_tokens_for_dispatch(counts, prefills)


@pytest.mark.parametrize(
    "dcp,spec,rows",
    [(1, None, 2176), (2, None, 16384), (1, SpeculativeConfig(method="ngram", num_speculative_tokens=7), 16384)],
)
def test_pcp_transport_reserves_local_rows_for_three_slots(dcp, spec, rows):
    plan = StagePlan.build(SawtoothConfig(True, 2), 4, 2)
    transport = make_transport(plan, 0, slots=3)
    transport.tp = SimpleNamespace(world_size=2)
    transport.max_tokens = 16384
    transport.config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=64), speculative_config=spec)
    manager = SimpleNamespace(pcp_world_size=8, dcp_world_size=dcp)
    model = SimpleNamespace(get_sawtooth_carry_schema=lambda edge, n: {"x": ((n, 3), torch.float32)})
    transport.initialize_buffers(model, manager)
    buffers = [pool["x"] for pool in transport.buffers.values()]
    assert len(buffers) == 9
    assert len({t.data_ptr() for t in buffers}) == 9
    assert all(t.shape == (rows, 3) for t in buffers)
    assert all(pool["x"].numel() == rows * 3 // 2 for pool in transport.recv_wire_buffers.values())


@pytest.mark.parametrize(
    "counts,starts,prompt_lens,replicated_rows,drafts",
    [
        ([16384], [0], [131072], None, 0),
        ([16195] + [3] * 63, [256] * 64, [131072] * 64, None, 0),
        ([16321] + [1] * 63, [0] + [128] * 63, [131072] + [128] * 63, None, 0),
        ([1, 4097, 1, 7, 1], [127, 0, 128, 1, 0], [128, 5000, 128, 32, 1], None, 0),
        ([1] * 63, [128] * 63, [128] * 63, None, 0),
        ([1], [128], [128], None, 0),
        # The cached one-token extension is replicated on every PCP rank.
        ([1, 7], [127, 0], [128, 512], 3, 0),
        ([4, 7], [127, 0], [128, 512], 6, 3),
    ],
)
def test_pcp_transport_extent_matches_current_partition(counts, starts, prompt_lens, replicated_rows, drafts):
    import numpy as np

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager

    manager = AscendPCPManager.__new__(AscendPCPManager)
    manager.pcp_world_size, manager.dcp_world_size = (4 if replicated_rows else 8), 1
    manager.shard_decode_requests = replicated_rows is None
    manager.vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(method="dspark") if drafts else None)
    # A different batch was bound last, possibly with another request count.
    manager._dispatch_prefill_runs_as_decode_np = np.ones(2, dtype=np.bool_)
    ids = [str(i) for i in range(len(counts))]
    output = SimpleNamespace(
        total_num_scheduled_tokens=sum(counts),
        num_scheduled_tokens=dict(zip(ids, counts)),
        scheduled_new_reqs=[],
        scheduled_spec_decode_tokens={ids[0]: [-1] * drafts} if drafts else {},
        sawtooth_request_steps={rid: SimpleNamespace(token_start=n) for rid, n in zip(ids, starts)},
    )
    runner = SimpleNamespace(
        pcp_manager=manager,
        req_states=SimpleNamespace(
            req_id_to_index={rid: i for i, rid in enumerate(ids)}, prefill_len=SimpleNamespace(np=prompt_lens)
        ),
    )
    rows = sawtooth_transport.pcp_transport_num_tokens(output, runner)
    lengths = np.array(counts)
    phases = np.array(starts) < prompt_lens
    state = SimpleNamespace(
        has_prefill=bool(phases.any()),
        is_prefilling_np=phases,
        num_scheduled_tokens=lengths,
        num_draft_tokens_np=np.array([drafts, 0]) if drafts else None,
        num_computed_prefill_tokens_np=np.minimum(starts, prompt_lens),
    )
    state._replace = lambda **kw: SimpleNamespace(**(vars(state) | kw))
    state = manager.prepare_pcp_batch_req_state(state)
    manager.set_dispatch_batch_req_state(state)
    assert rows == manager.get_num_tokens_for_dispatch(lengths, phases)
    assert rows <= 2176
    if replicated_rows:
        assert rows == replicated_rows


@pytest.mark.parametrize(
    "sharded,adaptive,dcp,width,rows",
    [
        (True, False, 1, 3, 4770),
        (False, False, 1, 3, 5248),
        (True, True, 1, 3, 16384),
        (True, False, 2, 3, 16384),
        (True, False, 1, 4, 6016),
    ],
)
def test_dspark_transport_rows(sharded, adaptive, dcp, width, rows):
    plan = StagePlan.build(SawtoothConfig(True, 2), 4, 2)
    transport = make_transport(plan, 0, slots=3)
    transport.tp = None
    transport.max_tokens = 16384
    spec = SimpleNamespace(method="dspark", num_speculative_tokens=width, enable_adaptive_verification=adaptive)
    transport.config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=384), speculative_config=spec)
    manager = SimpleNamespace(pcp_world_size=4, dcp_world_size=dcp, shard_decode_requests=sharded)
    model = SimpleNamespace(get_sawtooth_carry_schema=lambda edge, n: {"x": ((n, 3), torch.float32)})
    transport.initialize_buffers(model, manager)
    assert transport.reserved_bytes == 9 * rows * 3 * 4
    assert len({v["x"].data_ptr() for v in transport.buffers.values()}) == 9
