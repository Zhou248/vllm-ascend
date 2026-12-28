# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bounded, schema-driven transport for virtual pipeline rounds.

The control-plane command is the metadata message. No object receive is needed
to post a wrap receive. Activation process groups are deliberately created
without the GroupCoordinator cache: equal rank lists must not alias either
each other or the sampled-token communicator.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.distributed.pp_transport import (
    AsyncIntermediateTensors,
    PPTransport,
    check_intermediate_tensors,
    intermediate_tensor_specs,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import AsyncModelRunnerOutput

from vllm_ascend import envs
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.sawtooth.config import get_sawtooth_plan
from vllm_ascend.sawtooth.protocol import SawtoothExecution, SawtoothRoundCompleted, SawtoothRoundSubmitted
from vllm_ascend.utils import create_hccl_pg_options, enable_sp
from vllm_ascend.worker.v2.saw_ced_carry import active_carry, negotiate_window, plan_carry, prefix_views
from vllm_ascend.worker.v2.sawtooth_graph import stage_output_to_lease


@dataclass
class RoundLedger:
    """Reject stale/duplicate commands before they can write KV or send data."""

    plan_id: str
    num_rounds: int
    capacity: int
    command_seq: int = -1
    slots: dict[int, SawtoothExecution] = field(default_factory=dict)

    def accept(self, command: SawtoothExecution) -> None:
        if command.plan_id != self.plan_id or command.num_rounds != self.num_rounds:
            raise ValueError("Sawtooth command does not match the worker stage plan")
        if not 0 <= command.slot_id < self.capacity:
            raise ValueError("Sawtooth slot exceeds the reserved transport capacity")
        if not 0 <= command.round_id < self.num_rounds:
            raise ValueError("Invalid sawtooth round")
        if command.command_seq <= self.command_seq:
            raise ValueError("Duplicate or out-of-order sawtooth command")
        previous = self.slots.get(command.slot_id)
        if command.is_first_round:
            if previous is not None and (
                not previous.is_last_round
                or command.slot_generation <= previous.slot_generation
                or command.batch_id == previous.batch_id
            ):
                raise ValueError("Sawtooth slot is live or has a stale generation")
        elif previous is None or (
            previous.batch_id != command.batch_id
            or previous.slot_generation != command.slot_generation
            or previous.round_id + 1 != command.round_id
        ):
            raise ValueError("Sawtooth continuation has no matching predecessor")
        self.command_seq = command.command_seq
        self.slots[command.slot_id] = command


@dataclass
class _Transfer(PPTransport):
    """One leased edge of the logical pipeline.

    The engine knows the receiving round and its schema before dispatch.
    Pre-post the return edge independently of the ordinary PP stream. A
    blocking shape exchange on that edge could stall the preceding round.
    """

    command: SawtoothExecution
    tensors: dict[str, torch.Tensor]
    wires: dict[str, torch.Tensor]
    handles: list[Any]
    # A receive is reusable after its consumer, not merely after HCCL writes it.
    consumer_done: Any = None

    channel: Any = None
    peer: int = -1
    pending: AsyncIntermediateTensors | None = None

    def send(self, tensors, pp_group):
        if tensors is not self.tensors or self.handles:
            raise RuntimeError("Expected a fresh Layered PP send lease")
        self.handles.extend(
            torch.distributed.isend(tensor, dst=pp_group.ranks[self.peer], group=self.channel)
            for tensor in self.wires.values()
            if tensor.numel()
        )

    def recv(self, pp_group):
        if self.pending is not None:
            raise RuntimeError("Layered PP receive already posted")
        self.handles.extend(
            torch.distributed.irecv(tensor, src=pp_group.ranks[self.peer], group=self.channel)
            for tensor in self.wires.values()
            if tensor.numel()
        )
        self.pending = AsyncIntermediateTensors(self.tensors, comm_handles=self.handles)
        return self.pending

    def wait_sends(self):
        for handle in self.handles:
            _stream_dependency(handle)

    def communication_done(self) -> bool:
        return all(handle.is_completed() for handle in self.handles)


@dataclass
class AsyncSawtoothRoundOutput(AsyncModelRunnerOutput):
    """Wait on the response thread, leaving the worker RPC loop free to submit."""

    execution: SawtoothExecution
    completion_event: Any
    compute_event: Any
    # Keep Work objects alive until their completion fence has been observed.
    handles: tuple[Any, ...]

    def get_kv_connector_output(self):
        # Virtual rounds never own a connector transfer.
        return None

    def get_output(self) -> Any:
        self.completion_event.synchronize()
        return SawtoothRoundCompleted(self.execution)


def _stream_dependency(handle: Any) -> None:
    """Insert a dependency on the current device stream.

    WorkHCCL.wait inserts the completing event into the current NPU stream
    with the default nonblocking HCCL setting. Do not use the inherited generic
    Work.block_current_stream: its StreamBlock implementation is unavailable
    for PrivateUse1 in torch 2.10 / torch_npu 2.10, despite hasattr returning true.
    HCCL blocking-wait mode must be rejected by the startup configuration.
    """
    handle.wait()


def _validate_nonblocking_hccl() -> None:
    value = envs.TORCH_HCCL_BLOCKING_WAIT
    if value is None:
        value = envs.HCCL_BLOCKING_WAIT
    if value not in (None, "0"):
        raise ValueError("Sawtooth requires nonblocking HCCL Work.wait; set TORCH_HCCL_BLOCKING_WAIT=0")


def pcp_transport_num_tokens(output, runner):
    """Match PCP dispatch's local extent before posting a stage receive."""
    manager = getattr(runner, "pcp_manager", None)
    if manager is None or not output.total_num_scheduled_tokens:
        return output.total_num_scheduled_tokens
    new_lengths = {data.req_id: len(data.prefill_token_ids) for data in output.scheduled_new_reqs}
    counts, prefilling, starts = [], [], []
    spec = manager.vllm_config.speculative_config
    dspark = manager.dcp_world_size == 1 and getattr(spec, "method", None) == "dspark"
    items = output.num_scheduled_tokens.items()
    if dspark and manager.is_decode_sharded:
        # PCP assigns ownership by decode ordinal. Equal-width queries are
        # order-independent. For mixed widths follow the runner's stable order.
        sizes = output.num_scheduled_tokens
        if min(sizes.values()) != max(sizes.values()):
            from vllm.v1.worker.gpu.model_runner import sort_batch_req_ids

            from vllm_ascend.sawtooth.input_plan import get_cpu_input_plan

            plan = get_cpu_input_plan(output, runner.decode_query_len)
            ids = (
                plan[0]
                if plan is not None
                else sort_batch_req_ids(sizes, output.scheduled_spec_decode_tokens, runner.decode_query_len)
            )
            items = [(rid, sizes[rid]) for rid in ids]
    for rid, count in items:
        prompt_len = new_lengths.get(rid)
        if prompt_len is None:
            index = runner.req_states.req_id_to_index[rid]
            prompt_len = runner.req_states.prefill_len.np[index]
        counts.append(count)
        start = output.sawtooth_request_steps[rid].token_start
        starts.append(start)
        prefilling.append(start < prompt_len)
    counts = np.asarray(counts, dtype=np.int32)
    prefilling = np.asarray(prefilling, dtype=np.bool_)
    if dspark:
        drafts = output.scheduled_spec_decode_tokens
        widths = None
        if manager.is_decode_sharded and drafts and prefilling.any():
            widths = np.fromiter((len(drafts.get(rid, ())) for rid, _ in items), np.int32, len(counts))
        return manager.get_sawtooth_transport_extent(counts, prefilling, np.asarray(starts), widths)
    if manager.vllm_config.speculative_config is None and manager.dcp_world_size == 1:
        return manager.get_sawtooth_transport_extent(counts, prefilling, np.asarray(starts))
    return manager.get_num_tokens_for_dispatch(counts, prefilling)


def _transport_view(buffer: torch.Tensor, rows: int) -> torch.Tensor:
    if rows <= buffer.shape[0]:
        return buffer[:rows]
    # An exceptional unpartitioned extent may still fit the global scheduler
    # budget. The transfer owns this exact-size allocation through its fences.
    return buffer.new_empty((rows, *buffer.shape[1:]))


class SawtoothTransport:
    def __init__(self, vllm_config: Any, device: torch.device):
        _validate_nonblocking_hccl()
        self.config = vllm_config
        self.device = device
        self.pp = get_pp_group()
        self.tp = None if enable_sp(vllm_config) else get_tp_group()
        self.rank = self.pp.rank_in_group
        self.size = self.pp.world_size
        self.plan = get_sawtooth_plan(vllm_config, vllm_config.model_config.get_total_num_hidden_layers(), self.rank)
        if self.plan is None:
            raise ValueError("SawtoothTransport requires an enabled stage plan")
        self.enable_round_slot_scheduling = self.plan.config.enable_round_slot_scheduling
        self.capacity = self.plan.config.max_live_batches or vllm_config.max_concurrent_batches
        self.max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.ledger = RoundLedger(self.plan.plan_id, self.plan.virtual_size, self.capacity)
        self.groups: dict[str, Any] = {}
        # Every WORLD rank enters all new_group calls in this same order.
        for channel in ("ordinary", "wrap"):
            for ranks in self.pp.group_ranks:
                group = torch.distributed.new_group(
                    ranks,
                    backend="hccl",
                    pg_options=create_hccl_pg_options(f"sawtooth_{channel}"),
                )
                if self.pp.rank in ranks:
                    self.groups[channel] = group
        self.send_streams = {name: torch.npu.Stream(device=device) for name in self.groups}
        self.recv_streams = {name: torch.npu.Stream(device=device) for name in self.groups}
        self.completion_stream = torch.npu.Stream(device=device) if self.enable_round_slot_scheduling else None
        self.buffers: dict[tuple[int, int, str], dict[str, torch.Tensor]] = {}
        self.recv_wire_buffers: dict[tuple[int, int, str], dict[str, torch.Tensor]] = {}
        self.transfers: dict[tuple[int, int, str], _Transfer] = {}
        self.channel_sequences: dict[tuple[str, str], int] = {}
        self.schema = None
        self._initialize_p2p_channels()

    def _initialize_p2p_channels(self) -> None:
        """Build the actual peer communicators before any early wrap receive.

        HCCL lazily creates P2P communicators independently of its collective
        communicator. An all_reduce warmup therefore cannot prevent rank zero's
        first wrap recv and rank one's first ordinary recv from waiting on each
        other's store rendezvous. Every PP rank visits each edge in the same
        order, with both endpoints posting a matching real transfer.
        """
        payload = torch.zeros(1, device=self.device)
        handles = []
        edges = [("ordinary", rank, rank + 1) for rank in range(self.size - 1)]
        edges.append(("wrap", self.size - 1, 0))
        for channel, source, destination in edges:
            if self.rank == source:
                handles.append(
                    torch.distributed.isend(payload, dst=self.pp.ranks[destination], group=self.groups[channel])
                )
            elif self.rank == destination:
                handles.append(torch.distributed.irecv(payload, src=self.pp.ranks[source], group=self.groups[channel]))
            if self.rank in (source, destination):
                _stream_dependency(handles[-1])
            # All endpoints have returned from first-use communicator creation
            # before any rank starts creating the next edge. This CPU barrier
            # is startup-only and never shares the activation communication PG.
            torch.distributed.barrier(group=self.pp.cpu_group)
        # Startup only: retain the payload and Works through actual completion.
        # Serving commands use stream events and never synchronize the host.
        torch.npu.current_stream(self.device).synchronize()

    def initialize_buffers(self, model: Any, pcp_manager=None) -> None:
        """Reserve every continuation's buffers before KV memory profiling."""
        self.schema = model.get_sawtooth_carry_schema
        self.ced_window = negotiate_window(model, self)
        rows = self.max_tokens
        spec = self.config.speculative_config
        if (
            pcp_manager is not None
            and pcp_manager.dcp_world_size == 1
            and (spec is None or (spec.method == "dspark" and not spec.enable_adaptive_verification))
        ):
            # DualChunkSwap assigns at most 2*ceil(q/(2*P)) rows per
            # prefill request locally. A verification can contribute every
            # draft position plus its target row to the same PCP rank.
            pcp = pcp_manager.pcp_world_size
            per_request = max(2, 1 + spec.num_speculative_tokens) if spec is not None else 2
            rows = min(rows, (rows + pcp - 1) // pcp + per_request * self.config.scheduler_config.max_num_seqs)
            if spec is not None and spec.num_speculative_tokens == 3 and pcp > 1:
                # Fixed DSpark-3, DCP=1. Each prefill adds at most
                # (2P-1)/P rows above its fair share (two rounded chunks).
                # A decode adds at most 4(P-1)/P on its owner. With sharding
                # only ceil(d/P) of d decodes can belong to the same rank.
                # The first owner adds at most 4(P-1) numerator units.
                # Each additional owner needs P more requests, costing
                # P(2P-1) >= 4(P-1) units of prefill slack.
                n = self.config.scheduler_config.max_num_seqs
                extra = 4 * (pcp - 1) * n
                if getattr(pcp_manager, "shard_decode_requests", False):
                    extra = max((2 * pcp - 1) * n, (2 * pcp - 1) * (n - 1) + 4 * (pcp - 1))
                rows = min(rows, (self.max_tokens + extra + pcp - 1) // pcp)
        for slot in range(self.capacity):
            for round_id in range(self.plan.virtual_size):
                group_id = round_id * self.size + self.rank
                for direction, edge in (("recv", group_id - 1), ("send", group_id)):
                    if edge < 0 or edge >= self.plan.num_groups - 1:
                        continue
                    specs = self.schema(edge, rows)
                    buffers = {}
                    for name, (shape, dtype) in specs.items():
                        if not shape or shape[0] != rows:
                            raise ValueError(f"Carry {name} must have a static token-leading shape")
                        buffers[name] = torch.empty(shape, dtype=dtype, device=self.device)
                    self.buffers[slot, round_id, direction] = buffers
                    if direction == "recv" and self.tp is not None and self.tp.world_size > 1:
                        # Keep the receive shard disjoint from the all-gather
                        # output. HCCL must not rely on aliased input/output.
                        # Reserve before KV profiling, including the worst-case
                        # divisible prefix of token-count-dependent ID carries.
                        self.recv_wire_buffers[slot, round_id, direction] = {
                            name: torch.empty(
                                tensor.numel() // self.tp.world_size, dtype=tensor.dtype, device=self.device
                            )
                            for name, tensor in buffers.items()
                        }

    @property
    def reserved_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for pool in (self.buffers, self.recv_wire_buffers)
            for values in pool.values()
            for t in values.values()
        )

    def _sequence(self, channel: str, direction: str, command: SawtoothExecution) -> None:
        key = channel, direction
        if command.command_seq <= self.channel_sequences.get(key, -1):
            raise ValueError("Sawtooth channel order differs from command order")
        self.channel_sequences[key] = command.command_seq

    def _buffer(
        self, command: SawtoothExecution, round_id: int, direction: str, num_tokens: int
    ) -> tuple[tuple[int, int, str], dict[str, torch.Tensor]]:
        key = command.slot_id, round_id, direction
        previous = self.transfers.get(key)
        if previous is not None:
            # Slot generations are reused only after the engine terminal fence.
            # Never wait for an unmatched old send at RPC entry.
            if not previous.communication_done():
                raise RuntimeError("Transport slot reused before its terminal communication fence")
            if previous.consumer_done is not None:
                torch.npu.current_stream(self.device).wait_event(previous.consumer_done)
        values = {name: _transport_view(tensor, num_tokens) for name, tensor in self.buffers[key].items()}
        return key, values

    def _wire_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.tp is not None and self.tp.world_size > 1 and tensor.numel() % self.tp.world_size == 0:
            return tensor.reshape(self.tp.world_size, -1)[self.tp.rank_in_group]
        return tensor

    def _post_receive(
        self, command: SawtoothExecution, round_id: int, num_tokens: int, channel: str, *, compact=0
    ) -> _Transfer:
        self._sequence(channel, "recv", command)
        stream = self.recv_streams[channel]
        with torch.npu.stream(stream):
            key, tensors = self._buffer(command, round_id, "recv", num_tokens)
            if compact:
                if self.rank != 1 or channel != "ordinary" or round_id != 1:
                    raise RuntimeError("Invalid compact receive edge")
                tensors = prefix_views(tensors, compact)
            wires = {}
            for name, tensor in tensors.items():
                if self.tp is not None and self.tp.world_size > 1 and tensor.numel() % self.tp.world_size == 0:
                    wires[name] = _transport_view(
                        self.recv_wire_buffers[key][name], tensor.numel() // self.tp.world_size
                    )
                else:
                    wires[name] = tensor
            source = self.size - 1 if channel == "wrap" else self.rank - 1
            transfer = _Transfer(command, tensors, wires, [], channel=self.groups[channel], peer=source)
            transfer.recv(self.pp)
        self.transfers[key] = transfer
        # Do not wait or all-gather here: an early wrap recv must not gate B.r0.
        return transfer

    def _consume(self, transfer: _Transfer) -> IntermediateTensors:
        if transfer.pending is not None:
            transfer.pending.wait_for_comm()
        else:
            transfer.wait_sends()
        for name, wire in transfer.wires.items():
            tensor = transfer.tensors[name]
            if self.tp is not None and wire is not tensor and tensor.numel():
                # Gather only when this round executes, on the compute stream,
                # keeping TP collectives in the model's command order.
                # The receive shard and full output have fixed leased storage.
                # Avoid allocating a full temporary and copying it each round.
                _, handle = all_gather_async(wire, self.tp, output=tensor.reshape(-1))
                transfer.handles.append(handle)
                _stream_dependency(handle)
        return IntermediateTensors(transfer.tensors)

    def _send(self, command: SawtoothExecution, output: IntermediateTensors, num_tokens: int, *, compact=0) -> None:
        channel = "wrap" if self.rank == self.size - 1 else "ordinary"
        self._sequence(channel, "send", command)
        key, tensors = self._buffer(command, command.round_id, "send", num_tokens)
        if compact:
            if self.rank != 0 or channel != "ordinary" or command.round_id != 1:
                raise RuntimeError("Invalid compact send edge")
            tensors = prefix_views(tensors, compact)
            output = IntermediateTensors(prefix_views(output.tensors, compact))
        lease = IntermediateTensors(tensors)
        check_intermediate_tensors(output.tensors, intermediate_tensor_specs(lease, frozenset()))
        stage_output_to_lease(output, lease)
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream(self.device))
        stream = self.send_streams[channel]
        with torch.npu.stream(stream):
            stream.wait_event(ready)
            wires = {name: self._wire_tensor(tensor) for name, tensor in tensors.items()}
            destination = 0 if channel == "wrap" else self.rank + 1
            transfer = _Transfer(command, tensors, wires, [], ready, self.groups[channel], destination)
            transfer.send(tensors, self.pp)
        self.transfers[key] = transfer

    def _round_completion(self, command: SawtoothExecution) -> AsyncSawtoothRoundOutput:
        compute_done = torch.npu.Event()
        compute_done.record(torch.npu.current_stream(self.device))
        # Snapshot this command's transfers, including an early wrap receive.
        # G2 still owns its hidden-state lease even after this round retires.
        handles = tuple(
            handle for transfer in self.transfers.values() if transfer.command == command for handle in transfer.handles
        )
        completed = torch.npu.Event()
        assert self.completion_stream is not None
        with torch.npu.stream(self.completion_stream):
            self.completion_stream.wait_event(compute_done)
            for handle in handles:
                # Work.wait only inserts a device dependency. Recording an
                # event after it lets the output thread wait for actual send
                # completion without fencing the model's compute stream.
                _stream_dependency(handle)
            completed.record(self.completion_stream)
        return AsyncSawtoothRoundOutput(command, completed, compute_done, handles)

    def execute_round(
        self, scheduler_output: Any, runner: Any
    ) -> SawtoothRoundSubmitted | AsyncSawtoothRoundOutput | None:
        command = scheduler_output.sawtooth_execution
        if not isinstance(command, SawtoothExecution):
            raise TypeError("Sawtooth execution requires a typed round command")
        num_tokens = pcp_transport_num_tokens(scheduler_output, runner)
        if not 0 <= num_tokens <= self.max_tokens:
            raise ValueError("Sawtooth token count exceeds its reserved buffers")
        self.ledger.accept(command)
        carry = plan_carry(self, scheduler_output, runner, num_tokens)
        incoming = None
        if num_tokens:
            if self.rank == 0:
                if not command.is_first_round:
                    incoming = self.transfers[command.slot_id, command.round_id, "recv"]
                    if (
                        incoming.command.batch_id != command.batch_id
                        or incoming.command.slot_generation != command.slot_generation
                        or incoming.command.round_id + 1 != command.round_id
                    ):
                        raise ValueError("Wrap receive does not match the continuation")
            else:
                if carry is not None:
                    incoming = self._post_receive(
                        command, command.round_id, num_tokens, "ordinary", compact=carry.width
                    )
                else:
                    incoming = self._post_receive(command, command.round_id, num_tokens, "ordinary")
        intermediate = None
        if incoming is not None:
            # Match native PP: prepare KV/metadata while receive is in flight.
            # The first activation read inserts receive/gather dependencies on
            # the compute stream; posting and buffer lease order stay unchanged.
            intermediate = AsyncIntermediateTensors(
                incoming.tensors,
                comm_postprocess=[lambda: self._consume(incoming)],
            )
        if carry is None:
            output = runner.execute_sawtooth_round(scheduler_output, intermediate)
        else:
            with active_carry(carry):
                output = runner.execute_sawtooth_round(scheduler_output, intermediate)
        if incoming is not None:
            incoming.consumer_done = torch.npu.Event()
            incoming.consumer_done.record(torch.npu.current_stream(self.device))
        is_model_exit = command.is_last_round and self.rank == self.size - 1
        if num_tokens and not is_model_exit:
            if not isinstance(output, IntermediateTensors):
                raise TypeError("Non-final sawtooth stage must return IntermediateTensors")
            if carry is not None:
                self._send(command, output, num_tokens, compact=carry.width)
            else:
                self._send(command, output, num_tokens)
        elif output is not None:
            raise TypeError("Final sawtooth stage must retain its output for sampling")
        if num_tokens and self.rank == 0 and not command.is_last_round:
            # The local forward (including allocator/operator device syncs)
            # and ordinary send must be submitted before this future receive.
            # Otherwise a device sync waits for the wrap, whose producer is
            # still waiting for the ordinary send we have not submitted yet.
            # Only this command's outgoing edge is posted: posting all V-1
            # wraps at once would corrupt FIFO matching across batches.
            self._post_receive(command, command.round_id + 1, num_tokens, "wrap")
        if self.enable_round_slot_scheduling:
            return self._round_completion(command)
        return None if command.is_last_round else SawtoothRoundSubmitted(command)

    def close(self) -> None:
        # Shutdown is outside the execution hot path. All admitted batches must
        # be drained by EngineCore before workers are shut down.
        for transfer in self.transfers.values():
            for handle in transfer.handles:
                handle.wait()
        torch.npu.current_stream(self.device).synchronize()
        for group in self.groups.values():
            torch.distributed.destroy_process_group(group)
        self.groups.clear()
        self.transfers.clear()
        self.buffers.clear()
        self.recv_wire_buffers.clear()
