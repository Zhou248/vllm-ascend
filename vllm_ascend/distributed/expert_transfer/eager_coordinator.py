# SPDX-License-Identifier: Apache-2.0
"""Serialized static-EP eager and FULL execution: plan, materialize, READY, commit."""

from __future__ import annotations

import os
import re
import socket
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from time import monotonic_ns

import torch
import torch.distributed as dist
from vllm.logger import logger
from vllm.platforms import current_platform

from vllm_ascend.cpu_binding import DeviceInfo

from .expert_offload_utils import ExpertWeightView
from .global_routing import RankRoutingSnapshot
from .global_store.directory import CanonicalExpertDirectory
from .global_store.provider import GlobalExpertSourceProvider, LocalExpertSourceProvider
from .global_store.shared import MappedExpertShard, StagedExpertSourceProvider
from .multi_card_planner import ExpertResidency
from .staged_transfer import PACK_THREADS, StagedExpertTransfer, staging_bytes

CONTROL_TIMEOUT = timedelta(seconds=300)
NS_PER_MS = 1_000_000
TOPO_TIMEOUT_SECONDS = 5


def _staging_cpus(npu, topology, allowed):
    """Split a shared NUMA CPU list consistently, even with reordered visible devices."""
    local = set(topology.get(npu, ()))
    available = sorted(local & allowed)
    if len(available) < PACK_THREADS:
        return set()
    peers = sorted(device for device, cpus in topology.items() if set(cpus) == local)
    if len(available) < PACK_THREADS * len(peers):
        return set(available)
    i = peers.index(npu)
    return set(available[i * len(available) // len(peers) : (i + 1) * len(available) // len(peers)])


def _resolve_staging_cpus(device):
    try:
        ordinal = device.index if device.index is not None else torch.npu.current_device()
        npu = current_platform.visible_device_id_to_physical_device_id(ordinal)
        output = subprocess.check_output(
            ["npu-smi", "info", "-t", "topo"], text=True, timeout=TOPO_TIMEOUT_SECONDS, stderr=subprocess.DEVNULL
        )
        allowed = os.sched_getaffinity(0)
        topology = DeviceInfo.parse_topo_output(output)
        if not topology:
            # A3 reports a link matrix with Phy-ID rows but no CPU column.
            # Use disjoint global slices without claiming NUMA locality.
            ids = [int(rank) for rank in re.findall(r"^Phy-ID(\d+)\s", output, re.MULTILINE)]
            if npu in ids and len(allowed) >= PACK_THREADS * len(ids):
                topology = {rank: sorted(allowed) for rank in ids}
        cpus = _staging_cpus(npu, topology, allowed)
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        logger.warning("Expert H2H using inherited CPU affinity: %s", exc)
        return set()
    if not cpus:
        logger.warning("Expert H2H using inherited CPU affinity for NPU %d: insufficient local CPUs", npu)
    return cpus


@contextmanager
def _staging_affinity(cpus):
    # Only the calling Linux thread changes its mask. New packing threads inherit it.
    previous = None
    if cpus:
        try:
            allowed = os.sched_getaffinity(0)
            if cpus < allowed:
                os.sched_setaffinity(0, cpus)
                previous = allowed
        except OSError as exc:
            logger.warning("Cannot set expert H2H affinity: %s", exc)
    try:
        yield
    finally:
        if previous is not None:
            os.sched_setaffinity(0, previous)


class TransferWaitStats:
    """Cumulative READY arrival skew for one EP group on one host."""

    def __init__(self, size: int):
        self.rounds = 0
        self.transfer_rounds = 0
        self.loads = [0] * size
        self.wait_ns = [0] * size

    def record(self, arrivals: list[tuple[int, int]]) -> None:
        self.rounds += 1
        if not any(loads for _, loads in arrivals):
            return
        self.transfer_rounds += 1
        last_ready = max(timestamp for timestamp, _ in arrivals)
        for rank, (timestamp, loads) in enumerate(arrivals):
            self.loads[rank] += loads
            self.wait_ns[rank] += last_ready - timestamp

    def log(self, balance_transfers: bool) -> None:
        logger.info(
            "[EXPERT-OFFLOAD-WAIT] balance_transfers=%s resident_rounds=%d transfer_rounds=%d "
            "loads_per_rank=%s wait_ms_per_rank=%s fast_rank_wait_total_ms=%.3f",
            balance_transfers,
            self.rounds,
            self.transfer_rounds,
            tuple(self.loads),
            tuple(round(value / NS_PER_MS, 3) for value in self.wait_ns),
            sum(self.wait_ns) / NS_PER_MS,
        )


@dataclass(frozen=True)
class EagerBatchState:
    num_tokens: int = 0
    has_prefill: bool = False
    is_dummy: bool = True


class ExpertOffloadControl:
    """A job-owned Gloo group; never change or destroy the native EP group."""

    def __init__(self, group, *, owns_group=False):
        self.group = group
        self.owns_group = owns_group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self.sequence = 0
        self.failed = False

    @classmethod
    def from_runtime(cls, bindings):
        from vllm.distributed import get_ep_group, get_tp_group

        ep = get_ep_group()
        first = bindings[0]
        if ep.world_size != first.owner_layout.ep_size or ep.rank_in_group != first.owner_layout.ep_rank:
            raise ValueError("runtime EP rank/size differs from canonical checkpoint ownership")
        tp = get_tp_group()
        if first.topology.tensor_parallel_size > 1:
            from vllm_ascend.distributed.parallel_state import get_mc2_group

            if list(tp.ranks) != list(ep.ranks) or list(get_mc2_group().ranks) != list(ep.ranks):
                raise ValueError("TP-only offload requires TP, EP and MC2 to have identical rank order")
        group = dist.new_group(ranks=ep.ranks, backend="gloo", timeout=CONTROL_TIMEOUT, use_local_synchronization=True)
        return cls(group, owns_group=True)

    def gather(self, stage, value):
        if self.failed:
            raise RuntimeError("expert offload control is failed; restart the workers")
        packet = (self.sequence, stage, value)
        self.sequence += 1
        gathered = [None] * self.size
        try:
            dist.all_gather_object(gathered, packet, group=self.group)
            if any(item[:2] != packet[:2] for item in gathered):
                raise RuntimeError("expert offload ranks entered different layers or protocol rounds")
        except BaseException:
            self.failed = True
            raise
        return [item[2] for item in gathered]

    def check(self, stage, failure=None, *, payload=None):
        # Keep the original failure-only packet when wait logging is disabled.
        if payload is None:
            failures = [error for error in self.gather(stage, failure) if error is not None]
            values = None
        else:
            results = self.gather(stage, (failure, payload))
            failures = [error for error, _ in results if error is not None]
            values = [value for _, value in results]
        if failures:
            self.failed = True
            raise RuntimeError("expert materialization failed: " + "; ".join(failures))
        return values

    def close(self):
        if self.owns_group:
            dist.destroy_process_group(self.group)
            self.owns_group = False


class EagerExpertCoordinator:
    """Own shared sources and globally committed maps for one backbone."""

    def __init__(self, bindings, control):
        self.bindings = list(bindings)
        self.control = control
        self.shards = []
        self.previous = {}
        self.batch_transfer = None
        self.failed = False
        self.log_transfer_wait = self.bindings[0].log_transfer_wait
        self.wait_stats = TransferWaitStats(control.size) if self.log_transfer_wait and control.rank == 0 else None

    @classmethod
    def bootstrap(cls, bindings, control=None):
        bindings = list(bindings)
        control = control or ExpertOffloadControl.from_runtime(bindings)
        runtime = cls(bindings, control)
        try:
            runtime._bootstrap()
        except BaseException:
            runtime.close()
            raise
        return runtime

    def _bootstrap(self):
        specs = []
        for binding in self.bindings:
            if binding.owner_layout.ep_size != self.control.size or binding.owner_layout.ep_rank != self.control.rank:
                raise ValueError("binding canonical ownership differs from the control group")
            specs.append(
                (
                    binding.layer_key,
                    binding.topology,
                    binding.balance_transfers,
                    binding.log_transfer_wait,
                    binding.log_h2h_stats,
                    binding.experts_per_bank,
                    binding.num_experts,
                    binding.num_slots,
                    binding.top_k,
                    tuple((name, item.layout) for name, item in binding.host_store.prepared.items()),
                    tuple(
                        (name, value) for name, value in vars(binding.lrc).items() if isinstance(value, (int, float))
                    ),
                )
            )
        identity = (socket.gethostname(), os.stat("/proc/self/ns/pid").st_ino, os.stat("/proc/self/ns/mnt").st_ino)
        if any(item != (identity, specs) for item in self.control.gather("bootstrap", (identity, specs))):
            raise ValueError("eager offload requires identical configuration and one container/PID namespace")
        first = self.bindings[0]
        cpus = set()
        if first.device.type == "npu":
            if any(binding.experts_per_bank != first.experts_per_bank for binding in self.bindings):
                raise ValueError("layers sharing staging banks must use the same experts_per_bank")
            expert_bytes = max(
                sum(item.expert_bytes for item in binding.host_store.prepared.values()) for binding in self.bindings
            )
            size = staging_bytes(expert_bytes, first.experts_per_bank)
            if any(binding.log_h2h_stats != first.log_h2h_stats for binding in self.bindings):
                raise ValueError("layers sharing staging banks must use the same log_h2h_stats")
            cpus = _resolve_staging_cpus(first.device)
            with _staging_affinity(cpus):
                if first.log_h2h_stats and cpus:
                    logger.info("Expert H2H rank=%d allowed_cpus=%s", self.control.rank, sorted(cpus))
                staging = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
                self.batch_transfer = StagedExpertTransfer(
                    staging, rank=self.control.rank, log_h2h_stats=first.log_h2h_stats
                )
        prefault_bytes = prefault_ns = fallback_shards = 0
        for binding in self.bindings:
            local = None
            failure = None
            try:
                with _staging_affinity(cpus):
                    local = MappedExpertShard.publish(binding.layer_key, binding.host_store, local_touch=bool(cpus))
                self.shards.append(local)
            except Exception as exc:
                failure = self._failure(exc)
            publications = self.control.gather(
                ("publish", binding.layer_key), (failure, None if local is None else local.descriptor)
            )
            if any(item[0] for item in publications):
                raise RuntimeError(
                    "canonical owner publication failed: " + "; ".join(item[0] for item in publications if item[0])
                )
            provider = None
            failure = None
            try:
                directory = CanonicalExpertDirectory(
                    binding.layer_key, binding.num_experts, self.control.size, binding.adapter.output_names
                )
                for rank, (_, descriptor) in enumerate(publications):
                    if descriptor.owner_layout.ep_rank != rank or descriptor.layer_key != binding.layer_key:
                        raise ValueError("canonical manifest has a different layer or EP owner")
                    shard = local if rank == self.control.rank else MappedExpertShard.open(descriptor)
                    if shard is not local:
                        self.shards.append(shard)
                        if self.batch_transfer is not None:
                            start = monotonic_ns()
                            with _staging_affinity(cpus):
                                if not shard.prefault_read():
                                    fallback_shards += 1
                            prefault_ns += monotonic_ns() - start
                            prefault_bytes += descriptor.nbytes
                    directory.publish(binding.layer_key, shard)
                directory.seal()
                provider = (
                    StagedExpertSourceProvider(directory, self.batch_transfer)
                    if self.batch_transfer is not None
                    else GlobalExpertSourceProvider(directory)
                )
                binding.set_source_provider(provider)
            except Exception as exc:
                failure = self._failure(exc)
            self.control.check(("mapped", binding.layer_key), failure)
            # The shared mapping becomes the owner's canonical store as well.
            # Do not retain a private pinned duplicate of every prepared shard.
            binding.host_store.prepared = dict(local.prepared)
            self.previous[binding.layer_name] = ExpertResidency.from_owner_shards(
                binding.layer_key, binding.num_experts, self.control.size, binding.num_slots
            )

        if prefault_bytes:
            logger.info(
                "Expert H2H rank=%d peer_prefault_bytes=%d prefault_ms=%.2f fallback_shards=%d",
                self.control.rank,
                prefault_bytes,
                prefault_ns / NS_PER_MS,
                fallback_shards,
            )

    def _failure(self, exc):
        return f"rank={self.control.rank}: {type(exc).__name__}: {exc}"

    def prepare(self, binding, layer, topk_ids, topk_weights, *, use_mc2=False):
        if self.failed:
            raise RuntimeError("eager expert weights may be partially overwritten; restart the workers")
        try:
            return self._prepare(binding, layer, topk_ids, topk_weights, use_mc2)
        except BaseException:
            # Preserving an old map cannot undo an in-place partial H2D.
            self.failed = True
            raise

    def _prepare(self, binding, layer, topk_ids, topk_weights, use_mc2):
        manager = binding.manager
        batch = manager.eager_batch or EagerBatchState()
        real_tokens = 0 if batch.is_dummy else batch.num_tokens
        weights, real_rows, use_full = self._coordinate(
            binding, topk_ids, topk_weights, real_tokens, batch.has_prefill, resident_only=use_mc2
        )
        ids = topk_ids.clone()
        weights_topk = topk_weights.clone()
        weights_topk[real_rows:] = 0
        if use_full:
            # Preserve force-balanced profile routes. All owner weights exist.
            ids.clamp_(0, binding.num_experts - 1)
        else:
            ids[real_rows:] = 0
            ids = binding.mapping.remap(ids)
            ids[real_rows:] = 0
        if use_mc2:
            active = torch.arange(len(ids), device=ids.device, dtype=torch.int32) < real_rows
            view, comm = binding.mc2_view(layer, active)
            return view, ids, weights_topk, comm
        physical_count = binding.num_experts if use_full else self.control.size * binding.num_slots
        comm = manager.get_comm(binding, layer.moe_config, physical_count)
        view = ExpertWeightView(layer, weights)
        view.global_num_experts = physical_count
        view.local_num_experts = physical_count // self.control.size
        view.moe_config = comm.moe_config if comm is not None else layer.moe_config
        return view, ids, weights_topk, comm

    def update_graph(self, binding, count):
        """Consume only the stream-ordered snapshots, never the next scheduler batch."""
        if self.failed:
            raise RuntimeError("distributed offload failed during a previous execution")
        ids = binding.topk_ids_cpu[:count].view(-1, binding.top_k)
        scores = binding.topk_weights_cpu
        if scores is not None:
            scores = scores[:count].view_as(ids)
        tokens = int(binding.observation_tokens_cpu[0])
        try:
            # Independent load stream: never wait for the stream blocked on
            # this callback. TorchExpertTransfer fences staged DMA before READY.
            torch.npu.set_device(binding.device)
            with torch.npu.stream(binding.manager.graph_load_stream):
                self._coordinate(binding, ids, scores, tokens, False, resident_only=True, captured=True)
        except BaseException:
            self.failed = True
            raise

    def _coordinate(self, binding, ids, scores, real_tokens, has_prefill, *, resident_only, captured=False):
        manager = binding.manager
        snapshot = None
        failure = None
        real_rows = 0
        try:
            if not captured:
                if scores is None or scores.shape != ids.shape:
                    raise ValueError("eager offload requires matching route IDs and weights")
                # Retire the previous graph callback and its map read before
                # accessing committed residency. Report copy failures to peers.
                ids = ids.detach().to(device="cpu", dtype=torch.long)
                scores = scores.detach().to(device="cpu", dtype=torch.float32)
            tp = binding.topology.tensor_parallel_size
            # TP replicates the DP batch, then splits the descriptor contiguously.
            # Even ranks with zero real rows contribute a snapshot and READY.
            rows = ids.shape[0]
            if resident_only and not 0 <= real_tokens <= tp * rows:
                raise ValueError("invalid real DP row count for MC2 descriptor")
            start = self.control.rank * rows if tp > 1 else 0
            real_rows = max(0, min(rows, real_tokens - start))
            snapshot = RankRoutingSnapshot.from_cpu(self.control.rank, ids, num_tokens=real_rows, router_scores=scores)
            if any(not 0 <= eid < binding.num_experts for row in snapshot.topk_ids for eid in row):
                raise ValueError("real routes contain an invalid logical expert")
        except Exception as exc:
            failure = self._failure(exc)
        previous = self.previous[binding.layer_name]
        packets = self.control.gather(
            ("routes", binding.layer_key, captured, resident_only, real_tokens if resident_only else None),
            (failure, previous, snapshot, has_prefill and real_rows > 0),
        )
        errors = [item[0] for item in packets if item[0]]
        if errors:
            raise RuntimeError("global expert routing failed: " + "; ".join(errors))
        if any(item[1] != previous for item in packets):
            raise RuntimeError("expert offload ranks disagree on the committed global residency")
        snapshots = [item[2] for item in packets]
        has_prefill = any(item[3] for item in packets)
        use_full = has_prefill or (not resident_only and not any(item.topk_ids for item in snapshots))
        if not resident_only:
            manager.has_prefill = has_prefill
        placement = None
        failure = None
        try:
            if not use_full:
                placement = binding.plan_global_expert_loads(snapshots, previous)
                use_full = not placement.fits_capacity
            if resident_only and use_full:
                raise RuntimeError("admitted MC2 batch cannot switch to owner weights mid-forward")
        except Exception as exc:
            failure = self._failure(exc)
        proposals = self.control.gather(
            ("plan", binding.layer_key), (failure, use_full, None if placement is None else placement.residency)
        )
        errors = [item[0] for item in proposals if item[0]]
        if errors or any(item[1:] != proposals[0][1:] for item in proposals):
            raise RuntimeError("global expert plans disagree or failed: " + "; ".join(errors))
        weights = None
        loads = ()
        failure = None
        try:
            if use_full:
                weights, _ = manager.full_pool.load_layer(binding)
                manager.full_pool.drain()
            else:
                loads = placement.local_loads(self.control.rank)
                binding.materialize_resident(placement.per_rank_experts[self.control.rank], loads)
                weights = binding.resident
        except Exception as exc:
            failure = self._failure(exc)
        # Idle and zero-miss ranks must participate, before any map publication.
        # Same-host workers share the monotonic clock. Timestamp after the DMA
        # fence, before the existing READY gather, excluding its collective cost.
        arrival = (monotonic_ns(), len(loads)) if self.log_transfer_wait and not use_full else None
        arrivals = self.control.check(("ready", binding.layer_key), failure, payload=arrival)
        if not use_full:
            binding.commit_resident(placement.per_rank_experts[self.control.rank])
            self.previous[binding.layer_name] = placement.residency
            binding.mapping.update_global(placement.log2phy)
            if self.wait_stats is not None and any(item.topk_ids for item in snapshots):
                self.wait_stats.record(arrivals)
                if binding is self.bindings[-1]:
                    self.wait_stats.log(binding.balance_transfers)
        return weights, real_rows, use_full

    def close(self):
        # Drain both banks before releasing any canonical source mappings.
        if self.batch_transfer is not None:
            self.batch_transfer.close()
            self.batch_transfer = None
        for binding in self.bindings:
            binding.source_provider = LocalExpertSourceProvider(binding.host_store, binding.layer_key)
            binding.host_store.prepared.clear()
        for shard in reversed(self.shards):
            shard.close()
        self.shards.clear()
        self.control.close()
