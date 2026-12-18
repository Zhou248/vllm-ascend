# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from itertools import takewhile
from typing import TYPE_CHECKING, cast

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.quantization.quant_type import QuantType

from .expert_offload_config import ExpertOffloadTopology, validate_expert_offload_layer
from .expert_offload_utils import ExpertMapBuffer, ExpertWeightView, PreparedExpertTensor, forward_scope
from .expert_weight_transfer import TorchExpertTransfer
from .global_routing import RankRoutingSnapshot, merge_rank_routes
from .global_store.owner import ExpertOwnerLayout
from .global_store.provider import ExpertSourceProvider, LocalExpertSourceProvider
from .global_store.types import ExpertByteSpan, ExpertLayerKey, NativeExpertLayout
from .lrc_policy import LRCExpertCachePolicy
from .multi_card_planner import ExpertResidency, Placement, plan_placement

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

ACL_MEMCPY_DEVICE_TO_HOST = 2
EXPERTS_PER_HOST_CHUNK = 32


class NativeExpertAdapter:
    """Run the native scheme on bounded expert chunks, preserving its physical layout."""

    tensor_names: tuple[str, ...] = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    output_names: tuple[str, ...] = tensor_names

    def __init__(self, layer, quant_scheme):
        self.quant_scheme = quant_scheme
        self.activation = layer.activation

    def load_experts(self, host_store, expert_ids, device) -> dict[str, torch.Tensor]:
        expert_indices = torch.tensor(
            [host_store.owner_layout.local_row(expert_id) for expert_id in expert_ids], dtype=torch.long, device="cpu"
        )
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            # One bounded chunk, never all layers' experts on the NPU.
            checkpoint_tensor = host_store.tensors[name].index_select(0, expert_indices).to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}

    def allocate_weights(self, host_store, num_experts, device) -> dict[str, torch.Tensor]:
        """Allocate once through the native scheme using a bounded raw prototype."""
        if not host_store.prepared:
            start = host_store.owner_layout.expert_ids.start
            return self.load_experts(host_store, range(start, start + num_experts), device)
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            prototype = host_store.prototypes[name]
            checkpoint_tensor = prototype.expand(num_experts, *prototype.shape[1:]).contiguous().to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}


class MXFPExpertAdapter(NativeExpertAdapter):
    """MXFP uses the same four field names before and after packing."""


class W4A8ExpertAdapter(NativeExpertAdapter):
    """ModelSlim loads both scale biases. Compressed tensors derive them during packing."""

    output_names = NativeExpertAdapter.tensor_names + ("w13_scale_bias", "w2_scale_bias")

    def __init__(self, layer, quant_scheme):
        super().__init__(layer, quant_scheme)
        if hasattr(layer, "w13_scale_bias") != hasattr(layer, "w2_scale_bias"):
            raise ValueError("W4A8 expert offload requires both scale biases or neither")
        if hasattr(layer, "w13_scale_bias"):
            self.tensor_names = self.output_names


class W8A8ExpertAdapter(NativeExpertAdapter):
    """Native INT8 processing reshapes offsets and derives an FP32 scale for GMM1."""

    tensor_names = NativeExpertAdapter.tensor_names + ("w13_weight_offset", "w2_weight_offset")
    output_names = tensor_names + ("w13_weight_scale_fp32",)


class HostExpertStore:
    """One fixed canonical owner shard; NPU cache changes never reassign it."""

    def __init__(self, layer, names: tuple[str, ...], *, owner_layout: ExpertOwnerLayout | None = None):
        self.names = names
        self.owner_layout = owner_layout or ExpertOwnerLayout(layer.local_num_experts)
        self.num_experts = self.owner_layout.num_owned_experts
        if layer.local_num_experts != self.num_experts:
            raise ValueError("checkpoint local_num_experts differs from the canonical owner shard")
        self.tensors: dict[str, torch.Tensor] = {}
        self.prepared: dict[str, PreparedExpertTensor] = {}
        self.prototypes: dict[str, torch.Tensor] = {}

    def copy_from_layer(self, layer, *, pin_memory: bool = True) -> None:
        tensors = {}
        for name in self.names:
            tensor = getattr(layer, name).detach()
            if tensor.device.type != "cpu" or tensor.ndim < 1 or tensor.shape[0] != self.num_experts:
                raise ValueError(f"checkpoint field {name} must contain exactly this rank's canonical CPU shard")
            # Own the CPU bytes independently of the checkpoint mmap.
            tensors[name] = tensor.pin_memory() if pin_memory else tensor.clone()
        self.tensors = tensors

    def source(self, expert_id: int, name: str) -> ExpertByteSpan:
        """Resolve a global logical expert to an exact owner-local native span."""
        return self.prepared[name].source_span(self.owner_layout.local_row(expert_id))

    def convert_to_native_layout(self, adapter, device) -> None:
        """Convert each expert once, retaining its complete physical storage on CPU.

        Only one conversion bundle is live on the NPU. Physical copies bypass
        ND interpretation of NZ padding and preserve packed scale strides.
        Native tensors must start at their storage base and have a consistent
        physical size across experts; zero-offset layout views are supported.
        Raw checkpoint tensors are retired after the complete layer succeeds.
        """
        import acl  # type: ignore[import-not-found]
        import torch_npu

        prepared: dict[str, PreparedExpertTensor] = {}
        for local_row, expert_id in enumerate(self.owner_layout.expert_ids):
            expert_weights = adapter.load_experts(self, (expert_id,), device)
            # Loading only: complete format conversion before reading its storage.
            torch.npu.current_stream(device).synchronize()
            for name, tensor in expert_weights.items():
                # Include native padding in weights and packed scale storage.
                # A shifted pointer cannot copy the complete physical allocation.
                if tensor.storage_offset() != 0:
                    raise ValueError(
                        f"expert offload requires zero-offset native tensors; {name} for expert {expert_id} "
                        f"has storage offset {tensor.storage_offset()}"
                    )
                expert_bytes = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
                if not 0 < expert_bytes <= tensor.untyped_storage().nbytes():
                    raise ValueError(f"invalid native storage size for {name} of expert {expert_id}: {expert_bytes}")
                if local_row > 0 and expert_bytes != prepared[name].expert_bytes:
                    raise ValueError(f"inconsistent native expert storage size for {name} of expert {expert_id}")
                layout = NativeExpertLayout(
                    shape=tuple(tensor.shape[1:]),
                    stride=tuple(tensor.stride()[1:]),
                    dtype=str(tensor.dtype),
                    storage_format=torch_npu.get_npu_format(tensor),
                    expert_bytes=expert_bytes,
                )
                if local_row > 0 and layout != prepared[name].layout:
                    raise ValueError(f"inconsistent native expert layout for {name} of expert {expert_id}")
                if local_row == 0:
                    # The host allocator rounds large pinned allocations up to a
                    # power of two. Splitting 288 experts into 32-expert chunks
                    # avoids reserving space for 512 experts in every GLM layer.
                    host_chunks = tuple(
                        torch.empty(
                            (min(EXPERTS_PER_HOST_CHUNK, self.num_experts - start), expert_bytes),
                            dtype=torch.uint8,
                            device="cpu",
                            pin_memory=True,
                        )
                        for start in range(0, self.num_experts, EXPERTS_PER_HOST_CHUNK)
                    )
                    prepared[name] = PreparedExpertTensor(
                        data=host_chunks[0],
                        expert_bytes=expert_bytes,
                        extra_data=host_chunks[1:],
                        layout=layout,
                    )
                # ACL reads the storage as bytes, never interpreting NZ as ND.
                chunk, row = prepared[name].source_chunk(local_row)
                error = acl.rt.memcpy(
                    chunk[row].data_ptr(),
                    expert_bytes,
                    tensor.data_ptr(),
                    expert_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                )
                if error:
                    raise RuntimeError(f"expert preparation device-to-host copy failed: ACL error {error}")
            del tensor, expert_weights
        # A single raw expert is sufficient to allocate a full pool through the
        # exact quantization scheme, including native semantic dtype metadata.
        self.prototypes = {name: tensor[:1].clone() for name, tensor in self.tensors.items()}
        self.prepared = prepared
        self.tensors.clear()


class LayerOffloadBinding:
    """Constructed with its target layer; the runner adopts it after loading."""

    def __init__(
        self,
        layer,
        quant_scheme,
        expert_offload_config,
        *,
        topology: ExpertOffloadTopology | None = None,
        ep_rank: int = 0,
        layer_key: ExpertLayerKey | None = None,
        cache_recent_window: int = 32,
        cache_ema_beta: float = 0.9,
        cache_recent_weight: float = 1.0,
        cache_ema_weight: float = 0.5,
        cache_router_weight: float = 0.3,
        cache_age_weight: float = 0.01,
        cache_stats_log_interval: int = 0,
    ) -> None:
        if not isinstance(cache_recent_window, int) or cache_recent_window < 1:
            raise ValueError("cache_recent_window must be a positive integer")
        if not math.isfinite(cache_ema_beta) or not 0.0 <= cache_ema_beta < 1.0:
            raise ValueError("cache_ema_beta must be finite and in [0, 1)")
        for name, value in (
            ("cache_recent_weight", cache_recent_weight),
            ("cache_ema_weight", cache_ema_weight),
            ("cache_router_weight", cache_router_weight),
            ("cache_age_weight", cache_age_weight),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        if not isinstance(cache_stats_log_interval, int) or cache_stats_log_interval < 0:
            raise ValueError("cache_stats_log_interval must be a non-negative integer")

        global_mode = expert_offload_config.host_storage.mode == "global_sharded"
        if global_mode and (topology is None or layer_key is None):
            raise ValueError("global_sharded binding requires an explicit topology and model/role/layer namespace")
        if not global_mode and topology is not None and topology.expert_parallel_size != 1:
            raise ValueError("local Host storage requires a single canonical owner")
        num_experts = layer.global_num_experts if global_mode else layer.local_num_experts
        validate_expert_offload_layer(
            expert_offload_config,
            num_experts,
            layer.top_k,
            topology=topology,
            num_local_experts=layer.local_num_experts,
        )
        self.owner_layout = ExpertOwnerLayout(
            num_experts, topology.expert_parallel_size if topology is not None else 1, ep_rank
        )
        if global_mode:
            native_map = layer.expert_map_manager
            if (
                native_map.ep_size != self.owner_layout.ep_size
                or native_map.ep_rank != self.owner_layout.ep_rank
                or native_map.global_num_experts != num_experts
                or native_map.local_num_experts != self.owner_layout.num_owned_experts
            ):
                raise ValueError("native checkpoint expert map differs from the canonical EP owner layout")
            if native_map.placement_strategy != "linear" or native_map.tp_size != 1:
                raise ValueError("canonical Host shards require linear placement and complete experts (expert TP=1)")
            if native_map.num_fused_shared_experts:
                raise ValueError("canonical Host shards do not include fused shared experts")
        self.layer_key = layer_key or ExpertLayerKey("worker-local", "backbone", layer.layer_name)
        if self.layer_key.layer_name != layer.layer_name:
            raise ValueError("expert source namespace must match the bound layer name")
        if layer.moe_config.is_sequence_parallel or layer.moe_config.has_bias:
            raise ValueError(
                "expert offload has no slot transfer/dispatch support for sequence-parallel or biased experts"
            )
        self.topology = topology or ExpertOffloadTopology(1, 1)
        self.layer_name = layer.layer_name
        self.num_experts = self.owner_layout.num_experts
        self.num_owned_experts = self.owner_layout.num_owned_experts
        self.num_slots = expert_offload_config.num_device_experts
        self.balance_transfers = expert_offload_config.balance_transfers
        self.log_transfer_wait = expert_offload_config.log_transfer_wait
        self.log_h2h_stats = expert_offload_config.log_h2h_stats
        self.experts_per_bank = expert_offload_config.experts_per_bank
        self.top_k = layer.top_k
        self.device = torch.device(layer.moe_config.device)
        adapter_type = {
            QuantType.W4A8: W4A8ExpertAdapter,
            QuantType.W8A8: W8A8ExpertAdapter,
        }.get(quant_scheme.quant_type, MXFPExpertAdapter)
        self.adapter = adapter_type(layer, quant_scheme)
        self.host_store = HostExpertStore(layer, self.adapter.tensor_names, owner_layout=self.owner_layout)
        self.source_provider: ExpertSourceProvider = LocalExpertSourceProvider(self.host_store, self.layer_key)
        self.slot_to_expert: tuple[int, ...]
        self.manager: ExpertOffloadManager | None = None
        self._uses_dspark_expert_pool = False
        self.resident: dict[str, torch.Tensor] = {}
        self.mapping: ExpertMapBuffer | None = None
        self.topk_ids_cpu: torch.Tensor
        self.lrc = LRCExpertCachePolicy(
            num_layers=1,
            num_experts=self.num_experts,
            cache_size=self.owner_layout.ep_size * self.num_slots,
            topk=self.top_k,
            recent_window=cache_recent_window,
            ema_beta=cache_ema_beta,
            recent_weight=cache_recent_weight,
            ema_weight=cache_ema_weight,
            router_weight=cache_router_weight,
            age_weight=cache_age_weight,
        )
        self.topk_weights_cpu: torch.Tensor | None = None
        self.observation_tokens_cpu: torch.Tensor | None = None
        self.cache_stats_log_interval = cache_stats_log_interval
        self.cache_calls = self.cache_hits = self.cache_misses = self.cache_fallbacks = 0
        self.cache_loads = self.cache_h2d_bytes = 0

    @property
    def dspark_expert_pool(self) -> DSparkExpertPool | None:
        if self._uses_dspark_expert_pool and self.manager is not None:
            return self.manager.dspark_expert_pool
        return None

    def initialize_storage(self, layer) -> None:
        self.host_store.copy_from_layer(layer, pin_memory=self.device.type == "npu")
        initial_experts = tuple(self.owner_layout.expert_ids[: self.num_slots])
        self.resident = self.adapter.load_experts(self.host_store, initial_experts, self.device)
        if self.device.type == "npu":
            torch.npu.current_stream(self.device).synchronize()
            self.host_store.convert_to_native_layout(self.adapter, self.device)
        self.mapping = ExpertMapBuffer(self.num_experts, self.device)
        # A TP shard may contain a final padding row even when G*K fits
        # globally. Reserve a whole local row, including all K route entries.
        route_capacity = self.num_slots
        if self.topology.tensor_parallel_size > 1:
            route_capacity = math.ceil(self.num_slots / self.top_k) * self.top_k
            start = self.owner_layout.ep_rank * self.num_slots
            physical = torch.arange(self.owner_layout.ep_size * self.num_slots, dtype=torch.int32, device="cpu")
            physical.sub_(start)
            physical.masked_fill_((physical < 0) | (physical >= self.num_slots), -1)
            self.mc2_expert_map = physical.to(self.device)
        self.topk_ids_cpu = torch.empty(
            route_capacity, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        self.observation_tokens_cpu = torch.empty(
            1, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        if self.lrc.router_weight:
            self.topk_weights_cpu = torch.empty(
                route_capacity, dtype=torch.float32, device="cpu", pin_memory=self.device.type == "npu"
            )
        # Preserve Parameter objects and their loader metadata.
        for name, tensor in self.resident.items():
            if hasattr(layer, name):
                getattr(layer, name).data = tensor
            else:
                # Derived scales and biases do not have a checkpoint Parameter.
                setattr(layer, name, tensor)
        self.slot_to_expert = initial_experts

    def prepare(self, layer, topk_ids, topk_weights=None, *, use_mc2=False):
        if self.owner_layout.ep_size > 1:
            if self.manager is None or self.manager.eager_coordinator is None:
                raise NotImplementedError("distributed expert dispatch requires an initialized eager coordinator")
            if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
                if not use_mc2:
                    raise RuntimeError("distributed FULL offload requires MC2 admission before capture")
                return self.prepare_tp_graph(layer, topk_ids, topk_weights)
            return self.manager.eager_coordinator.prepare(self, layer, topk_ids, topk_weights, use_mc2=use_mc2)
        # Loading attaches the manager and creates the map before any forward.
        manager = cast(ExpertOffloadManager, self.manager)
        mapping = cast(ExpertMapBuffer, self.mapping)
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            padding = get_forward_context().is_padding
            if padding is not None:
                padding = padding[: topk_ids.shape[0], None]
                # Real rows form the prefix. Reuse the first row's IDs so padding
                # needs no extra expert loads and still maps to valid slots.
                topk_ids = torch.where(padding, topk_ids[:1], topk_ids)
                topk_weights = topk_weights.masked_fill(padding, 0)
            return (
                ExpertWeightView(layer, self.resident),
                self.prepare_graph(topk_ids, topk_weights),
                topk_weights,
                manager.get_comm(self, layer.moe_config, self.num_slots),
            )
        if not manager.has_prefill:
            # Only resident selection needs routes on the CPU; prefill loads all experts.
            ids_cpu = topk_ids.detach().to(device="cpu", dtype=torch.long)
            selected_expert_ids = set(ids_cpu.reshape(-1).tolist())
            observed = None
            num_tokens = manager.num_observed_tokens
            if num_tokens:
                scores_cpu = None
                if self.lrc.router_weight:
                    if topk_weights is None:
                        raise ValueError("LRC router hotness requires topk_weights")
                    scores_cpu = topk_weights.detach().to(device="cpu", dtype=torch.float32)
                observed = self.lrc.observe(
                    0,
                    ids_cpu[:num_tokens].tolist(),
                    None if scores_cpu is None else scores_cpu[:num_tokens].tolist(),
                )
            if len(selected_expert_ids) <= self.num_slots:
                # The blocking route D2H above also fences the previous use of this host map.
                slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
                previous_residents = self.slot_to_expert
                self.load_resident(slot_to_expert, expert_loads)
                self.record_cache_stats(observed, previous_residents, len(expert_loads))
                return (
                    ExpertWeightView(layer, self.resident),
                    mapping.remap(topk_ids),
                    topk_weights,
                    manager.get_comm(self, layer.moe_config, self.num_slots),
                )
        # Prefill and decode batches exceeding resident capacity use all experts.
        full_weights, host_loads = manager.full_pool.load_layer(self)
        if not manager.has_prefill:
            self.record_cache_stats(observed, self.slot_to_expert, host_loads, full_pool=True)
        return (
            ExpertWeightView(layer, full_weights),
            topk_ids,
            topk_weights,
            manager.get_comm(self, layer.moe_config, self.num_experts),
        )

    def plan_expert_loads(self, selected_expert_ids: set[int]) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        slot_to_expert = list(self.slot_to_expert)
        missing_expert_ids = sorted(selected_expert_ids - set(slot_to_expert))
        # Keep hits and evict the coldest unneeded resident experts.
        victims = self.lrc.choose_victims(
            0, dict(enumerate(slot_to_expert)), selected_expert_ids, len(missing_expert_ids)
        )
        expert_to_slot = {expert_id: slot for slot, expert_id in enumerate(slot_to_expert)}
        replaceable_slots = [expert_to_slot[expert_id] for expert_id in victims]
        if len(missing_expert_ids) > len(replaceable_slots):
            raise ValueError("selected experts exceed resident slot capacity")
        expert_loads = tuple(zip(missing_expert_ids, replaceable_slots))
        for expert_id, slot in expert_loads:
            slot_to_expert[slot] = expert_id
        return tuple(slot_to_expert), expert_loads

    def plan_global_expert_loads(
        self, snapshots: Sequence[RankRoutingSnapshot], previous: ExpertResidency
    ) -> Placement:
        """Observe one complete global round and propose residency, without I/O.

        The caller supplies the last globally committed snapshot. Transport,
        all-rank READY, rollback/fatal handling, and publication belong to the
        distributed coordinator; prepare() requires that coordinator to be initialized.
        """
        if (
            previous.layer_key != self.layer_key
            or previous.num_experts != self.num_experts
            or previous.ep_size != self.owner_layout.ep_size
            or previous.num_slots != self.num_slots
        ):
            raise ValueError("previous global residency differs from the bound layer namespace or geometry")
        if previous.per_rank_experts[self.owner_layout.ep_rank] != self.slot_to_expert:
            raise ValueError("previous global residency differs from this rank's committed local slots")
        routes = merge_rank_routes(
            snapshots, ep_size=self.owner_layout.ep_size, num_experts=self.num_experts, top_k=self.top_k
        )
        routes.observe_lrc(self.lrc)
        # Rank all global experts with the existing bulk LRC implementation:
        # score, last-used step, then expert ID. Do not introduce an old policy
        # API or approximate per-token EMA/window semantics with route counts.
        eviction_order = self.lrc.choose_victims(
            0, dict(enumerate(range(self.num_experts))), protected=set(), count=self.num_experts
        )
        return plan_placement(
            routes.counts, previous, eviction_order=eviction_order, balance_transfers=self.balance_transfers
        )

    def record_cache_stats(self, observed, previous_residents, loads: int, *, full_pool: bool = False) -> None:
        """Count unique actual experts; full-pool calls have separate accounting."""
        if observed is None or self.cache_stats_log_interval == 0:
            return
        self.cache_calls += 1
        if full_pool:
            self.cache_fallbacks += 1
        else:
            hits = len(observed.intersection(previous_residents))
            self.cache_hits += hits
            self.cache_misses += len(observed) - hits
        self.cache_loads += loads
        self.cache_h2d_bytes += loads * sum(item.expert_bytes for item in self.host_store.prepared.values())
        if self.cache_calls % self.cache_stats_log_interval == 0:
            logger.info(
                "[EXPERT-OFFLOAD-CACHE] layer=%s policy=lrc calls=%d policy_step=%d "
                "hits=%d misses=%d fallback_calls=%d loads=%d h2d_bytes=%d",
                self.layer_name,
                self.cache_calls,
                self.lrc.layer_step(0),
                self.cache_hits,
                self.cache_misses,
                self.cache_fallbacks,
                self.cache_loads,
                self.cache_h2d_bytes,
            )

    def set_source_provider(self, provider: ExpertSourceProvider) -> None:
        """Attach validated canonical sources without changing owner or slot maps."""
        if (
            provider.layer_key != self.layer_key
            or provider.num_experts != self.num_experts
            or provider.ep_size != self.owner_layout.ep_size
        ):
            raise ValueError("expert source provider has a different namespace or canonical owner layout")
        if not self.host_store.prepared or not provider.is_prepared:
            raise ValueError("expert source providers can only be attached after native preparation")
        if set(provider.tensor_names) != set(self.host_store.prepared) or any(
            provider.field_layout(name) != item.layout for name, item in self.host_store.prepared.items()
        ):
            raise ValueError("expert source provider has incompatible native tensor layouts")
        self.source_provider = provider

    def load_resident(self, slot_to_expert, expert_loads) -> None:
        """Single-worker load and commit; distributed READY keeps these separate."""
        self.materialize_resident(slot_to_expert, expert_loads)
        self.commit_resident(slot_to_expert)

    def materialize_resident(self, slot_to_expert, expert_loads) -> None:
        """Validate and copy without publishing a local or global mapping."""
        slot_to_expert = tuple(slot_to_expert)
        if len(slot_to_expert) != self.num_slots or len(set(slot_to_expert)) != self.num_slots:
            raise ValueError("resident map must contain one distinct global expert per local slot")
        for expert_id in slot_to_expert:
            self.owner_layout.owner_of(expert_id)
        if any(
            type(slot) is not int or not 0 <= slot < self.num_slots or slot_to_expert[slot] != expert_id
            for expert_id, slot in expert_loads
        ):
            raise ValueError("resident loads must agree with the proposed global expert-to-slot map")
        changed = {
            (expert_id, slot)
            for slot, expert_id in enumerate(slot_to_expert)
            if self.slot_to_expert[slot] != expert_id
        }
        if not changed.issubset(expert_loads):
            raise ValueError("resident map changes require a load for every changed slot")
        TorchExpertTransfer.copy_experts(
            self.adapter,
            self.host_store,
            self.resident,
            expert_loads,
            self.device,
            source_provider=self.source_provider,
        )

    def commit_resident(self, slot_to_expert) -> None:
        self.slot_to_expert = tuple(slot_to_expert)
        cast(ExpertMapBuffer, self.mapping).update(self.slot_to_expert)

    def prepare_tp_graph(self, layer, topk_ids, topk_weights):
        assert self.manager is not None and self.manager.observation_tokens is not None
        rows = topk_ids.shape[0]
        offset = self.owner_layout.ep_rank * rows
        # This comparison runs on every replay. The runner's generic MC2 mask
        # can include graph padding and can be rewritten by attention updates.
        positions = torch.arange(rows, device=topk_ids.device, dtype=torch.int32) + offset
        active = positions < self.manager.observation_tokens
        padding = ~active[:, None]
        safe_ids = topk_ids.masked_fill(padding, 0)
        ids = self.prepare_graph(safe_ids, topk_weights).masked_fill(padding, 0)
        view, comm = self.mc2_view(layer, active)
        return view, ids, topk_weights.masked_fill(padding, 0), comm

    def mc2_view(self, layer, active):
        assert self.manager is not None
        count = self.owner_layout.ep_size * self.num_slots
        comm = self.manager.get_comm(self, layer.moe_config, count, use_mc2=True)
        view = ExpertWeightView(layer, self.resident)
        view.global_num_experts = count
        view.local_num_experts = self.num_slots
        view.moe_config = comm.moe_config if comm is not None else layer.moe_config
        view.ascend_expert_map = self.mc2_expert_map
        view.global_redundant_expert_num = 0
        view.ascend_mc2_mask = active
        return view, comm

    @torch.inference_mode()
    def update_graph(self, num_topk_ids) -> None:
        try:
            manager = cast(ExpertOffloadManager, self.manager)
            # Each graph supplies its own fixed length; unused tail entries are stale.
            ids_cpu = self.topk_ids_cpu[:num_topk_ids]
            if self.owner_layout.ep_size > 1:
                manager.eager_coordinator.update_graph(self, num_topk_ids)
                return
            selected_expert_ids = set(ids_cpu.tolist())
            observed = None
            assert self.observation_tokens_cpu is not None
            # This is a stream-ordered D2H snapshot, never a mutable next-batch scalar.
            num_tokens = int(self.observation_tokens_cpu[0])
            if num_tokens:
                scores_cpu = (
                    self.topk_weights_cpu[:num_topk_ids].reshape(-1, self.top_k)
                    if self.topk_weights_cpu is not None
                    else None
                )
                observed = self.lrc.observe(
                    0,
                    ids_cpu.reshape(-1, self.top_k)[:num_tokens].tolist(),
                    None if scores_cpu is None else scores_cpu[:num_tokens].tolist(),
                )
            slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
            previous_residents = self.slot_to_expert
            # Report threads have their own current device/stream state.
            torch.npu.set_device(self.device)
            with torch.npu.stream(manager.graph_load_stream):
                self.load_resident(slot_to_expert, expert_loads)
            self.record_cache_stats(observed, previous_residents, len(expert_loads))
        except Exception:
            # torch_npu reports and clears callback exceptions. Do not let the
            # graph continue with partially overwritten weights and an old map.
            logger.exception("Expert offload graph callback failed for %s; terminating worker", self.layer_name)
            os._exit(1)

    def prepare_graph(self, topk_ids, topk_weights=None):
        num_topk_ids = topk_ids.numel()
        # Convert on the device so D2H writes directly into pinned storage.
        self.topk_ids_cpu[:num_topk_ids].copy_(topk_ids.reshape(-1).to(self.topk_ids_cpu.dtype), non_blocking=True)
        assert self.observation_tokens_cpu is not None
        assert self.manager is not None
        assert self.manager.observation_tokens is not None
        if self.topk_weights_cpu is not None:
            if topk_weights is None:
                raise ValueError("LRC router hotness requires topk_weights")
            self.topk_weights_cpu[:num_topk_ids].copy_(topk_weights.reshape(-1).to(torch.float32), non_blocking=True)
        # Replay copies the metadata written for this batch on the execution stream.
        self.observation_tokens_cpu.copy_(self.manager.observation_tokens, non_blocking=True)
        torch.npu._launch_host_func(torch.npu.current_stream(self.device), self.update_graph, num_topk_ids)
        return cast(ExpertMapBuffer, self.mapping).remap(topk_ids)


class FullExpertPool:
    """Reuse two complete canonical owner-shard buffers with prefetch."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.buffers: list[dict[str, torch.Tensor]] = []
        self.owners: list[LayerOffloadBinding | None] = []
        self.bindings: list[LayerOffloadBinding] = []
        self.load_stream = None
        self.compute_stream = None
        self.inflight = False
        self.has_prefill = True
        self.graph_residency_pending = False

    def allocate(self, bindings) -> None:
        self.bindings = list(bindings)
        first_binding, *remaining_bindings = self.bindings
        expert_layout = self._expert_layout(first_binding)
        for binding in remaining_bindings:
            if self._expert_layout(binding) != expert_layout:
                raise ValueError(
                    "expert offload requires identical expert layouts for the shared full pool; "
                    f"{binding.layer_name} differs from {first_binding.layer_name}"
                )
        # Allocate in the scheme's native format, including scale strides.
        self.buffers = [
            first_binding.adapter.allocate_weights(
                first_binding.host_store, first_binding.num_owned_experts, first_binding.device
            )
            for _ in range(2)
        ]
        self.tensors = self.buffers[0]
        if first_binding.device.type == "npu":
            self.load_stream = torch.npu.Stream(device=first_binding.device)
        self.owners = [None] * len(self.buffers)

    @staticmethod
    def _expert_layout(binding):
        if binding.device.type == "npu":
            import torch_npu

        return (
            binding.owner_layout,
            binding.adapter.quant_scheme.quant_type,
            {
                name: (
                    tuple(tensor.shape[1:]),
                    tuple(tensor.stride()),
                    tensor.dtype,
                    torch_npu.get_npu_format(tensor) if binding.device.type == "npu" else None,
                    binding.host_store.prepared[name].expert_bytes if binding.host_store.prepared else None,
                )
                for name, tensor in binding.resident.items()
            },
        )

    def set_batch_phase(self, has_prefill):
        if not has_prefill:
            # Decode can replace resident bytes that a look-ahead copy still reads.
            self.drain()
        self.has_prefill = has_prefill

    def drain(self):
        if self.inflight:
            assert self.load_stream is not None
            self.load_stream.synchronize()
            self.inflight = False

    def load_layer(self, binding) -> tuple[dict[str, torch.Tensor], int]:
        """Return full weights and the host expert loads submitted for this layer."""
        if binding.device.type == "npu":
            # Join graph callbacks before reading their resident bytes and slot map.
            if binding.manager.graph_streams and self.graph_residency_pending:
                torch.npu.synchronize(binding.device)
                self.graph_residency_pending = False
            compute = torch.npu.current_stream(binding.device)
            if self.compute_stream is not None and self.compute_stream != compute:
                compute.wait_stream(self.compute_stream)
            if self.inflight:
                compute.wait_stream(self.load_stream)
            self.compute_stream = compute

        index = self.bindings.index(binding)
        slot = index % len(self.buffers)
        host_loads = self._load(binding, slot)
        following = index + 1
        if self.load_stream is not None and self.has_prefill and following < len(self.bindings):
            # Snapshot past computation before the caller submits this layer's
            # MoE. Load the next layer into the other buffer concurrently.
            if self.owners[1 - slot] is not self.bindings[following]:
                self.load_stream.wait_stream(self.compute_stream)
                self.inflight = True
                self._load(self.bindings[following], 1 - slot, stream=self.load_stream)
        return self.buffers[slot], host_loads

    def _load(self, binding, slot, *, stream=None) -> int:
        if self.owners[slot] is binding:
            return 0
        resident_ids = set(binding.slot_to_expert)
        host_loads = tuple(
            (expert_id, binding.owner_layout.local_row(expert_id))
            for expert_id in binding.owner_layout.expert_ids
            if expert_id not in resident_ids
        )
        resident_loads = tuple(
            (slot, binding.owner_layout.local_row(expert_id))
            for slot, expert_id in enumerate(binding.slot_to_expert)
            if binding.owner_layout.owns(expert_id)
        )
        # Invalidate before submission: even a partial transfer destroys the old layer.
        self.owners[slot] = None
        TorchExpertTransfer.copy_experts(
            binding.adapter,
            binding.host_store,
            self.buffers[slot],
            host_loads,
            binding.device,
            resident_weights=binding.resident,
            resident_loads=resident_loads,
            stream=stream,
            source_provider=getattr(binding, "source_provider", None),
        )
        self.owners[slot] = binding
        return len(host_loads)


class ExpertOffloadManager:
    """Own expert storage and transfers for serialized MRV2 eager/graph execution."""

    def __init__(self):
        self.bindings: dict[str, LayerOffloadBinding] = {}
        self.dspark_expert_pool: DSparkExpertPool | None = None
        self.full_pool = FullExpertPool()
        self.comm_methods = {}
        self.verify_graph_eligible = True
        self.has_prefill = True
        self.num_observed_tokens: int = 0
        self.observation_tokens: torch.Tensor | None = None
        self.graph_load_stream: torch.npu.Stream | None = None
        self.graph_streams = set()
        self.eager_coordinator = None
        self.eager_batch = None
        self.tp_size = 1
        self.tp_verify_width: int | None = None
        self.capturing_decode = False

    @property
    def has_prefill(self):
        return self.full_pool.has_prefill

    @has_prefill.setter
    def has_prefill(self, value):
        self.full_pool.set_batch_phase(value)

    @staticmethod
    def _verify_graph_eligible(batch_state, *, num_speculative_tokens: int) -> bool:
        rows = batch_state.num_scheduled_tokens
        drafts = batch_state.num_draft_tokens_np
        verify_width = num_speculative_tokens + 1
        return (
            drafts is not None
            and len(rows) == len(drafts) > 0
            and not any(batch_state.is_prefilling_np)
            and all(count == num_speculative_tokens for count in drafts)
            and all(count == verify_width for count in rows)
        )

    def prepare_batch(self, batch_state) -> None:
        # Dummy batches have no request state and use the full expert pool.
        self.has_prefill = batch_state is None or batch_state.has_prefill
        pool = self.dspark_expert_pool
        if pool is not None:
            # Both real and dummy forwards pass this hook before input staging.
            # Capture preparation may explicitly enable the pool again.
            pool.active = False
        width = self.tp_verify_width
        if pool is not None:
            width = pool.num_speculative_tokens + 1
        self.verify_graph_eligible = (
            width is None
            or batch_state is None
            or self._verify_graph_eligible(batch_state, num_speculative_tokens=width - 1)
        )

    def can_dispatch_graph(self, uniform_token_count: int | None) -> bool:
        if self.tp_size > 1:
            batch = self.eager_batch
            if batch is None or batch.has_prefill or batch.is_dummy:
                return False
            return uniform_token_count == 1 or (
                self.tp_verify_width is not None
                and uniform_token_count == self.tp_verify_width
                and self.verify_graph_eligible
            )
        return self.dspark_expert_pool is None or uniform_token_count in (None, 1) or self.verify_graph_eligible

    def dispatch_graph(
        self,
        dispatch_fn,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        # Pool graphs capture pure verification routing. Recheck the current
        # batch before selecting one, including prefill promoted to decode.
        if not self.can_dispatch_graph(uniform_token_count):
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )
        return dispatch_fn(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )

    def prepare_inputs(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare(input_batch)

    def prepare_capture(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare_capture(input_batch)

    def prepare_eager_batch(self, *, num_tokens: int, has_prefill: bool, is_dummy: bool) -> None:
        from .eager_coordinator import EagerBatchState

        self.eager_batch = EagerBatchState(num_tokens, has_prefill, is_dummy)

    def initialize_distributed(self) -> None:
        bindings = list(self.bindings.values())
        if bindings and bindings[0].owner_layout.ep_size > 1:
            from .eager_coordinator import EagerExpertCoordinator

            self.eager_coordinator = EagerExpertCoordinator.bootstrap(bindings)

    def shutdown(self) -> None:
        self.full_pool.drain()
        if self.eager_coordinator is not None:
            for binding in self.bindings.values():
                if binding.device.type == "npu":
                    torch.npu.synchronize(binding.device)
                    break
            self.eager_coordinator.close()
            self.eager_coordinator = None
        self.unsubscribe_graph_streams()
        self.dspark_expert_pool = None

    def capture_stream(self, _desc):
        # Use the actual NPU stream rather than torch_cuda_wrapper's CUDA cache.
        stream = torch.npu.current_stream(self.device)
        if stream not in self.graph_streams:
            torch.npu._subscribe_report(stream)
            self.graph_streams.add(stream)
        return stream

    def unsubscribe_graph_streams(self) -> None:
        torch.npu.synchronize()
        for stream in self.graph_streams:
            torch.npu._unsubscribe_report(stream)
        self.graph_streams.clear()

    def _fits_mc2(self, tokens: int | None) -> bool:
        from vllm_ascend.ascend_forward_context import get_standard_mc2_capacity

        capacity = get_standard_mc2_capacity(self.tp_size)
        return (
            self.tp_size > 1
            and tokens is not None
            and capacity is not None
            and 0 < tokens <= capacity
            and bool(self.bindings)
            and all(tokens * b.top_k <= self.tp_size * b.num_slots for b in self.bindings.values())
        )

    def use_mc2(self, num_tokens: int | None) -> bool:
        if self.tp_size == 1:
            return False
        if self.capturing_decode:
            return self._fits_mc2(num_tokens)
        batch = self.eager_batch
        if batch is None or batch.has_prefill or batch.is_dummy or num_tokens is None:
            return False
        return self._fits_mc2(max(batch.num_tokens, num_tokens))

    def _supports_graph_descriptor(self, desc) -> bool:
        """Bound distinct routes by the padded size, including dummy/padding rows."""
        if self.tp_size > 1:
            width = desc.uniform_token_count
            return (
                width is not None
                and width in (1, self.tp_verify_width)
                and desc.num_tokens % width == 0
                and self._fits_mc2(desc.num_tokens)
            )
        return (
            bool(self.bindings)
            and desc.uniform_token_count is not None
            and desc.uniform_token_count > 0
            and desc.num_tokens % desc.uniform_token_count == 0
            and all(0 < desc.num_tokens * binding.top_k <= binding.num_slots for binding in self.bindings.values())
        )

    def prepare_graph_capture(self, graph_manager, needs_capture) -> None:
        if self.dspark_expert_pool is not None or self.tp_size > 1:
            dispatch_fn = graph_manager.dispatch
            # Keep the policy local to this target graph manager. Repeated
            # initialization must not add another check to every dispatch.
            if not isinstance(dispatch_fn, partial) or dispatch_fn.func != self.dispatch_graph:
                graph_manager.dispatch = partial(self.dispatch_graph, dispatch_fn)
        # Capture and dispatch must use the same padded descriptor capacity.
        graph_manager._capture_descs = {
            mode: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for mode, descs in graph_manager._capture_descs.items()
        }
        graph_manager._candidates = {
            key: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for key, descs in graph_manager._candidates.items()
        }
        # Main also dispatches uniform decode through a request-indexed table.
        # Capacity excludes a suffix; keep the surviving indices unchanged.
        if hasattr(graph_manager, "_decode_descs"):
            graph_manager._decode_descs = {
                key: list(takewhile(self._supports_graph_descriptor, descs))
                for key, descs in graph_manager._decode_descs.items()
            }
        if self.tp_size > 1:
            # Upstream needs_capture checks the number of keys, not the lists.
            graph_manager._capture_descs = {k: v for k, v in graph_manager._capture_descs.items() if v}
        if needs_capture():
            self.device = graph_manager.device
            self.graph_load_stream = torch.npu.Stream(device=graph_manager.device)
            graph_manager._capture_stream = self.capture_stream
            graph_manager.capture = partial(self.capture, graph_manager.capture)
            graph_manager.run_fullgraph = partial(self.run_fullgraph, graph_manager.run_fullgraph)

    def run_fullgraph(self, replay_fn, *args, **kwargs):
        # A prompt tail can replay a decode graph even when has_prefill is True.
        self.full_pool.drain()
        self.full_pool.graph_residency_pending = True
        return replay_fn(*args, **kwargs)

    def capture(self, capture_fn, *args, **kwargs):
        self.prepare_cache_observation(0, has_prefill=False)
        self.full_pool.graph_residency_pending = True
        if self.tp_size == 1:
            return capture_fn(*args, **kwargs)
        # Upstream warms up and captures with runtime mode NONE. Both need
        # the resident MC2 path and neither may observe a previous real batch.
        previous = self.eager_batch
        self.prepare_eager_batch(num_tokens=0, has_prefill=False, is_dummy=True)
        self.capturing_decode = True
        try:
            with forward_scope(self):
                return capture_fn(*args, **kwargs)
        finally:
            self.capturing_decode = False
            self.eager_batch = previous

    def prepare_cache_observation(self, num_observed_tokens: int, *, has_prefill: bool) -> None:
        self.has_prefill = has_prefill
        self.num_observed_tokens = num_observed_tokens
        if self.observation_tokens is not None:
            # Device fill is stream ordered and does not reuse asynchronous host inputs.
            self.observation_tokens.fill_(num_observed_tokens)

    def initialize(self, model) -> None:
        self.bindings = {
            binding.layer_name: binding
            for layer in model.modules()
            if (binding := getattr(layer, "_expert_offload_binding", None)) is not None
        }
        if not self.bindings:
            raise ValueError("expert offload is enabled but found no layers with expert offload bindings")
        for binding in self.bindings.values():
            binding.manager = self
        self.full_pool.allocate(self.bindings.values())
        first = next(iter(self.bindings.values()))
        self.tp_size = first.topology.tensor_parallel_size
        device = first.device
        self.observation_tokens = torch.zeros(1, dtype=torch.int32, device=device)

    def initialize_dspark_expert_pool(self, runner: NPUModelRunner) -> None:
        """Allocate one optional pool inside the offload loading-memory window."""
        self.dspark_expert_pool = None
        for binding in self.bindings.values():
            binding._uses_dspark_expert_pool = False
        offload_config = runner.ascend_config.expert_offload_config
        protected_positions = offload_config.protected_positions
        suffix_experts = offload_config.suffix_experts
        if protected_positions is None and suffix_experts is None:
            return

        # Import only for enabled pools; router compatibility imports MoE code.
        from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool, supports_router

        layers = [
            layer
            for layer in runner.model.modules()
            if getattr(layer, "_expert_offload_binding", None) is not None and supports_router(layer)
        ]
        if not layers:
            raise ValueError("dspark_expert_pool found no supported target routed expert layer")
        assert protected_positions is not None and suffix_experts is not None
        assert runner.speculative_config is not None and runner.speculative_config.num_speculative_tokens is not None
        assert offload_config.num_device_experts is not None
        self.dspark_expert_pool = DSparkExpertPool(
            runner.device,
            runner.max_num_tokens,
            protected_positions,
            suffix_experts,
            num_speculative_tokens=runner.speculative_config.num_speculative_tokens,
            num_device_experts=offload_config.num_device_experts,
        )
        for layer in layers:
            binding = layer._expert_offload_binding
            binding._uses_dspark_expert_pool = True
            layer.router._expert_pool_binding = binding

    def get_comm(self, binding, moe_config, num_physical_experts, *, use_mc2=False):
        # Lazy import avoids an initialization cycle with quantization and routed experts.
        from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, AlltoAllCommImpl, MC2CommImpl

        comm_key = (binding.layer_name, num_physical_experts, use_mc2)
        if comm_key not in self.comm_methods:
            execution_moe_config = replace(
                moe_config,
                num_experts=num_physical_experts,
                num_local_experts=num_physical_experts // binding.owner_layout.ep_size,
            )
            comm_class = AlltoAllCommImpl if binding.owner_layout.ep_size > 1 else AllGatherCommImpl
            if use_mc2:
                comm_class = MC2CommImpl
            comm = comm_class(execution_moe_config)
            if use_mc2:
                # Uniform TP shards use x_active_mask in both dispatch and combine.
                comm.token_dispatcher.global_bs = 0
            self.comm_methods[comm_key] = comm
        return self.comm_methods[comm_key]


def initialize_expert_offload(runner: NPUModelRunner) -> None:
    """Attach the manager and account for the shared pool after native loading."""
    expert_offload_manager = ExpertOffloadManager()
    memory_allocated_before = torch.npu.memory_allocated(runner.device)
    expert_offload_manager.initialize(runner.model)
    if expert_offload_manager.tp_size > 1:
        # Global TP validation permits only fixed-width DSpark. Only the
        # target verifies the anchor plus K drafts. Draft experts stay native.
        spec = runner.speculative_config
        if spec is not None:
            expert_offload_manager.tp_verify_width = spec.num_speculative_tokens + 1
        # MC2 reads the current vLLM config in its dispatcher constructor.
        # Build before warmup, outside graph capture and the first eager step.
        from vllm.config import set_current_vllm_config

        with set_current_vllm_config(runner.vllm_config):
            for layer in runner.model.modules():
                binding = getattr(layer, "_expert_offload_binding", None)
                if binding is not None:
                    count = binding.owner_layout.ep_size * binding.num_slots
                    expert_offload_manager.get_comm(binding, layer.moe_config, count, use_mc2=True)
    expert_offload_manager.initialize_distributed()
    expert_offload_manager.initialize_dspark_expert_pool(runner)
    runner.model._expert_offload_manager = expert_offload_manager
    # The shared pool is allocated after the parent's loading profiler.
    runner.model_memory_usage += torch.npu.memory_allocated(runner.device) - memory_allocated_before
