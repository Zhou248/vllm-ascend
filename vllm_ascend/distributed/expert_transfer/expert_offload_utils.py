# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from .global_store.types import ExpertByteSpan, NativeExpertLayout

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


# Upstream creates ForwardContext inside execute_model. Scope the target manager
# to that call (or capture, including warmup), never to the lifetime of a job.
_ACTIVE_MANAGER: ContextVar[ExpertOffloadManager | None] = ContextVar("expert_offload_manager", default=None)


@contextmanager
def forward_scope(manager: ExpertOffloadManager | None):
    token = _ACTIVE_MANAGER.set(manager)
    try:
        yield
    finally:
        _ACTIVE_MANAGER.reset(token)


def use_mc2(num_tokens: int | None) -> bool:
    manager = _ACTIVE_MANAGER.get()
    return manager is not None and manager.use_mc2(num_tokens)


class ExpertMapBuffer:
    """Reuse host/device maps; serialized executions own their contents."""

    def __init__(self, num_experts: int, device: torch.device):
        self.host_map = torch.zeros(num_experts, dtype=torch.long, device="cpu", pin_memory=device.type == "npu")
        # Keep a zero-copy CPU view so updates create no temporary mapping tensors.
        self._host_array = self.host_map.numpy()
        self.device_map = torch.empty(num_experts, dtype=torch.long, device=device)

    def update(self, slot_to_expert: tuple[int, ...]) -> None:
        self._host_array.fill(-1)
        for slot, expert_id in enumerate(slot_to_expert):
            self._host_array[expert_id] = slot

    def update_global(self, log2phy: tuple[int, ...]) -> None:
        if len(log2phy) != self.host_map.numel():
            raise ValueError("global logical map has the wrong expert vocabulary")
        self._host_array[:] = log2phy

    def remap(self, topk_ids: torch.Tensor) -> torch.Tensor:
        self.device_map.copy_(self.host_map, non_blocking=True)
        return self.device_map[topk_ids.long()].to(topk_ids.dtype)


@dataclass(frozen=True)
class PreparedExpertTensor:
    """Pinned physical bytes plus the native tensor layout they encode."""

    data: torch.Tensor
    expert_bytes: int
    extra_data: tuple[torch.Tensor, ...] = ()
    layout: NativeExpertLayout | None = None

    def __post_init__(self) -> None:
        if type(self.expert_bytes) is not int or self.expert_bytes <= 0:
            raise ValueError("prepared expert_bytes must be a positive integer")
        if self.layout is not None and self.layout.expert_bytes != self.expert_bytes:
            raise ValueError("prepared expert byte count differs from its native layout")
        chunks = (self.data, *self.extra_data)
        for index, chunk in enumerate(chunks):
            if (
                chunk.ndim != 2
                or chunk.shape[0] < 1
                or chunk.shape[1] != self.expert_bytes
                or chunk.shape[0] > self.data.shape[0]
                or (index < len(chunks) - 1 and chunk.shape[0] != self.data.shape[0])
            ):
                raise ValueError("prepared expert chunks must contain uniform byte rows, with only a shorter tail")
            ExpertByteSpan(chunk, 0, chunk.numel())

    @property
    def num_experts(self) -> int:
        return sum(chunk.shape[0] for chunk in (self.data, *self.extra_data))

    def source_chunk(self, expert_id: int) -> tuple[torch.Tensor, int]:
        # expert_id here is an owner-local row. Global IDs are resolved by the store.
        if type(expert_id) is not int or not 0 <= expert_id < self.num_experts:
            raise ValueError("prepared expert row is outside the canonical shard")
        chunk_id, row = divmod(expert_id, self.data.shape[0])
        chunk = self.data if chunk_id == 0 else self.extra_data[chunk_id - 1]
        return chunk, row

    def source_span(self, local_row: int) -> ExpertByteSpan:
        chunk, row = self.source_chunk(local_row)
        return ExpertByteSpan(chunk, row * self.expert_bytes, self.expert_bytes)


class ExpertWeightView:
    """Pass one consistent weight bundle to both GEMMs without rebinding Parameters."""

    def __init__(self, layer, tensors: dict[str, torch.Tensor]):
        self._layer = layer
        self.__dict__.update(tensors)
        self.ascend_expert_map = None

    def __getattr__(self, name):
        return getattr(self._layer, name)


@contextmanager
def expert_offload_weights(layer, ascend_config):
    """Keep native expert creation on CPU, then attach target-only offload."""
    expert_offload_config = getattr(ascend_config, "expert_offload_config", None)
    if expert_offload_config is None or not expert_offload_config.enabled:
        yield
        return

    from vllm.compilation import backends

    if backends.model_tag != "backbone":
        yield
        return

    with torch.device("cpu"):
        yield

    from .expert_offload_manager import LayerOffloadBinding
    from .expert_offload_method import ExpertOffloadMoEMethod

    layer.quant_method = ExpertOffloadMoEMethod(layer.quant_method, layer.moe_config, expert_offload_config)
    binding_options = {}
    if expert_offload_config.host_storage.mode == "global_sharded":
        from vllm.config import get_current_vllm_config
        from vllm.distributed import get_ep_group

        from .expert_offload_config import resolve_expert_offload_topology
        from .global_store.types import ExpertLayerKey

        config = get_current_vllm_config()
        binding_options = {
            "topology": resolve_expert_offload_topology(expert_offload_config, config.parallel_config),
            "ep_rank": get_ep_group().rank_in_group,
            "layer_key": ExpertLayerKey(str(config.model_config.model), "backbone", layer.layer_name),
        }
    layer._expert_offload_binding = LayerOffloadBinding(
        layer, layer.quant_method.quant_method, expert_offload_config, **binding_options
    )


def get_manager(model: torch.nn.Module | None) -> ExpertOffloadManager | None:
    return cast("ExpertOffloadManager | None", getattr(model, "_expert_offload_manager", None))


def packing_thread_ids(runner: NPUModelRunner) -> tuple[int, ...]:
    """Only the active global-sharded NPU coordinator owns a staging pool."""
    manager = get_manager(getattr(runner, "model", None))
    coordinator = manager.eager_coordinator if manager is not None else None
    transfer = coordinator.batch_transfer if coordinator is not None else None
    return transfer.thread_ids if transfer is not None else ()


def validate_loading(runner: NPUModelRunner, load_dummy_weights: bool) -> None:
    expert_offload_config = getattr(getattr(runner, "ascend_config", None), "expert_offload_config", None)
    if load_dummy_weights and expert_offload_config is not None and expert_offload_config.enabled:
        raise ValueError("expert offload requires checkpoint shard tracking; dummy checkpoint loading is unsupported")


def initialize(runner: NPUModelRunner) -> None:
    """Initialize enabled offload after native warmup joins, before dumper setup."""
    expert_offload_config = getattr(getattr(runner, "ascend_config", None), "expert_offload_config", None)
    if expert_offload_config is None or not expert_offload_config.enabled:
        return

    from .expert_offload_manager import initialize_expert_offload

    initialize_expert_offload(runner)


def prepare_batch(runner: NPUModelRunner, batch_state) -> None:
    expert_offload_manager = get_manager(getattr(runner, "model", None))
    if expert_offload_manager is not None:
        expert_offload_manager.prepare_batch(batch_state)
        # Dummy/profile forwards must not become routing history.
        has_prefill = batch_state is None or batch_state.has_prefill
        is_dummy = runner.model_state.kvpp_is_dummy_run
        num_tokens = getattr(batch_state, "num_tokens", 0) if not has_prefill and not is_dummy else 0
        expert_offload_manager.prepare_cache_observation(num_tokens, has_prefill=has_prefill)
        expert_offload_manager.prepare_eager_batch(
            num_tokens=int(getattr(batch_state, "num_tokens", 0)),
            has_prefill=bool(getattr(batch_state, "has_prefill", False)),
            is_dummy=is_dummy or batch_state is None,
        )


def requires_dp_sync(ascend_config) -> bool:
    config = getattr(ascend_config, "expert_offload_config", None)
    return bool(config is not None and config.enabled and config.host_storage.mode == "global_sharded")


def prepare_inputs(model: torch.nn.Module | None, input_batch) -> None:
    if (manager := get_manager(model)) is not None:
        manager.prepare_inputs(input_batch)


def prepare_capture(model: torch.nn.Module | None, input_batch) -> None:
    if (manager := get_manager(model)) is not None:
        manager.prepare_capture(input_batch)


def prepare_graph_capture(graph_manager: ModelAclGraphManager, needs_capture: Callable[[], bool]) -> None:
    expert_offload_manager = get_manager(getattr(graph_manager.model_runner, "model", None))
    if expert_offload_manager is not None:
        expert_offload_manager.prepare_graph_capture(graph_manager, needs_capture)


def shutdown(runner: NPUModelRunner) -> None:
    expert_offload_manager = get_manager(getattr(runner, "model", None))
    if expert_offload_manager is not None:
        expert_offload_manager.shutdown()
        del runner.model._expert_offload_manager
