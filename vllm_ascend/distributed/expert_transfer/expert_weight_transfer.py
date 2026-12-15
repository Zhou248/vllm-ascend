# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ctypes

import torch

from .global_store.provider import ExpertSourceProvider, LocalExpertSourceProvider

ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_DEVICE = 3


class TorchExpertTransfer:
    """Copy native sources to independent resident slots, fencing publication.

    Callers retain providers and allocations until an asynchronous stream drains.
    Bindings and owner pools own those references throughout their transfers.
    """

    @staticmethod
    def copy_experts(
        adapter,
        host_store,
        destination_weights,
        expert_loads,
        device,
        *,
        source_provider: ExpertSourceProvider | None = None,
        resident_weights=None,
        resident_loads=(),
        stream=None,
    ) -> None:
        if not expert_loads and not resident_loads:
            return
        if resident_loads and resident_weights is None:
            raise ValueError("resident weights are required for device-to-device expert copies")
        provider = source_provider or LocalExpertSourceProvider(host_store)
        is_npu = torch.device(device).type == "npu"
        if is_npu:
            # Keep ACL optional for disabled offload and CPU-only tests.
            import acl  # type: ignore[import-not-found]

            staging = getattr(provider, "staging", None)
            copy_parameters = TorchExpertTransfer._copy_parameters(
                provider,
                destination_weights,
                expert_loads,
                resident_weights,
                resident_loads,
                require_pinned=staging is None,
            )
            if staging is not None and (
                staging.device.type != "cpu"
                or staging.dtype != torch.uint8
                or not staging.is_contiguous()
                or not staging.is_pinned()
                or not staging.numel()
            ):
                raise ValueError("shared expert H2D requires an owned contiguous pinned uint8 staging buffer")
            batch_transfer = getattr(provider, "batch_transfer", None)
            if batch_transfer is not None:
                batch_transfer.copy(copy_parameters, stream if stream is not None else torch.npu.current_stream(device))
                return
            synchronize = stream is None
            stream = stream if stream is not None else torch.npu.current_stream(device)
            try:
                for dst_ptr, src_ptr, expert_bytes, direction in copy_parameters:
                    if staging is not None and direction == ACL_MEMCPY_HOST_TO_DEVICE:
                        # Complete each DMA before reusing this single bounded row.
                        # Copies remain raw physical bytes, including NZ padding.
                        for offset in range(0, expert_bytes, staging.numel()):
                            size = min(staging.numel(), expert_bytes - offset)
                            ctypes.memmove(staging.data_ptr(), src_ptr + offset, size)
                            error = acl.rt.memcpy_async(
                                dst_ptr + offset, size, staging.data_ptr(), size, direction, stream.npu_stream
                            )
                            if error:
                                raise RuntimeError(f"asynchronous staged expert copy failed: ACL error {error}")
                            stream.synchronize()
                        continue
                    error = acl.rt.memcpy_async(
                        dst_ptr, expert_bytes, src_ptr, expert_bytes, direction, stream.npu_stream
                    )
                    if error:
                        kind = "host" if direction == ACL_MEMCPY_HOST_TO_DEVICE else "device"
                        raise RuntimeError(f"asynchronous expert {kind} copy failed: ACL error {error}")
            except BaseException:
                # A failed partial batch must be drained before the pool can be reused.
                stream.synchronize()
                raise
            if synchronize:
                stream.synchronize()
            return

        if provider.is_prepared:
            # CPU contract tests also preserve physical padding and packed scales.
            TorchExpertTransfer._copy_parameters(
                provider, destination_weights, expert_loads, resident_weights, resident_loads
            )
            TorchExpertTransfer._copy_cpu_native(
                provider, destination_weights, expert_loads, resident_weights, resident_loads
            )
            return
        # Before native preparation, reuse the exact scheme on owner-local raw rows.
        for expert_id, slot in expert_loads:
            expert_weights = adapter.load_experts(host_store, (expert_id,), device)
            for name, tensor in expert_weights.items():
                destination_weights[name][slot].copy_(tensor[0])
        if resident_loads:
            for source_slot, destination_slot in resident_loads:
                for name, tensor in resident_weights.items():
                    destination_weights[name][destination_slot].copy_(tensor[source_slot])

    @staticmethod
    def _slot_pointer(tensor, slot, expert_bytes):
        if type(slot) is not int or not 0 <= slot < tensor.shape[0]:
            raise ValueError("expert copy slot is outside the tensor's physical expert rows")
        if tensor.storage_offset() != 0:
            raise ValueError("expert copies require zero-offset destination and resident native tensors")
        if tensor.shape[0] * expert_bytes > tensor.untyped_storage().nbytes():
            raise ValueError("expert copy exceeds the tensor's native physical storage")
        return tensor.untyped_storage().data_ptr() + slot * expert_bytes

    @staticmethod
    def _copy_parameters(
        provider, destination_weights, expert_loads, resident_weights, resident_loads, *, require_pinned=False
    ):
        if not provider.is_prepared or set(provider.tensor_names) != set(destination_weights):
            raise ValueError("expert copy requires a complete prepared native tensor bundle")
        destination_slots = [slot for _, slot in (*expert_loads, *resident_loads)]
        if len(set(destination_slots)) != len(destination_slots):
            raise ValueError("expert copy plan writes the same destination slot more than once")
        if resident_loads and set(resident_weights) != set(destination_weights):
            raise ValueError("resident and destination native tensor bundles differ")

        parameters: list[tuple[int, int, int, int]] = []
        for name, tensor in destination_weights.items():
            expert_bytes = provider.field_layout(name).expert_bytes
            copies = []
            for expert_id, slot in expert_loads:
                span = provider.source(expert_id, name)
                if span.nbytes != expert_bytes:
                    raise ValueError("canonical expert source byte count differs from its field layout")
                if require_pinned and not span.allocation.is_pinned():
                    raise ValueError("asynchronous expert H2D requires pinned canonical or staged Host bytes")
                copies.append((slot, span.data_ptr, ACL_MEMCPY_HOST_TO_DEVICE, span.allocation))
            if resident_loads:
                resident = resident_weights[name]
                copies.extend(
                    (
                        dst,
                        TorchExpertTransfer._slot_pointer(resident, src, expert_bytes),
                        ACL_MEMCPY_DEVICE_TO_DEVICE,
                        resident,
                    )
                    for src, dst in resident_loads
                )
            previous_source = None
            for slot, source, direction, allocation in copies:
                destination_ptr = TorchExpertTransfer._slot_pointer(tensor, slot, expert_bytes)
                # Merge only adjacent rows within one source allocation and field.
                if (
                    allocation is previous_source
                    and parameters[-1][0] + parameters[-1][2] == destination_ptr
                    and parameters[-1][1] + parameters[-1][2] == source
                    and parameters[-1][3] == direction
                ):
                    dst, src, size, _ = parameters[-1]
                    parameters[-1] = (dst, src, size + expert_bytes, direction)
                else:
                    parameters.append((destination_ptr, source, expert_bytes, direction))
                previous_source = allocation
        return parameters

    @staticmethod
    def _cpu_storage_bytes(tensor):
        return torch.empty(0, dtype=torch.uint8, device="cpu").set_(
            tensor.untyped_storage(), 0, (tensor.untyped_storage().nbytes(),), (1,)
        )

    @staticmethod
    def _copy_cpu_native(provider, destination_weights, expert_loads, resident_weights, resident_loads):
        for name, tensor in destination_weights.items():
            expert_bytes = provider.field_layout(name).expert_bytes
            destination = TorchExpertTransfer._cpu_storage_bytes(tensor)
            for expert_id, slot in expert_loads:
                destination.narrow(0, slot * expert_bytes, expert_bytes).copy_(
                    provider.source(expert_id, name).byte_view
                )
            if resident_loads:
                resident = TorchExpertTransfer._cpu_storage_bytes(resident_weights[name])
                for source_slot, destination_slot in resident_loads:
                    destination.narrow(0, destination_slot * expert_bytes, expert_bytes).copy_(
                        resident.narrow(0, source_slot * expert_bytes, expert_bytes)
                    )
