# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

"""Token chunking helpers for the routed MoE FFN stage."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEFusedExpertsInput
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput


def balanced_chunk_ranges(num_tokens: int, num_chunks: int) -> Iterator[tuple[int, int]]:
    """Yield ordered contiguous ranges whose sizes differ by at most one."""
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
    if num_chunks <= 0:
        raise ValueError(f"num_chunks must be positive, got {num_chunks}")
    if num_tokens == 0:
        return
    if num_chunks > num_tokens:
        raise ValueError(f"num_chunks ({num_chunks}) cannot exceed num_tokens ({num_tokens})")

    base_size, larger_chunks = divmod(num_tokens, num_chunks)
    start = 0
    for chunk_idx in range(num_chunks):
        chunk_size = base_size + int(chunk_idx < larger_chunks)
        end = start + chunk_size
        yield start, end
        start = end


def fixed_chunk_ranges(num_tokens: int, chunk_size: int) -> Iterator[tuple[int, int]]:
    """Yield ordered ranges with at most ``chunk_size`` tokens each."""
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    for start in range(0, num_tokens, chunk_size):
        yield start, min(start + chunk_size, num_tokens)


def chunk_group_list(
    group_list: torch.Tensor,
    group_list_type: int,
    start: int,
    end: int,
) -> torch.Tensor:
    """Build grouped-matmul metadata for a contiguous expert-sorted slice.

    ``group_list_type == 1`` stores per-expert token counts and type ``0``
    stores cumulative end offsets. A chunk is allowed to split an expert; the
    overlap calculation keeps that expert's rows assigned to the same weight.
    """
    if group_list_type not in (0, 1):
        raise ValueError(f"MoE FFN chunking supports group_list_type 0 or 1, got {group_list_type}")
    if start < 0 or end < start:
        raise ValueError(f"invalid chunk range [{start}, {end})")
    if group_list.numel() == 0:
        return group_list.clone()

    if group_list_type == 0:
        counts = torch.cat((group_list[:1], group_list[1:] - group_list[:-1]))
    else:
        counts = group_list

    expert_ends = counts.cumsum(dim=0)
    expert_starts = expert_ends - counts
    overlap = expert_ends.clamp(max=end) - expert_starts.clamp(min=start)
    chunk_counts = overlap.clamp_(min=0, max=end - start)
    if group_list_type == 0:
        return chunk_counts.cumsum(dim=0, dtype=group_list.dtype)
    return chunk_counts.to(group_list.dtype)


def _slice_token_metadata(
    value: torch.Tensor | None,
    *,
    start: int,
    end: int,
) -> torch.Tensor | None:
    if value is None:
        return None
    return value[start:end]


def supports_moe_ffn_chunking(mlp_compute_input: MoEMlpComputeInput) -> bool:
    """Whether the typed MLP payload can be sliced without changing semantics."""
    hidden_states = mlp_compute_input.hidden_states
    if hidden_states.ndim != 2 or mlp_compute_input.group_list_type not in (0, 1):
        return False
    if mlp_compute_input.lora_context is not None:
        return False

    num_tokens = hidden_states.shape[0]
    return all(
        value is None or (value.ndim > 0 and value.shape[0] == num_tokens)
        for value in (mlp_compute_input.dynamic_scale, mlp_compute_input.topk_scales)
    )


def run_moe_ffn_in_token_chunks(
    mlp_compute_input: MoEMlpComputeInput,
    *,
    num_chunks: int | None = None,
    chunk_size: int | None = None,
    apply_mlp: Callable[[MoEMlpComputeInput], tuple[torch.Tensor, object | None]],
) -> tuple[torch.Tensor, object | None]:
    """Run only the expert MLP in chunks, leaving dispatch/combine untouched.

    When the MLP produces an output with the same shape and dtype as the input
    (the common BF16 dispatch path), each chunk is written back into the input
    buffer directly so no extra ``[N, H]`` staging tensor lives across the
    loop. When the output dtype differs (e.g. int8/fp8 activations in, BF16
    out) a fresh ``[N, ...]`` buffer is allocated on the first iteration.
    """
    if (num_chunks is None) == (chunk_size is None):
        raise ValueError("exactly one of num_chunks or chunk_size must be set")
    if num_chunks is not None and num_chunks <= 0:
        raise ValueError(f"num_chunks must be positive, got {num_chunks}")
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    hidden_states = mlp_compute_input.hidden_states
    num_tokens = hidden_states.shape[0]
    if num_tokens == 0 or num_chunks == 1 or (chunk_size is not None and num_tokens <= chunk_size):
        return apply_mlp(mlp_compute_input)
    if not supports_moe_ffn_chunking(mlp_compute_input):
        raise ValueError("MoE MLP input contains metadata that cannot be safely chunked")

    if num_chunks is not None and num_chunks > num_tokens:
        raise ValueError(f"num_chunks ({num_chunks}) cannot exceed num_tokens ({num_tokens})")

    if num_chunks is not None:
        ranges = balanced_chunk_ranges(num_tokens, num_chunks)
    else:
        assert chunk_size is not None
        ranges = fixed_chunk_ranges(num_tokens, chunk_size)

    before_gmm2_event: object | None = None
    output: torch.Tensor | None = None

    for start, end in ranges:
        chunk_view = hidden_states[start:end]
        chunk_input = replace(
            mlp_compute_input,
            hidden_states=chunk_view,
            group_list=chunk_group_list(
                mlp_compute_input.group_list,
                mlp_compute_input.group_list_type,
                start,
                end,
            ),
            dynamic_scale=_slice_token_metadata(mlp_compute_input.dynamic_scale, start=start, end=end),
            topk_scales=_slice_token_metadata(mlp_compute_input.topk_scales, start=start, end=end),
        )
        del chunk_view

        chunk_output, before_gmm2_event = apply_mlp(chunk_input)
        del chunk_input

        if output is None:
            same_layout = (
                chunk_output.dtype == hidden_states.dtype
                and chunk_output.shape[1:] == hidden_states.shape[1:]
                and hidden_states.is_contiguous()
            )
            if same_layout:
                # BF16-in / BF16-out: alias input as output. No extra buffer.
                output = hidden_states
            else:
                # Quantized-dispatch fallback: input dtype (e.g. int8)
                # differs from output dtype (e.g. bfloat16). Allocate a new
                # output buffer and keep the input alive until every chunk has
                # consumed its source slice.
                output = chunk_output.new_empty((num_tokens, *chunk_output.shape[1:]))
        output[start:end].copy_(chunk_output)
        del chunk_output

    assert output is not None
    if output is not hidden_states:
        # Mirror the quantized v0.34 MLP's dispose_tensor contract only
        # after every source view has been consumed.
        hidden_states.set_(hidden_states.new_empty(0))
    return output, before_gmm2_event


def aligned_chunk_count(num_tokens: int, size: int, supported: bool, group) -> int:
    """Agree before dispatch, including idle EP ranks. No rank-local cache."""
    count = (num_tokens + size - 1) // size
    if group is not None and group.world_size > 1:
        # A single reduction covers unequal token counts and per-rank opt-outs.
        limits = torch.tensor([count, -num_tokens if supported else 0], dtype=torch.int64, device="cpu")
        torch.distributed.all_reduce(limits, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group)
        return max(1, min(int(limits[0]), -int(limits[1])))
    return max(1, count) if supported else 1


def can_slice_routing(data: MoEFusedExpertsInput) -> bool:
    n = data.hidden_states.shape[0]
    fields = (data.topk_ids, data.topk_weights, data.routing.pertoken_scale, data.routing.mc2_mask)
    return (
        data.hidden_states.ndim == 2
        and data.lora_context is None
        and all(value is None or (value.ndim > 0 and value.shape[0] == n) for value in fields)
    )


def slice_fused_experts_input_along_tokens(
    fused_experts_input: MoEFusedExpertsInput,
    start: int,
    end: int,
) -> MoEFusedExpertsInput:
    """Return a shallow copy that only spans tokens ``[start:end]``.

    Slices the per-token fields (``hidden_states``, ``topk_ids``,
    ``topk_weights``) along dim 0 and the routing side-inputs that live at the
    same granularity (``mc2_mask``, ``pertoken_scale``). Static topology fields
    (``weights``, ``quant``, ``routing.expert_map``, ``routing.log2phy``,
    ``routing.global_redundant_expert_num``, ``routing.apply_router_weight_on_input``)
    are shared with the original.

    This helper is used by the end-to-end FFN chunk path where dispatch, MLP
    and combine all run on a chunk of the raw token batch (rather than only
    the MLP running chunked on already-dispatched tokens).
    """
    routing = fused_experts_input.routing
    sliced_routing = replace(
        routing,
        mc2_mask=(routing.mc2_mask[start:end] if routing.mc2_mask is not None else None),
        pertoken_scale=(routing.pertoken_scale[start:end] if routing.pertoken_scale is not None else None),
    )
    return replace(
        fused_experts_input,
        hidden_states=fused_experts_input.hidden_states[start:end],
        topk_ids=fused_experts_input.topk_ids[start:end],
        topk_weights=fused_experts_input.topk_weights[start:end],
        routing=sliced_routing,
    )


def mega_moe_chunk_rows(size: int, rank_limit: int, ep: int, topk: int, recv_limit: int) -> int:
    """A worst-case bound even if every top-k assignment hits the same rank."""
    if min(size, rank_limit, ep, topk) < 1 or recv_limit < 0:
        raise ValueError("Invalid MegaMoE chunk limits")
    rows = min(size, rank_limit)
    if recv_limit:
        rows = min(rows, recv_limit // (ep * topk))
    if not rows:
        raise ValueError("mega_moe_max_tokens cannot cover even one row from each EP rank")
    return rows


def run_bounded_mega_moe(data: MoEFusedExpertsInput, size: int, group, topk: int, run_one, *, has_lora=False):
    """Keep the A3 uniform MC2 layout even on short or idle ranks.

    This path owns a smaller symmetric buffer. Never fall back to a full
    dispatch into that buffer, even if only one rank cannot slice its input.
    """
    n = data.hidden_states.shape[0]
    mask = data.routing.mc2_mask
    valid = (
        not has_lora
        and can_slice_routing(data)
        and data.topk_ids.shape == data.topk_weights.shape == (n, topk)
        and (mask is None or mask.shape == (n,))
    )
    rows = torch.tensor([n, int(not valid)], dtype=torch.int64, device="cpu")
    if group.world_size > 1:
        torch.distributed.all_reduce(rows, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group)
    max_rows, invalid = rows.tolist()
    if invalid:
        raise ValueError("MegaMoE bounded dispatch needs sliceable routing on all ranks and no LoRA")
    # CANN needs a nonempty input. Mask all dummy assignments from dispatch.
    padded = max(1, max_rows)
    if n < padded:

        def pad(tensor):
            return torch.cat((tensor, tensor.new_zeros((padded - n, *tensor.shape[1:]))))

        scale = data.routing.pertoken_scale
        active = torch.arange(padded, device=data.hidden_states.device) < n if mask is None else pad(mask)
        routing = replace(data.routing, mc2_mask=active, pertoken_scale=None if scale is None else pad(scale))
        ids = data.topk_ids
        dummy = torch.arange(topk, device=ids.device, dtype=ids.dtype).expand(padded - n, -1)
        data = replace(
            data,
            hidden_states=pad(data.hidden_states),
            topk_ids=torch.cat((ids, dummy)),
            topk_weights=pad(data.topk_weights),
            routing=routing,
        )
    elif mask is None:
        active = torch.ones(n, device=data.hidden_states.device, dtype=torch.bool)
        data = replace(data, routing=replace(data.routing, mc2_mask=active))
    result = run_routed_chunks(data, (padded + size - 1) // size, run_one)
    return result if n == padded else replace(result, routed_out=result.routed_out[:n])


def run_routed_chunks(data: MoEFusedExpertsInput, count: int, run_one):
    """Use the original v0.34 dispatch+MLP+combine for each balanced slice."""
    rows = data.hidden_states.shape[0]
    if rows == 0 or count == 1:
        return run_one(data)
    output = totals = first_dispatch = None
    for start, end in balanced_chunk_ranges(rows, count):
        result = run_one(slice_fused_experts_input_along_tokens(data, start, end))
        if start == 0:
            first_dispatch = result.before_dispatch_evt
            output = result.routed_out.new_empty((rows, *result.routed_out.shape[1:]))
            if result.expert_tokens is not None:
                # Fused MC2 reuses an operator-owned counter on the next call.
                totals = result.expert_tokens.clone()
        elif totals is not None:
            totals.add_(result.expert_tokens)
        output[start:end].copy_(result.routed_out)
        # Preserve the first dispatch and the last GMM2, combine and shared milestones.
        last = replace(result, routed_out=output, before_dispatch_evt=first_dispatch, expert_tokens=totals)
        del result
    return last
