# SPDX-License-Identifier: Apache-2.0
"""Exact data preparation for eager draft execution, without shared scratch."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_slots"])
def _slot_coordinates_kernel(source, output, num_slots, CACHE_BLOCK: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(source + index, index < num_slots, other=-1)
    physical = tl.maximum(slot, 0)
    block = tl.where(slot >= 0, physical // CACHE_BLOCK, -1)
    offset = tl.where(slot >= 0, physical % CACHE_BLOCK, -1)
    tl.store(output + 2 * index, block, index < num_slots)
    tl.store(output + 2 * index + 1, offset, index < num_slots)


@triton.jit(do_not_specialize=["num_elements", "num_mix"])
def _hc_seed_kernel(
    source,
    expanded,
    pre_mix,
    num_elements,
    num_mix,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    source_index = (index // (HC * HIDDEN)) * HIDDEN + index % HIDDEN
    value = tl.load(source + source_index, index < num_elements, other=0)
    tl.store(expanded + index, value, index < num_elements)
    tl.store(pre_mix + index, (index % HC == 0).to(tl.float32), index < num_mix)


def try_fused_slot_coordinates(slots: torch.Tensor, block_size: int) -> torch.Tensor | None:
    """Return fresh int32 [N, 2] coordinates; None leaves unsupported inputs untouched."""
    if (
        slots.ndim != 1
        or not slots.is_contiguous()
        or slots.dtype not in (torch.int32, torch.int64)
        or not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size <= 0
    ):
        return None
    output = torch.empty((slots.numel(), 2), dtype=torch.int32, device=slots.device)
    if slots.numel():
        _slot_coordinates_kernel[(triton.cdiv(slots.numel(), 512),)](
            slots,
            output,
            slots.numel(),
            CACHE_BLOCK=block_size,
            BLOCK=512,
        )
    return output


def try_fused_hc_seed(hidden: torch.Tensor, hc_mult: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Copy [N,H] to [N,HC,H] and initialize one-hot FP32 mixing weights in one launch."""
    if (
        hidden.ndim != 2
        or not hidden.is_contiguous()
        or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not isinstance(hc_mult, int)
        or isinstance(hc_mult, bool)
        or not 1 <= hc_mult <= 16
        or hidden.shape[1] == 0
    ):
        return None
    rows, width = hidden.shape
    expanded = torch.empty((rows, hc_mult, width), dtype=hidden.dtype, device=hidden.device)
    pre_mix = torch.empty((rows, hc_mult), dtype=torch.float32, device=hidden.device)
    if expanded.numel():
        _hc_seed_kernel[(triton.cdiv(expanded.numel(), 1024),)](
            hidden,
            expanded,
            pre_mix,
            expanded.numel(),
            pre_mix.numel(),
            HIDDEN=width,
            HC=hc_mult,
            BLOCK=1024,
        )
    return expanded, pre_mix
