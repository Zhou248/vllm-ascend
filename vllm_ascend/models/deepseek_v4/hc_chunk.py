# SPDX-License-Identifier: Apache-2.0
"""Bound FP32 HC intermediates without changing the v0.34 math."""

import torch


def hc_head(x, hc_fn, hc_scale, hc_base, norm, eps, chunk_size):
    def project(rows):
        flat = rows.flatten(1).float()
        mixes = torch.nn.functional.linear(norm(flat), hc_fn)
        pre = torch.sigmoid(mixes * hc_scale + hc_base) + eps
        return torch.sum(pre.unsqueeze(-1) * flat.view(rows.shape), dim=1).to(rows.dtype)

    tokens = x.shape[0]
    if not tokens:
        return x.new_empty((0, x.shape[-1]))
    if not chunk_size or tokens <= chunk_size:
        return project(x)
    out = x.new_empty((tokens, x.shape[-1]))
    for start in range(0, tokens, chunk_size):
        out[start : start + chunk_size].copy_(project(x[start : start + chunk_size]))
    return out
