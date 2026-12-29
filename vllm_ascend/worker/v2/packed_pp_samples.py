# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pack non-speculative sample broadcasts behind the upstream PPBroadcast interface."""

import torch
from vllm.distributed.pp_transport import PPBroadcast


class PackedSampleBroadcast(PPBroadcast):
    def __init__(self, transport):
        self.transport = transport

    def can_defer_recv(self):
        return self.transport.can_defer_recv()

    def send(self, tensors):
        ids, counts = tensors["tokens"], tensors["counts"]
        n = ids.shape[0]
        if ids.shape != (n, 1) or counts.shape != (2, n) or ids.dtype != torch.int64 or counts.dtype != torch.int32:
            raise ValueError("Invalid non-speculative PP sample packet")
        packet = torch.empty(2 * n, dtype=torch.int64, device=ids.device)
        packet[:n].copy_(ids[:, 0])
        packet[n:].view(torch.int32).view(2, n).copy_(counts)
        self.transport.send({"tokens": packet})

    def recv(self, shapes):
        n, width = shapes["tokens"]
        if width != 1 or shapes["counts"] != (2, n):
            raise ValueError("Invalid non-speculative PP receive")
        packet = self.transport.recv({"tokens": (2 * n,)})["tokens"]
        return {"tokens": packet[:n].view(n, 1), "counts": packet[n:].view(torch.int32).view(2, n)}
