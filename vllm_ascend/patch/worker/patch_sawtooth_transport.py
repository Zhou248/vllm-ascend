# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-packet samples for non-speculative PP, preserving the draft protocol."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.pp_utils import PendingRecv, PPHandler, compute_need_sampled_mask, current_platform, torch

from vllm_ascend.sawtooth.transport_config import PPTransportConfig

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

_receive = PPHandler.receive
_broadcast = PPHandler.broadcast
_init = PPHandler.__init__
_init_runner = GPUModelRunner.__init__


@wraps(_init)
def _init_handler(self, max_num_reqs, num_speculative_steps, device, *, pack_samples=False):
    _init(self, max_num_reqs, num_speculative_steps, device)
    self.pack_samples = pack_samples and num_speculative_steps == 0


@wraps(_init_runner)
def _init_model_runner(self, vllm_config, *args, **kwargs):
    _init_runner(self, vllm_config, *args, **kwargs)
    if self.use_pp:
        self.pp_handler.pack_samples = (
            PPTransportConfig.from_vllm_config(vllm_config).pack_samples and self.num_speculative_steps == 0
        )


def _allocate_sample_packet(self, num_reqs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Both views own this allocation. Counts are reinterpreted, never
    # numerically converted; their byte offset is aligned to eight bytes.
    packet = torch.empty(2 * num_reqs, dtype=torch.int64, device=self.device)
    tokens = packet[:num_reqs].view(num_reqs, 1)
    counts = packet[num_reqs:].view(torch.int32).view(2, num_reqs)
    return packet, tokens, counts


def receive(self, input_batch: InputBatch, recv_drafts: bool) -> bool:
    if not getattr(self, "pack_samples", False):
        return _receive(self, input_batch, recv_drafts)
    assert not self.is_last_rank
    need_sampled_mask = compute_need_sampled_mask(input_batch)
    if need_sampled_mask is None:
        return False
    gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]
    num_reqs = input_batch.num_reqs
    with torch.cuda.stream(self.broadcast_stream):
        self.broadcast_stream.wait_stream(self.main_stream)
        packet, sampled_tokens, combined = self._allocate_sample_packet(num_reqs)
        torch.distributed.broadcast(packet, src=self.last_rank, group=self.broadcast_group)
        draft_tokens = None
        if recv_drafts:
            draft_tokens = sampled_tokens.new_empty(num_reqs, self.num_speculative_steps)
            torch.distributed.broadcast(draft_tokens, src=self.last_rank, group=self.broadcast_group)
        event = self.broadcast_stream.record_event()
        num_sampled, num_rejected = combined.unbind(dim=0)
        sampled_tokens.record_stream(self.main_stream)
        combined.record_stream(self.main_stream)
        if draft_tokens is not None:
            draft_tokens.record_stream(self.main_stream)
    self.queue[-1] = PendingRecv(
        event,
        sampled_tokens,
        num_sampled,
        num_rejected,
        input_batch.idx_mapping,
        input_batch.idx_mapping_np,
        need_sampled_mask,
        gen_at_receive_np,
        draft_tokens,
    )
    return bool(need_sampled_mask.all())


def broadcast(
    self,
    sampled_token_ids: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    input_batch: InputBatch,
) -> None:
    if not getattr(self, "pack_samples", False):
        return _broadcast(self, sampled_token_ids, num_sampled, num_rejected, input_batch)
    assert self.is_last_rank
    if compute_need_sampled_mask(input_batch) is None:
        self.sampled_tokens_broadcast = False
        return
    assert sampled_token_ids.dtype == torch.int64
    self.sampled_tokens_broadcast = True
    if current_platform.is_xpu():
        self.main_stream.synchronize()
    with torch.cuda.stream(self.broadcast_stream):
        self.broadcast_stream.wait_stream(self.main_stream)
        assert num_sampled.dtype == num_rejected.dtype == torch.int32
        packet, send_tokens, combined = self._allocate_sample_packet(input_batch.num_reqs)
        send_tokens.copy_(sampled_token_ids)
        combined[0].copy_(num_sampled)
        combined[1].copy_(num_rejected)
        torch.distributed.broadcast(packet, src=self.last_rank, group=self.broadcast_group)
        for tensor in (sampled_token_ids, num_sampled, num_rejected):
            tensor.record_stream(self.broadcast_stream)


PPHandler.__init__ = _init_handler
PPHandler._allocate_sample_packet = _allocate_sample_packet
PPHandler.receive = receive
PPHandler.broadcast = broadcast
GPUModelRunner.__init__ = _init_model_runner
