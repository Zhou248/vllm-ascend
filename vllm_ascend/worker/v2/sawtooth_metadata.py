# SPDX-License-Identifier: Apache-2.0
"""Immutable SAS operator results owned by one admitted Sawtooth chunk."""

from collections.abc import Callable, Hashable

import torch


class SawtoothSASCache:
    def __init__(self, *, enable_prefill: bool = True, enable_decode: bool = False, stream_fastpath: bool = False):
        self._entries = {}
        self._stream_fastpath = stream_fastpath
        self.enable_prefill = enable_prefill
        self.enable_decode = enable_decode
        self.decode_signature = None
        self.replay_signature = None
        self.hits = 0
        self.misses = 0

    def compact_view(self, signature):
        """Isolate immutable CED layouts from full-token and first-SWA plans.

        Only the CED producer may create this view. The parent is already
        owned by one admitted request-step snapshot, never by a reusable slot.
        """
        view = SawtoothSASCache(
            enable_prefill=self.enable_prefill,
            enable_decode=False,
            stream_fastpath=self._stream_fastpath,
        )
        view._entries = self._entries
        view.replay_signature = signature
        return view

    def for_input(
        self,
        input_batch,
        *,
        full_graph: bool,
        global_batch=None,
        for_capture: bool = False,
        device_metadata: bool = False,
        speculative: bool = False,
    ):
        """Select host-side reuse without reading any device tensors.

        The owner already keys this cache by immutable request steps. Include
        row order and graph padding as well: equal shapes alone are not enough.
        Graph capture and device-side metadata producers retain their own path.
        """
        self.decode_signature = None
        logical_batch = global_batch if global_batch is not None else input_batch
        if for_capture or input_batch.is_dummy or logical_batch.is_dummy:
            return None
        if logical_batch.has_prefill:
            return self if self.enable_prefill and not full_graph else None
        if not self.enable_decode or device_metadata:
            return None
        # An empty PCP shard still builds metadata for the global Decode batch.
        num_reqs = logical_batch.num_reqs
        widths = logical_batch.num_scheduled_tokens[:num_reqs]
        if not num_reqs or not (widths > 0).all():
            return None
        if not speculative and not (widths == 1).all():
            return None
        self.decode_signature = (
            bool(speculative),
            tuple(widths.tolist()),
            tuple(input_batch.req_ids[: input_batch.num_reqs]),
            tuple(logical_batch.req_ids[:num_reqs]),
            tuple(logical_batch.num_computed_tokens_np[:num_reqs].tolist()),
            logical_batch.num_reqs_after_padding,
            logical_batch.num_tokens_after_padding,
            input_batch.num_reqs_after_padding,
            input_batch.num_tokens_after_padding,
        )
        return self

    def run_sas(self, signature, variant, op, **kwargs):
        """Reuse an immutable plan, never a stage's graph-bound output buffer."""
        # Only Q offsets and KV lengths have an exact CPU signature. A5's
        # computed decode offsets and other dynamic device inputs must rebuild.
        options = []
        for name, value in kwargs.items():
            if isinstance(value, torch.Tensor):
                if (
                    value.numel()
                    and name not in ("cu_seqlens_q", "seqused_kv")
                    and not (name == "cu_seqlens_ori_kv" and value is kwargs["cu_seqlens_q"])
                ):
                    return op(**kwargs)
                value = (value.shape, value.dtype, value.device)
            options.append((name, value))
        key = (op, self.replay_signature, signature, variant, tuple(options))
        return self.get_or_build(key, lambda: op(**kwargs))

    def get_or_build(self, key: Hashable, build: Callable[[], torch.Tensor]) -> torch.Tensor:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            # Never retain a builder's reusable scratch/output buffer.
            value = build().clone()
            event = None
            producer_stream = None
            if value.device.type == "npu":
                event = torch.npu.Event()
                producer_stream = torch.npu.current_stream(value.device)
                event.record(producer_stream)
            self._entries[key] = value, event, producer_stream
        else:
            self.hits += 1
            value, event, producer_stream = entry
            if event is not None:
                stream = torch.npu.current_stream(value.device)
                # FIFO orders producer and consumer on the same stream.
                # Cross-stream reuse must still wait for the producer event.
                if not self._stream_fastpath or stream != producer_stream:
                    stream.wait_event(event)
                # The chunk can retire on the host before this consumer finishes.
                value.record_stream(stream)
        return value
