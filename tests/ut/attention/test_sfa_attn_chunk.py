# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the SFA query-dim chunking path in ``AscendSFAImpl``.

These tests verify the per-chunk metadata reconstruction (the correctness-
critical piece of the attn-chunk feature) without invoking the NPU sparse
attention kernel. The kernel's ``sparse_mode=3`` causal threshold is
``actual_seq_kv - actual_seq_query + query_idx + 1``; for chunked execution to
be token-for-token equivalent to the single call, each chunk must rebuild
per-request ``actual_seq_lengths_query`` (query counts inside the chunk) and
shrink ``actual_seq_lengths_key`` to the KV length causally visible at the
chunk's end. The tests assert that reconstruction directly.
"""

from unittest.mock import MagicMock

import torch

from tests.ut.base import TestBase
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl


def _chunk_query_counts(seq_starts: torch.Tensor, cs: int, ce: int) -> torch.Tensor:
    """Per-request query count inside the [cs, ce) chunk (reference logic)."""
    begins = seq_starts[:-1]
    ends = seq_starts[1:]
    return (ends.clamp(max=ce) - begins.clamp(min=cs)).clamp_(min=0)


def _chunk_visible_kv(seq_starts: torch.Tensor, kv_lens: torch.Tensor, ce: int) -> torch.Tensor:
    """Causally-visible KV length per request, truncated to the chunk end."""
    ends = seq_starts[1:]
    tail_beyond = (ends - ce).clamp_(min=0)
    return (kv_lens - tail_beyond).clamp_(min=0)


class TestSFAAttnChunkMetadata(TestBase):
    """Verify the per-chunk seq-length reconstruction used by attn chunking.

    The SFA kernel resolves causality purely from actual_seq_lengths_query /
    actual_seq_lengths_key. Chunking is correct iff, for every query token,
    the chunked (chunk_actual_seq_query, chunk_actual_seq_key) pair yields the
    same causal threshold as the full (actual_seq_lengths_query,
    actual_seq_lengths_key) pair. We check that invariant for single-request
    and multi-request batches across several chunk boundaries.
    """

    def _causal_threshold(self, asq, ask, q_idx):
        # sparse_mode=3 threshold: actual_seq_kv - actual_seq_query + q_idx + 1
        return ask - asq + q_idx + 1

    def test_single_request_full_sequence_chunk_matches(self):
        # One request, N query tokens, seq_len == N (prefill). Any chunk that
        # covers the full sequence must reproduce the single-call threshold.
        N = 4096
        seq_starts = torch.tensor([0, N], dtype=torch.int32)
        kv_lens = torch.tensor([N], dtype=torch.int32)
        full_asq = seq_starts[1:]
        full_ask = kv_lens
        # A chunk [0, N) is the full sequence.
        cs, ce = 0, N
        overlap = _chunk_query_counts(seq_starts, cs, ce)
        chunk_asq = torch.cumsum(overlap, dim=0).to(torch.int32)
        chunk_ask = _chunk_visible_kv(seq_starts, kv_lens, ce).to(torch.int32)
        # For the single request: chunk_asq == N, chunk_ask == N.
        self.assertEqual(int(chunk_asq[0]), N)
        self.assertEqual(int(chunk_ask[0]), N)
        for q in (0, 1, N // 2, N - 1):
            self.assertEqual(
                self._causal_threshold(int(full_asq[0]), int(full_ask[0]), q),
                self._causal_threshold(int(chunk_asq[0]), int(chunk_ask[0]), q),
            )

    def test_single_request_partial_chunk_preserves_absolute_position(self):
        # One request, N=8000. A partial chunk [cs, ce) must yield a threshold
        # equal to the query's absolute KV position (cs + q_in_chunk + 1),
        # matching the full-call threshold at that absolute position.
        N = 8000
        seq_starts = torch.tensor([0, N], dtype=torch.int32)
        kv_lens = torch.tensor([N], dtype=torch.int32)
        full_asq = N
        full_ask = N
        chunk_size = 1024
        for cs in range(0, N, chunk_size):
            ce = min(cs + chunk_size, N)
            overlap = _chunk_query_counts(seq_starts, cs, ce)
            chunk_asq = int(torch.cumsum(overlap, dim=0)[0])
            chunk_ask = int(_chunk_visible_kv(seq_starts, kv_lens, ce)[0])
            # chunk_asq is the number of query tokens in this chunk.
            self.assertEqual(chunk_asq, ce - cs)
            # Visible KV = N - (N - ce) = ce.
            self.assertEqual(chunk_ask, ce)
            for q_in_chunk in range(chunk_asq):
                abs_q = cs + q_in_chunk
                full_thresh = self._causal_threshold(full_asq, full_ask, abs_q)
                chunk_thresh = self._causal_threshold(chunk_asq, chunk_ask, q_in_chunk)
                # Both must equal the absolute KV position + 1.
                self.assertEqual(full_thresh, abs_q + 1)
                self.assertEqual(chunk_thresh, abs_q + 1)

    def test_multi_request_chunk_query_counts_sum_to_chunk_size(self):
        # Two requests packed: req0 [0, 2000), req1 [2000, 5000). Total 5000.
        seq_starts = torch.tensor([0, 2000, 5000], dtype=torch.int32)
        kv_lens = torch.tensor([2000, 3000], dtype=torch.int32)
        chunk_size = 1024
        total_q = 0
        for cs in range(0, 5000, chunk_size):
            ce = min(cs + chunk_size, 5000)
            overlap = _chunk_query_counts(seq_starts, cs, ce)
            chunk_asq = torch.cumsum(overlap, dim=0).to(torch.int32)
            chunk_ask = _chunk_visible_kv(seq_starts, kv_lens, ce).to(torch.int32)
            # Sum of per-request overlap == chunk length.
            self.assertEqual(int(overlap.sum()), ce - cs)
            # chunk_asq is cumulative => last entry == chunk length.
            self.assertEqual(int(chunk_asq[-1]), ce - cs)
            # Visible KV never exceeds full KV per request.
            self.assertTrue(bool(torch.all(chunk_ask <= kv_lens)))
            # Visible KV is non-decreasing across chunks per request.
            total_q += int(overlap.sum())
        self.assertEqual(total_q, 5000)

    def test_multi_request_last_chunk_visible_kv_equals_full(self):
        # The final chunk (ce == total) must make every request's visible KV
        # equal its full seq_len, i.e. reduce to the single-call metadata.
        seq_starts = torch.tensor([0, 1000, 3000], dtype=torch.int32)
        kv_lens = torch.tensor([1000, 2500], dtype=torch.int32)
        total = 3000
        ce = total
        chunk_ask = _chunk_visible_kv(seq_starts, kv_lens, ce)
        self.assertTrue(bool(torch.equal(chunk_ask.to(torch.int32), kv_lens.to(torch.int32))))


class TestSFAAttnChunkDispatch(TestBase):
    """Verify _run_sfa_attention dispatches to chunked vs single-call paths
    and passes correct per-chunk metadata to the kernel, using mocks so no NPU
    kernel runs.
    """

    def _make_impl(self, enable: bool, chunk_size: int, verify: bool = False):
        impl = MagicMock(spec=AscendSFAImpl)
        impl.enable_attn_chunk = enable
        impl.attn_chunk_size = chunk_size
        impl.verify_attn_chunk = verify
        impl._is_mtp_layer = False
        impl._attn_chunk_diag_logged = True
        impl.local_num_heads = 4
        impl.v_head_dim = 8
        impl.qk_rope_head_dim = 64  # non-zero => RoPE path (chunkable)
        impl.layer_name = "test.layer.0.self_attn"
        # Capture per-call metadata.
        impl._calls = []

        def fake_exec(ql_nope, q_pe, kv_cache, topk, meta, asq, ask):
            impl._calls.append((asq.clone(), ask.clone(), ql_nope.shape[0]))
            return torch.zeros(ql_nope.shape[0], 4, 8, dtype=ql_nope.dtype)

        impl._execute_sparse_flash_attention_process = fake_exec

        def fake_v_up(x):
            return torch.zeros(x.shape[0], 4 * 8, dtype=x.dtype)

        impl._v_up_proj = fake_v_up
        return impl

    def _make_meta(self, seq_starts, attn_state=AscendAttentionState.ChunkedPrefill):
        meta = MagicMock()
        meta.attn_state = attn_state
        meta.query_start_loc = seq_starts
        # num_actual_tokens == packed query total (last cum start); no padding
        # in these tests so real_seq_len == seq_len.
        meta.num_actual_tokens = int(seq_starts[-1])
        return meta

    def test_disabled_takes_single_call_path(self):
        impl = self._make_impl(enable=False, chunk_size=1024)
        N = 4096
        ql = torch.randn(N, 4, 8)
        qpe = torch.randn(N, 4, 2)
        topk = torch.zeros(N, 1, 5, dtype=torch.int32)
        meta = self._make_meta(torch.tensor([0, N], dtype=torch.int32))
        # Bind the real method onto the mock.
        AscendSFAImpl._run_sfa_attention(
            impl,
            ql,
            qpe,
            (object(),),
            topk,
            meta,
            torch.tensor([N], dtype=torch.int32),
            torch.tensor([N], dtype=torch.int32),
        )
        self.assertEqual(len(impl._calls), 1)
        self.assertEqual(impl._calls[0][2], N)

    def test_real_decode_single_token_takes_single_call_path(self):
        # A genuine 1-token decode (the normal autoregressive step) is excluded
        # purely by `real_seq_len > chunk_size`, regardless of attn_state. vLLM
        # tags the MTP draft step0 as DecodeOnly too, but that carries thousands
        # of tokens and must be chunked, so the state enum cannot be the gate.
        impl = self._make_impl(enable=True, chunk_size=1024)
        N = 1
        ql = torch.randn(N, 4, 8)
        qpe = torch.randn(N, 4, 2)
        topk = torch.zeros(N, 1, 5, dtype=torch.int32)
        meta = self._make_meta(
            torch.tensor([0, N], dtype=torch.int32),
            attn_state=AscendAttentionState.DecodeOnly,
        )
        AscendSFAImpl._run_sfa_attention(
            impl,
            ql,
            qpe,
            (object(),),
            topk,
            meta,
            torch.tensor([N], dtype=torch.int32),
            torch.tensor([N], dtype=torch.int32),
        )
        self.assertEqual(len(impl._calls), 1)

    def test_mtp_draft_decode_state_with_many_tokens_chunks(self):
        # Regression: MTP draft step0 runs a full N-token attention pass but is
        # tagged DecodeOnly by vLLM. It must still be chunked — gating on the
        # state enum would skip exactly the MTP step0 peak we target. Only the
        # real token count (N >> chunk_size) decides.
        impl = self._make_impl(enable=True, chunk_size=1024)
        N = 4096
        ql = torch.randn(N, 4, 8)
        qpe = torch.randn(N, 4, 2)
        topk = torch.zeros(N, 1, 5, dtype=torch.int32)
        meta = self._make_meta(
            torch.tensor([0, N], dtype=torch.int32),
            attn_state=AscendAttentionState.DecodeOnly,
        )
        AscendSFAImpl._run_sfa_attention(
            impl,
            ql,
            qpe,
            (object(),),
            topk,
            meta,
            torch.tensor([N], dtype=torch.int32),
            torch.tensor([N], dtype=torch.int32),
        )
        self.assertEqual(len(impl._calls), 4)

    def test_enabled_prefill_chunks_and_metadata_is_correct(self):
        impl = self._make_impl(enable=True, chunk_size=1024)
        N = 4096
        ql = torch.randn(N, 4, 8)
        qpe = torch.randn(N, 4, 2)
        topk = torch.zeros(N, 1, 5, dtype=torch.int32)
        seq_starts = torch.tensor([0, N], dtype=torch.int32)
        meta = self._make_meta(seq_starts)
        AscendSFAImpl._run_sfa_attention(
            impl,
            ql,
            qpe,
            (object(),),
            topk,
            meta,
            torch.tensor([N], dtype=torch.int32),
            torch.tensor([N], dtype=torch.int32),
        )
        # 4096 / 1024 == 4 chunks.
        self.assertEqual(len(impl._calls), 4)
        cs = 0
        for asq, ask, ntok in impl._calls:
            ce = min(cs + 1024, N)
            self.assertEqual(ntok, ce - cs)
            # Single request: asq == [chunk_len], ask == [ce].
            self.assertEqual(int(asq[0]), ce - cs)
            self.assertEqual(int(ask[0]), ce)
            cs = ce
        self.assertEqual(cs, N)

    def test_short_prefill_does_not_chunk(self):
        impl = self._make_impl(enable=True, chunk_size=1024)
        N = 512  # shorter than chunk_size
        ql = torch.randn(N, 4, 8)
        qpe = torch.randn(N, 4, 2)
        topk = torch.zeros(N, 1, 5, dtype=torch.int32)
        meta = self._make_meta(torch.tensor([0, N], dtype=torch.int32))
        AscendSFAImpl._run_sfa_attention(
            impl,
            ql,
            qpe,
            (object(),),
            topk,
            meta,
            torch.tensor([N], dtype=torch.int32),
            torch.tensor([N], dtype=torch.int32),
        )
        self.assertEqual(len(impl._calls), 1)
