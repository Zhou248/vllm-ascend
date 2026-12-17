# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the v0.34 chunk paths. No device runtime is required."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.attention import dsa_v1
from vllm_ascend.attention.dsa_pcp_chunking import DSAPCPChunk
from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
from vllm_ascend.attention.sfa_chunking import iter_sfa_views, supports_indexer_views
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadata
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.models.deepseek_v4.hc_chunk import hc_head
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEFusedExpertsInput
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.moe_comm_method import AlltoAllCommImpl, FusedExpertsResult, FusedMC2CommImpl
from vllm_ascend.ops.fused_moe.moe_ffn_chunking import aligned_chunk_count, can_slice_routing


@pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 9, 17])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hc_precision_and_noncontiguous_rows(n, dtype):
    x = torch.randn(n, 5, 3, dtype=dtype).transpose(1, 2)
    weights = torch.randn(3, 15)
    norm = torch.nn.RMSNorm(15)
    args = (x, weights, 0.5, 0.1, norm, 1e-6)
    out = hc_head(*args, 4)
    assert out.dtype == dtype and out.shape == (n, 5)
    torch.testing.assert_close(out, hc_head(*args, 0), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("impl_type", [AlltoAllCommImpl, FusedMC2CommImpl])
@pytest.mark.parametrize("n", [0, 1, 4, 5, 9, 13])
def test_dispatch_order_count_alias_and_events(impl_type, n):
    impl = impl_type.__new__(impl_type)
    impl._ffn_chunk_size = 4
    impl.moe_config = SimpleNamespace(ep_size=1)
    impl.lora_context = None
    x = torch.arange(n).view(-1, 1)
    data = MoEFusedExpertsInput(
        hidden_states=x,
        topk_ids=x + 10,
        topk_weights=x + 20,
        weights=None,
        quant=None,
        routing=MoeRouterInput(None, 0, x[:, 0] % 2 == 0, False, x + 30),
    )
    shared = torch.zeros(2, dtype=torch.int32)
    calls = []

    def run(chunk, method, *, chunked=False):
        assert chunked == (n > 4)
        i = chunk.hidden_states
        assert torch.equal(chunk.topk_ids, i + 10) and torch.equal(chunk.topk_weights, i + 20)
        assert torch.equal(chunk.routing.mc2_mask, i[:, 0] % 2 == 0)
        assert torch.equal(chunk.routing.pertoken_scale, i + 30)
        calls.append(len(i))
        shared.fill_(len(i))
        return FusedExpertsResult(
            i * 3, before_dispatch_evt=len(calls), before_combine_evt=len(calls), expert_tokens=shared
        )

    impl._fused_experts_once = run
    out = impl.fused_experts(data)
    assert out.expert_tokens.tolist() == [n, n]
    assert out.before_dispatch_evt == 1 and out.before_combine_evt == len(calls)
    assert len(calls) == max(1, (n + 3) // 4) and max(calls) <= 4
    assert torch.equal(out.routed_out, x * 3)
    assert not can_slice_routing(replace(data, lora_context=object()))
    assert not can_slice_routing(replace(data, routing=replace(data.routing, mc2_mask=torch.ones(n + 1))))


@pytest.mark.parametrize("sizes,expected", [([0, 17], 1), ([1, 9], 1), ([3, 17], 3), ([12, 12], 3)])
def test_every_ep_rank_joins_count_exchange(sizes, expected, monkeypatch):
    calls = []

    def reduce(t, op, group):
        calls.append(t.tolist())
        t.copy_(torch.tensor([(max(sizes) + 3) // 4, -min(sizes)]))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    group = SimpleNamespace(world_size=2, cpu_group=object())
    assert [aligned_chunk_count(n, 4, True, group) for n in sizes] == [expected, expected]
    assert len(calls) == len(sizes)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 8])
def test_compact_query_index_and_cache_views(size):
    starts = torch.tensor([0, 3, 3, 8], dtype=torch.int32)
    lengths = torch.tensor([10, 0, 6], dtype=torch.int32)
    rows = torch.arange(8)
    common = dict(
        num_actual_tokens=8,
        slot_mapping=rows + 100,
        seq_lens=lengths,
        cum_query_lens=starts[1:],
        query_start_loc=starts,
        block_table=torch.arange(3)[:, None],
        sin=rows,
        cos=rows,
    )
    meta = AscendSFAMetadata(
        **common, num_input_tokens=8, seq_lens_cpu=lengths, positions=rows, chunk_starts_cpu=starts, num_prefills=2
    )
    idx = AscendSFAIndexerMetadata(**common, cache_scatter_indices=torch.stack((rows, rows), 1))
    idx.block_table = idx.block_table + 20
    idx.slot_mapping = rows + 200
    assert supports_indexer_views(idx, 8)
    assert not supports_indexer_views(replace(idx, qli_metadata=rows), 8)
    assert not supports_indexer_views(replace(idx, uses_pcp_sharded_layout=True), 8)
    visible = []
    for sl, view, iv in iter_sfa_views(meta, idx, size):
        assert torch.equal(iv.block_table, view.block_table + 20)
        assert torch.equal(iv.slot_mapping, rows[sl] + 200)
        assert torch.equal(iv.cache_scatter_indices[:, 0], rows[sl])
        assert torch.equal(iv.actual_seq_lengths_key, view.seq_lens)
        assert torch.equal(iv.actual_seq_lengths_query, view.cum_query_lens)
        assert view.num_input_tokens == view.num_actual_tokens == sl.stop - sl.start
        for q, k in zip(view.query_start_loc.diff().tolist(), view.seq_lens.tolist()):
            visible.extend(range(k - q + 1, k + 1))
    assert visible == [8, 9, 10, 2, 3, 4, 5, 6]
    assert idx.block_table[:, 0].tolist() == [20, 21, 22]


def test_inconsistent_cache_plan_rejected():
    a = DSAPCPChunk(0, 4, object())
    b = DSAPCPChunk(0, 3, object())
    with pytest.raises(ValueError, match="Inconsistent"):
        AscendDSAImpl._chunk_metadata({"cache": SimpleNamespace(query_chunks=(b,))}, 0, a, "query_chunks")


@pytest.mark.parametrize("rope,layout,verify", [(0, True, False), (2, False, False), (2, True, True), (2, True, False)])
def test_sfa_fallback_tail_and_verification(rope, layout, verify):
    impl = MagicMock(spec=AscendSFAImpl)
    impl.enable_attn_chunk = True
    impl.attn_chunk_size = 3
    impl._is_mtp_layer = False
    impl.verify_attn_chunk = verify
    impl.qk_rope_head_dim = rope
    impl.local_num_heads = 1
    impl.v_head_dim = 2
    impl._v_up_proj = lambda x: x.flatten(1)
    impl._execute_sparse_flash_attention_process.side_effect = lambda q, *args: q
    x = torch.arange(12).reshape(6, 1, 2).float()
    meta = SimpleNamespace(query_start_loc=torch.tensor([0, 5]) if layout else None, num_actual_tokens=5)
    out = AscendSFAImpl._run_sfa_attention(impl, x, x, (), x, meta, torch.tensor([5]), torch.tensor([12]))
    assert torch.equal(out[:5], x.flatten(1)[:5])
    calls = impl._execute_sparse_flash_attention_process.call_count
    assert calls == (1 if not rope or not layout else 2 + int(verify))
    if layout and rope and not verify:
        assert out[5].count_nonzero() == 0
    if verify:
        assert impl.verify_attn_chunk is False


def test_real_common_metadata_and_isolated_tail_builder(monkeypatch):
    offsets = torch.tensor([0, 2, 7], dtype=torch.int32)
    lengths = torch.tensor([8, 14], dtype=torch.int32)
    common = AscendCommonAttentionMetadata(
        query_start_loc_cpu=offsets,
        query_start_loc=offsets,
        seq_lens=lengths,
        seq_lens_cpu=lengths,
        num_reqs=2,
        num_actual_tokens=7,
        num_input_tokens=7,
        max_query_len=5,
        max_seq_len=14,
        block_table_tensor=torch.tensor([[1], [4]]),
        positions=torch.arange(7),
        slot_mapping=torch.arange(7),
        causal=True,
        is_prefilling=torch.ones(2, dtype=torch.bool),
        seq_lens_cpu_upper_bound=lengths,
    )
    parent = dsa_v1.AscendDSAMetadataBuilder.__new__(dsa_v1.AscendDSAMetadataBuilder)
    parent._attention_chunk_size = 3
    parent.kv_cache_spec = parent.layer_names = parent.vllm_config = parent.device = None

    class Builder:
        def __init__(self, *args):
            self.cache_group_key = "attention"

        def build(self, prefix, common, fast, **kwargs):
            assert self.decode_threshold == 0 and not kwargs["can_use_rope_cache"]
            return common

    monkeypatch.setattr(dsa_v1, "_DSAChunkMetadataBuilder", Builder)
    builders = []
    chunks = parent._build_token_chunks(common, builders, cache_scope="local")
    assert [c.metadata.num_actual_tokens for c in chunks] == [3, 3, 1]
    assert [c.metadata.seq_lens.tolist() for c in chunks] == [[8, 10], [13], [14]]
    assert len({b.cache_group_key for b in builders}) == 3
    assert chunks[-1].metadata.block_table_tensor.tolist() == [[4]]
    ids = [id(b) for b in builders]
    parent._build_token_chunks(common, builders, cache_scope="local")
    assert ids == [id(b) for b in builders]


@pytest.mark.parametrize("pcp", [False, True])
def test_forward_writes_chunks_and_projects_once(monkeypatch, pcp):
    impl = dsa_v1.AscendDSAImpl.__new__(dsa_v1.AscendDSAImpl)
    impl.turboquant = impl.swa_cache_layer = None
    impl.nope_head_dim = 0
    impl.head_dim = 2
    impl._get_o_proj_input_shape = lambda _: (5, 1, 2)
    chunks = tuple(DSAPCPChunk(a, b, SimpleNamespace(rows=(a, b))) for a, b in [(0, 2), (2, 4), (4, 5)])
    req = SimpleNamespace(cos={"layer": torch.ones(5, 1)}, sin={"layer": torch.zeros(5, 1)})
    full = SimpleNamespace(num_actual_tokens=5, req_metadata=req, query_chunks=chunks)
    if pcp:
        full.pcp_global_chunks = ()
    impl._get_layer_metadata = lambda layer, md: SimpleNamespace(attention=md["layer"], swa=md["layer"], indexer=None)
    impl._prepare_caches_and_query = lambda *args: (pcp, None)
    calls = []

    def attention(layer, hidden, kv, metadata, prepared):
        assert prepared == pcp
        calls.append(metadata.attention.rows)
        return hidden.reshape(-1, 1, 2) * 2

    impl._forward_attention = attention
    impl._forward_o_proj = MagicMock(side_effect=lambda x, y: y.copy_(x.flatten(1)))
    monkeypatch.setattr(dsa_v1, "wait_for_kv_layer_from_connector", MagicMock())
    monkeypatch.setattr(dsa_v1, "maybe_save_kv_layer_to_connector", MagicMock())
    monkeypatch.setattr(dsa_v1, "get_current_hardware_profile", MagicMock())
    monkeypatch.setattr(torch.ops._C_ascend, "inplace_partial_rotary_mul", MagicMock(), raising=False)
    x = torch.arange(10).reshape(5, 2).float()
    result = impl.forward("layer", x, (), {"layer": full}, output=torch.empty_like(x))
    assert torch.equal(result, x * 2)
    assert calls == [(0, 2), (2, 4), (4, 5)]
    impl._forward_o_proj.assert_called_once()


@pytest.mark.parametrize("sent,received", [(0, 0), (0, 3), (3, 0), (3, 5), (4, 4)])
@pytest.mark.parametrize("permute", [True, False])
def test_tiled_all_to_all_empty_rank_and_column_order(monkeypatch, sent, received, permute):
    from vllm_ascend.ops.fused_moe import token_dispatcher as td

    dispatcher = td.TokenDispatcherWithAll2AllV.__new__(td.TokenDispatcherWithAll2AllV)
    dispatcher.num_local_experts = 2 if permute else 1
    group = SimpleNamespace(device_group=object())
    monkeypatch.setattr(td, "get_ep_group", lambda: group)
    source = (torch.arange(sent * 4096).view(sent, 4096) % 251).bfloat16()
    target = (torch.arange(received * 4096).view(received, 4096) % 239).bfloat16()
    md = SimpleNamespace(
        input_splits=[received, 0],
        output_splits=[0, sent],
        reversed_global_input_permutation_mapping=torch.arange(sent).flip(0),
    )
    monkeypatch.setattr(td.torch_npu, "npu_moe_token_unpermute", lambda a, rev: a[rev], raising=False)
    handles = []

    def exchange(x, recv, send, group):
        assert recv == [received, 0] and send == [0, sent] and group is dispatcher.ep_group
        start = len(handles) * 1024
        rows = source.flip(0) if permute else source
        assert x.is_contiguous() and torch.equal(x, rows[:, start : start + 1024])
        handle = MagicMock()
        handles.append(handle)
        return x, target[:, start : start + 1024], handle

    monkeypatch.setattr(td, "async_all_to_all", exchange)
    assert torch.equal(dispatcher.exchange_combine_columns(source, md), target)
    assert len(handles) == 4
    for h in handles:
        h.wait.assert_called_once()
