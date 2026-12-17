# SPDX-License-Identifier: Apache-2.0
"""PCP stage contracts using real v0.34 metadata and CPU operator substitutes."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.attention import indexer as ix
from vllm_ascend.attention import sfa_v1 as sf
from vllm_ascend.attention.sfa_chunking import map_token_chunks


def metadata(n=7):
    starts = torch.tensor([0, 2, 2, n], dtype=torch.int32)
    seq = torch.tensor([9, 0, 25], dtype=torch.int32)
    slots = torch.arange(16)
    common = dict(
        num_actual_tokens=n,
        seq_lens=seq,
        query_start_loc=starts,
        cum_query_lens=starts[1:],
        block_table=torch.tensor([[3], [5], [7]]),
        cos=torch.arange(8)[:, None],
        sin=torch.zeros(8, 1),
        uses_pcp_sharded_layout=True,
    )
    main = sf.AscendSFAMetadata(
        **common,
        seq_lens_cpu=seq,
        slot_mapping=slots[:8],
        num_input_tokens=8,
        pcp_slot_mapping=slots,
        pcp_has_global_prefill=True,
        chunk_starts_cpu=starts,
        pcp_prolog_local_slots=slots[8:],
        pcp_prolog_global_slots=slots,
        num_prefills=2,
    )
    index = ix.AscendSFAIndexerMetadata(
        **common,
        slot_mapping=slots,
        actual_seq_lengths_key=seq,
        actual_seq_lengths_query=starts[1:],
        cache_scatter_indices=torch.stack((slots, slots), 1),
    )
    return main, index


@pytest.mark.parametrize("n", [0, 1, 3, 4, 7, 8, 1025, 1875])
def test_join_quantized_results(n):
    x = torch.arange(n)
    y, (q, scale), empty = map_token_chunks(
        n, 3 if n < 10 else 1024, lambda r: (x[r], (x[r].to(torch.int8), x[r].float()), None)
    )
    assert torch.equal(x, y) and torch.equal(q, x.to(torch.int8)) and torch.equal(scale, x.float()) and empty is None


@pytest.mark.parametrize("compute,live", [(True, 7), (False, 7), (False, 0), (True, 0)])
def test_indexer_causal_views_and_cache_order(monkeypatch, compute, live):
    main, meta = metadata()
    meta = replace(meta, pcp_chunk_size=3, pcp_query_starts_cpu=main.chunk_starts_cpu, num_actual_tokens=live)
    backend = ix.AscendSFAIndexerBackend.__new__(ix.AscendSFAIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.use_pcp = backend.enable_sparse_li_c8 = True
    backend._sharded_dcp = backend.enable_sparse_li_c4 = backend.use_torch_npu_lightning_indexer = False
    backend.topk_tokens = 1
    backend.k_cache = SimpleNamespace(kv_cache=(None, None))
    x = torch.arange(8).view(-1, 1)
    writes = []

    def gather(k, s, m):
        assert torch.equal(k, x) and torch.equal(s, x + 1)
        return k.repeat(2, 1), s.repeat(2, 1), m.slot_mapping

    backend._gather_cache_inputs = MagicMock(side_effect=gather)
    backend.forward_k = lambda h, c, s: (h, h + 1, h + 2)

    def write(k, s, slots, indices):
        assert torch.equal(k[:, 0], slots % 8) and torch.equal(s, k + 1)
        assert torch.equal(indices[:, 0], slots)
        writes.extend(slots.tolist())

    backend.write_cache = write

    def query(h, q, c, s):
        assert torch.equal(q[0], h) and torch.equal(q[1], h + 5) and torch.equal(h, c)
        return h, h + 1, h.shape

    backend._forward_q = query
    calls = []

    def select(q, scale, shape, w, cache, ks, ss, view, ends, seq, *args, **kwargs):
        assert writes == list(range(16)) and torch.equal(w, q + 2)
        calls.append((view.block_table[:, 0].tolist(), ends.tolist(), seq.tolist()))
        return q[:, None, :]

    monkeypatch.setattr(ix.DeviceOperator, "indexer_select_post_process", select)
    out = backend.forward(x, (x, x + 5), x, meta, compute_topk=compute)
    backend._gather_cache_inputs.assert_called_once()
    assert writes == list(range(16))
    if compute and live:
        assert calls == [([3, 7], [2, 3], [9, 21]), ([7], [3], [24]), ([7], [1], [25])]
        assert out.flatten().tolist() == list(range(7)) + [-1]
    else:
        assert not calls and out is None


@pytest.mark.parametrize("kind", [sf.PreprocessType.NATIVE, sf.PreprocessType.PROLOG_V3, sf.PreprocessType.MLAPO])
@pytest.mark.parametrize("share", ["producer", "consumer", "mtp"])
@pytest.mark.parametrize("inner", [False, True])
def test_pcp_forward_collectives_and_shared_topk(monkeypatch, kind, share, inner):
    main, idx = metadata()
    x = torch.arange(8).view(8, 1).float()
    impl = sf.AscendSFAImpl.__new__(sf.AscendSFAImpl)
    impl.has_indexer = True
    impl._is_mtp_layer = share == "mtp"
    impl.indexer = MagicMock()
    impl.skip_topk = share != "producer"
    impl.use_index_cache = True
    impl.topk_indices_buffer = torch.arange(8).view(-1, 1)
    impl.pcp_enabled = True
    impl.is_pcp_decode_sharded = False
    impl.pcp_stage_size = 3
    impl.enable_sparse_sfa_turboquant = impl.enable_attn_chunk = impl._decode_o_proj_out = False
    impl.enable_sparse_sfa_c8 = True
    impl.enable_attn_chunk = inner
    impl.attn_chunk_size = 3
    impl.verify_attn_chunk = False
    impl._attn_chunk_diag_logged = True
    impl.local_num_heads = impl.v_head_dim = 1
    monkeypatch.setattr(sf, "_attn_chunk_rank0", lambda: False)
    impl.g_proj = impl.layerwise_kv_cache_hook = None
    impl.layer_name = "layer"
    impl.qk_rope_head_dim = impl.q_lora_rank = impl.kv_lora_rank = 1
    impl.preprocess_type = kind
    impl.q_a_layernorm = lambda q: q
    impl._compose_sfa_kv_cache = lambda cache: cache
    impl._get_indexer_attn_metadata = lambda: idx if impl.runtime_has_indexer else None
    impl.o_proj = MagicMock(side_effect=lambda t: (t * 2, None))
    impl._parallel_o_proj = SimpleNamespace(
        batch=MagicMock(return_value=nullcontext()),
        uses_full_weight=True,
        all_gather_weights=MagicMock(),
        forward=impl._project_o_proj_full,
    )
    impl._sync_pcp_kv_cache = MagicMock()
    impl._execute_sparse_flash_attention_process = lambda q, pe, cache, top, md, *args: q + top.view(-1, 1)
    impl._v_up_proj = lambda raw: raw
    monkeypatch.setattr(sf, "wait_for_kv_layer_from_connector", MagicMock())
    monkeypatch.setattr(sf, "maybe_save_kv_layer_to_connector", MagicMock())
    monkeypatch.setattr(sf, "notify_kv_cache_written", MagicMock())
    monkeypatch.setattr(sf, "attention_transfer_window", nullcontext)
    projected = []

    def prolog(hidden_states, slot_mapping, cos, **kwargs):
        assert torch.equal(hidden_states, cos) and torch.equal(slot_mapping, cos[:, 0] + 8)
        projected.append(len(cos))
        return hidden_states, hidden_states, cos, (cos, cos + 1)

    impl._sfa_preprocess_mlapo = impl._sfa_preprocess_prolog_v3 = prolog
    impl.fused_qkv_a_proj = lambda t: (t.repeat(1, 3), None)
    impl._q_proj_and_k_up_proj = lambda q: (q, q)

    def rope(pe, c, s):
        projected.append(len(pe))
        return pe

    impl.rope_single = rope
    monkeypatch.setattr(sf, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    gather = MagicMock(side_effect=lambda t, group: (torch.cat([t, t]), None))
    monkeypatch.setattr(sf, "all_gather_async", gather)
    impl._exec_kv_local = lambda kv, c, s, cache, slots, meta: (kv, kv, c)
    impl._store_packed_kv_cache = MagicMock()

    def indexer(h, q, k, m, compute_topk):
        assert m.pcp_chunk_size == 3 and idx.pcp_chunk_size == 0
        assert compute_topk == (share == "producer")
        if isinstance(q, tuple):
            assert torch.equal(q[1], x + 1)
        return x[:, None, :] if compute_topk else None

    impl.indexer.side_effect = indexer
    result = impl.forward("layer", x, (x,), main, output=torch.empty_like(x))
    assert torch.equal(result[:7], x[:7] * 4)
    if inner:
        assert result[7].item() == 0
    assert projected == [3, 3, 2]
    assert impl.indexer.call_count == int(share != "consumer")
    impl._parallel_o_proj.batch.assert_called_once()
    impl._parallel_o_proj.all_gather_weights.assert_called_once()
    assert impl.o_proj.call_count == 3
    if kind == sf.PreprocessType.NATIVE:
        assert gather.call_count == 3
        slots = torch.cat([call.args[4] for call in impl._store_packed_kv_cache.call_args_list])
        assert torch.equal(slots, main.pcp_slot_mapping)
    else:
        impl._sync_pcp_kv_cache.assert_called_once()


@pytest.mark.parametrize("replicated", [0, 2])
@pytest.mark.parametrize("world", [2, 16])
def test_native_gather_replicated_prefix_tiled_once(monkeypatch, replicated, world):
    main, _ = metadata()
    main.num_decode_tokens = replicated
    slots = torch.arange(8 * world)
    main.pcp_slot_mapping = slots
    impl = sf.AscendSFAImpl.__new__(sf.AscendSFAImpl)
    impl.pcp_stage_size = 3
    impl.qk_rope_head_dim = 1
    impl.enable_sparse_sfa_turboquant = impl.is_pcp_decode_sharded = False
    impl.enable_sparse_sfa_c8 = impl.pcp_enabled = True
    impl.layerwise_kv_cache_hook = None
    monkeypatch.setattr(sf, "get_pcp_group", lambda: SimpleNamespace(world_size=world))

    def gather(x, group):
        return torch.cat([x + 8 * i for i in range(world)]), None

    monkeypatch.setattr(sf, "all_gather_async", gather)
    impl._exec_kv_local = lambda kv, c, s, cache, addr, meta: (kv, c, s)
    seen = []

    def store(k, c, s, cache, addr, meta):
        assert 0 < len(addr) <= 3 and torch.equal(k[:, 0], addr) and torch.equal(k, c)
        seen.extend(addr.tolist())

    impl._store_packed_kv_cache = store
    impl.exec_kv(main.cos, main.cos, main.sin, (), slots, main, defer_wait=True)()
    assert seen == list(range(replicated)) + slots.view(world, 8)[:, replicated:].flatten().tolist()


@pytest.mark.parametrize(
    "field,value",
    [
        ("pcp_has_global_prefill", False),
        ("uses_pcp_sharded_layout", False),
        ("chunk_starts_cpu", None),
        ("cos", None),
        ("sin", torch.empty(2)),
        ("num_input_tokens", 4),
    ],
)
def test_pcp_ineligible_steps_retain_original_path(field, value):
    main, _ = metadata()
    impl = sf.AscendSFAImpl.__new__(sf.AscendSFAImpl)
    impl.pcp_stage_size = 3
    impl.layerwise_kv_cache_hook = None
    impl.enable_sparse_sfa_turboquant = False
    assert impl._pcp_stage_limit(replace(main, **{field: value})) == 0
