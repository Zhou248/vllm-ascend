from types import SimpleNamespace as NS
import torch
from vllm_ascend.models.deepseek_v41.compact_layer_graphs import CompactGraphBucket, CompactLayerGraphs


def test_static_inputs_are_refreshed_and_returned_mix_is_owned(monkeypatch):
    graph = object.__new__(CompactLayerGraphs)
    graph.hidden = torch.zeros(4, 2, 3)
    graph.mix = torch.zeros(4, 2)
    graph.attention_out = torch.zeros(4, 3)
    monkeypatch.setattr(torch.npu, "graph_pool_handle", lambda: object())
    graph.bucket = CompactGraphBucket()
    graph.report_first_replay = False
    stream = object()
    monkeypatch.setattr(torch.npu, "current_stream", lambda _: stream)
    graph.attn = (torch.empty(4, 3),)
    graph.ffn = tuple(torch.empty_like(v) for v in (graph.hidden, graph.attention_out, graph.mix, graph.mix, graph.mix))

    def attention_piece():
        graph.attn[0].copy_(graph.hidden.sum(1) + graph.mix.sum(1, keepdim=True))

    def ffn_piece():
        h, x, _, _, mix = graph.ffn
        h.copy_(graph.hidden)
        x.copy_(graph.attention_out)
        mix.copy_(graph.mix + 1)

    graph.attn_graph = NS(replay=attention_piece)
    graph.ffn_graph = NS(replay=ffn_piece)
    graph.layer = NS(self_attn=lambda positions, x, scaling: x + positions[:, None],
                     mlp=lambda x, input_ids, already_sequence_parallel: x + input_ids[:, None],
                     hc_post=lambda x, residual, post, comb: residual + x[:, None])
    pos = torch.arange(4)
    ids = 2 * pos
    history = []
    for v in (1., 7.):
        h = graph.hidden.new_full(graph.hidden.shape, v)
        m = graph.mix.new_full(graph.mix.shape, v)
        assert graph.supports(h, m)
        y, mix = graph.run(pos, h, m, ids)
        torch.testing.assert_close(y, h + (h.sum(1) + m.sum(1, keepdim=True) + (pos + ids)[:, None])[:, None])
        history.append(mix)
    torch.testing.assert_close(history[0], torch.full_like(graph.mix, 2))
    torch.testing.assert_close(history[1], torch.full_like(graph.mix, 8))
    assert not graph.supports(graph.hidden[:2], graph.mix[:2])
    assert not graph.supports(graph.hidden.float(), None)
    assert not graph.supports(graph.hidden.double(), graph.mix)
    monkeypatch.setattr(torch.npu, "current_stream", lambda _: object())
    assert not graph.supports(graph.hidden, graph.mix)
