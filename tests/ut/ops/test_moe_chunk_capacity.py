# SPDX-License-Identifier: Apache-2.0
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.fused_moe import moe_comm_method as comm
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEFusedExpertsInput
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.ops.fused_moe.moe_ffn_chunking import mega_moe_chunk_rows, run_bounded_mega_moe


def payload(n, mask=True):
    x = torch.arange(n * 3).view(n, 3).float()
    return MoEFusedExpertsInput(
        hidden_states=x,
        topk_weights=torch.ones(n, 8),
        topk_ids=torch.arange(8).repeat(n, 1),
        routing=MoeRouterInput(None, 0, torch.arange(n) % 3 != 1 if mask else None, False, x[:, 0]),
        weights=None,
        quant=None,
    )


@pytest.mark.parametrize("size,limit,expected", [(128, 32768, 128), (1024, 32768, 256), (4096, 0, 2243), (4, 129, 1)])
def test_rows(size, limit, expected):
    assert mega_moe_chunk_rows(size, 2243, 16, 8, limit) == expected


@pytest.mark.parametrize("args", [(0, 32, 1, 1, 0), (32, 32, 16, 8, 127), (1, 1, 1, 1, -1)])
def test_invalid(args):
    with pytest.raises(ValueError):
        mega_moe_chunk_rows(*args)


@pytest.mark.parametrize("cap,expected", [(0, (2243, 32768)), (128, (128, 16384))])
def test_buffer_params(monkeypatch, cap, expected):
    monkeypatch.setattr(comm, "get_ascend_config", lambda: SimpleNamespace(mega_moe_max_tokens=32768))
    dispatch = Mock(spec=comm.TokenDispatcherWithMC2)
    dispatch.global_bs, dispatch.max_num_tokens_per_rank, dispatch.ep_world_size = 0, 2243, 16
    cfg = SimpleNamespace(experts_per_token=8, num_experts=256, hidden_dim=6144, intermediate_size_per_partition=2048)
    obj = SimpleNamespace(_mega_chunk_rows=cap, token_dispatcher=dispatch, moe_config=cfg)
    params = comm.FusedMC2CommImpl.mega_moe_buffer_params(obj, 0, torch.int8)
    assert (params["num_max_tokens_per_rank"], params["max_recv_token_num"]) == expected


@pytest.mark.parametrize("n,peer", [(0, 0), (0, 1908), (1, 129), (127, 128), (128, 128), (129, 120), (1908, 1908)])
@pytest.mark.parametrize("mask", [True, False])
def test_bounded_mega_moe(monkeypatch, n, peer, mask):
    sizes = []
    obj = payload(n, mask)
    group = SimpleNamespace(world_size=16, cpu_group=object())

    def agree(x, **kwargs):
        assert kwargs["group"] is group.cpu_group
        x[0] = max(peer, n)

    def run(chunk):
        sizes.append(len(chunk.hidden_states))
        assert 1 <= sizes[-1] <= 128
        active = chunk.routing.mc2_mask
        assert torch.equal(chunk.routing.pertoken_scale, chunk.hidden_states[:, 0])
        out = chunk.hidden_states * active[:, None]
        return comm.FusedExpertsResult(routed_out=out, expert_tokens=active.sum().reshape(1))

    monkeypatch.setattr(torch.distributed, "all_reduce", agree)
    result = run_bounded_mega_moe(obj, 128, group, 8, run)
    active = obj.routing.mc2_mask if mask else torch.ones(n, dtype=torch.bool)
    assert torch.equal(result.routed_out, obj.hidden_states * active[:, None])
    assert result.expert_tokens.tolist() == [active.sum().item()]
    assert sum(sizes) == max(n, peer, 1)
    assert len(sizes) == max(1, (max(n, peer) + 127) // 128)


def test_rank_rejects_unsafe_fallback(monkeypatch):
    group = SimpleNamespace(world_size=16, cpu_group=object())
    run = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda x, **kw: x.fill_(1))
    with pytest.raises(ValueError, match="all ranks"):
        run_bounded_mega_moe(payload(1908), 128, group, 8, run)
    run.assert_not_called()


def test_integration_uses_bounded_dispatch(monkeypatch):
    group = SimpleNamespace(world_size=16, cpu_group=object())
    monkeypatch.setattr(comm, "get_mc2_group", lambda: group)
    monkeypatch.setattr(comm, "_EXTRA_CTX", SimpleNamespace(use_mega_moe=True))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kw: None)
    sizes = []
    counter = torch.zeros(1, dtype=torch.int32)

    def once(chunk, method, *, chunked=False):
        assert chunked and method == "w4a8"
        sizes.append(len(chunk.hidden_states))
        counter.fill_(len(chunk.hidden_states))
        return comm.FusedExpertsResult(routed_out=chunk.hidden_states * 2, expert_tokens=counter)

    obj = SimpleNamespace(
        _mega_chunk_rows=128,
        lora_context=None,
        moe_config=SimpleNamespace(experts_per_token=8),
        _fused_experts_once=once,
    )
    data = payload(1908)
    result = comm.MoECommMethod.fused_experts(obj, data, "w4a8")
    assert torch.equal(result.routed_out, data.hidden_states * 2)
    assert result.expert_tokens.tolist() == [1908]
    assert len(sizes) == 15 and max(sizes) == 128


def test_config_rejects_unsafe_modes(monkeypatch):
    from vllm_ascend.ascend_config import AscendConfig

    config = partial(AscendConfig, sparse_kv_offload_config=SimpleNamespace(enabled=False))
    assert not config().release_pcp_sampling_hidden_states
    assert not config().enable_mega_moe_chunk_capacity
    for ffn, mode in [(False, 2), (True, 1), (True, 3)]:
        with pytest.raises(ValueError, match="requires enable_ffn_chunking"):
            config(enable_ffn_chunking=ffn, enable_mega_moe_chunk_capacity=True, enable_fused_mc2=mode)
    monkeypatch.setattr("vllm_ascend.ascend_config.importlib.util.find_spec", lambda name: object())
    cfg = config(
        enable_ffn_chunking=True,
        enable_fused_mc2=2,
        enable_mega_moe_chunk_capacity=True,
        release_pcp_sampling_hidden_states=True,
        ffn_chunk_size=128,
        mega_moe_max_tokens=32768,
    )
    assert cfg.enable_mega_moe_chunk_capacity and cfg.release_pcp_sampling_hidden_states
