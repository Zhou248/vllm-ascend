# SPDX-License-Identifier: Apache-2.0
"""CPU equivalence of full-row and compact CED activation transport."""

from contextlib import nullcontext
from types import SimpleNamespace as N

import pytest
import torch
from vllm.sequence import IntermediateTensors

from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers as Layer
from vllm_ascend.sawtooth.pp_handler import copy_stage_inputs
from vllm_ascend.worker.v2 import saw_ced_carry as ced
from vllm_ascend.worker.v2.sawtooth_graph import stage_output_to_lease


def layer(cls, rows, width):
    def run(x, m, p, ids):
        return (x * 2 + p[:, None, None] + 13, m + ids[:, None] + 3, x.mean(dim=1))

    obj = cls(4, run, [])
    obj.num_actual_rows = len(rows)
    obj.num_padded_rows = width
    obj.rows = torch.tensor(rows, dtype=torch.long)
    obj.context_factory = nullcontext
    obj.start_layer = 21
    return obj


@pytest.mark.parametrize("rows", [[], [0], [15], [0, 3, 9, 15], [5, 11], [2, 4, 5]])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compact_and_full_are_equal(rows, dtype):
    width = 4
    x = torch.arange(16 * 2 * 4, dtype=dtype).reshape(16, 2, 4)
    m = torch.arange(16 * 2, dtype=torch.float32).reshape(16, 2)
    p = torch.arange(16, dtype=torch.int64)
    ids = (p + 50).int()
    args = (x, m, p, ids)
    orig = layer(Layer, rows, width)(*args)
    expected = layer(Layer, rows, width)(*orig[:2], p, ids)
    l2 = layer(Layer, rows, width)
    with ced.active_carry(ced.Carry(l2, 2, width)):
        packed = l2(*args)
    assert l2._ced_carry is None and torch.equal(packed[2], orig[2])
    full = dict(hidden_states=packed[0], pre_mix=packed[1], aux=packed[2], cache=p + 1, sawtooth_token_ids=ids)
    buffers = {k: torch.full_like(t, -1) for k, t in full.items()}
    wire = ced.prefix_views(buffers, width)
    assert list(wire) == list(full)
    stage_output_to_lease(IntermediateTensors(ced.prefix_views(full, width)), IntermediateTensors(wire))
    assert torch.all(buffers["hidden_states"][width:] == -1)
    assert not wire["hidden_states"][len(rows) :].count_nonzero()
    for k in ("aux", "cache", "sawtooth_token_ids"):
        assert wire[k].shape == full[k].shape and torch.equal(wire[k], full[k])
    nxt = copy_stage_inputs(
        IntermediateTensors({k: torch.empty_like(t) for k, t in full.items()}), IntermediateTensors(wire), 16
    )
    l3 = layer(Layer, rows, width)
    with ced.active_carry(ced.Carry(l3, 3, width)):
        got = l3(nxt["hidden_states"], nxt["pre_mix"], p, nxt["sawtooth_token_ids"])
    assert all(torch.equal(a, b) for a, b in zip(got, expected))
    assert all(torch.equal(a, b) for a, b in zip(l3(*orig[:2], p, ids), expected))


def inputs(counts=(4096, 8192)):
    ts = [N(rank=i, ced_window=128, config=N(parallel_config=N(prefill_context_parallel_size=4))) for i in (0, 1)]
    steps = {
        i: N(async_spec=False, num_speculative_tokens=0, max_pending_rollback=0, token_start=97, token_end=97 + x)
        for i, x in enumerate(counts)
    }
    out = N(
        sawtooth_execution=N(round_id=1),
        sawtooth_request_steps=steps,
        scheduled_spec_decode_tokens={},
        num_scheduled_tokens=dict(enumerate(counts)),
        total_num_scheduled_tokens=sum(counts),
    )
    state = N(layers=object(), keeps_rows=[False] * len(counts))
    runner = N(
        decode_query_len=6,
        req_states=N(req_id_to_index={i: i for i in steps}, prefill_len=N(np=[100352] * len(counts))),
        sawtooth_runtime=N(stages={1: N(model_state=N(decoder_replay_state=state))}),
    )
    return ts, out, runner, state


@pytest.mark.parametrize(
    "counts,expected",
    [
        ((16384,), 128),
        ((4096, 8192), 256),
        ((4096, 9), 137),
        ((2974,), 128),
        ((512,), 0),
        ((128,), 0),
        ((64, 64), 0),
        ((6, 16378), 0),
        ((1, 9000), 0),
    ],
)
def test_both_peers(counts, expected):
    ts, o, r, _ = inputs(counts)
    plans = [ced.plan_carry(t, o, r, (sum(counts) + 3) // 4) for t in ts]
    assert [(p.width if p else 0) for p in plans] == [expected] * 2
    if expected:
        assert [p.group for p in plans] == [2, 3]


@pytest.mark.parametrize(
    "reason", ["keeps", "rollback", "decode", "draft", "short", "wrong_group", "malformed", "disabled", "pending"]
)
def test_no_compact(reason):
    ts, o, r, s = inputs()
    if reason == "keeps":
        s.keeps_rows[1] = True
    if reason == "rollback":
        o.sawtooth_request_steps[0].max_pending_rollback = 5
    if reason == "decode":
        r.req_states.prefill_len.np[1] = 16
    if reason == "draft":
        o.scheduled_spec_decode_tokens[1] = [1, 2]
    if reason == "pending":
        o.sawtooth_request_steps[0].async_spec = True
    if reason == "wrong_group":
        o.sawtooth_execution.round_id = 0
    if reason == "malformed":
        o.sawtooth_request_steps[1].token_end += 1
    if reason == "disabled":
        ts[0].ced_window = 0
    assert ced.plan_carry(ts[0], o, r, 250 if reason == "short" else 3072) is None


def test_scope_guards():
    active_layer = layer(Layer, [1, 2], 4)
    for width in (1, 3, 5):
        with pytest.raises(RuntimeError), ced.active_carry(ced.Carry(active_layer, 2, width)) as _:
            active_layer._ced_carry.check(active_layer)
        assert active_layer._ced_carry is None
    with pytest.raises(RuntimeError), ced.active_carry(ced.Carry(active_layer, 2, 4)):
        pass
    with pytest.raises(RuntimeError), ced.active_carry(ced.Carry(active_layer, 2, 4)):
        active_layer._ced_carry.check(active_layer)
        active_layer._ced_carry.check(active_layer)
    with (
        pytest.raises(RuntimeError),
        ced.active_carry(ced.Carry(active_layer, 2, 4)),
        ced.active_carry(ced.Carry(active_layer, 3, 4)),
    ):
        pass
    assert active_layer._ced_carry is None
    with pytest.raises(ValueError):
        ced.prefix_views(dict(hidden_states=torch.ones(2), pre_mix=torch.ones(2)), 3)


@pytest.mark.parametrize("wrap", [True, False])
@pytest.mark.parametrize("peer", [128, 64, 0])
def test_bootstrap(wrap, peer, monkeypatch):
    parallel = N(
        pipeline_parallel_size=2,
        prefill_context_parallel_size=4,
        tensor_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        use_ubatching=False,
    )
    cfg = N(
        parallel_config=parallel,
        cache_config=N(swa_bounded_replay=True),
        lora_config=None,
        speculative_config=N(
            method="dspark", enable_adaptive_verification=False, num_speculative_tokens_per_batch_size=None
        ),
    )
    stages = [N(start_layer=a, end_layer=b) for a, b in zip([0, 10, 20, 32], [10, 20, 32, 40])]
    plan = N(stages=stages, num_groups=4)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def gather(peers, local, group):
        peers[0].copy_(local)
        peers[1].fill_(peer)

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    for rank in [0, 1]:
        replay = layer(Layer, [0], 4)
        replay.start_layer = 21 if rank == 0 else 32
        replay.window = 128
        decoder = N(
            stage_replays={2 + rank: ("decoder", replay)},
            use_sequence_parallel=False,
            config=N(kv_source_layer_ids=[2, 8, 14, 20]),
        )
        owner = N(model=decoder)
        model = N(language_model=owner) if wrap else owner
        t = N(size=2, config=cfg, plan=plan, rank=rank, pp=N(cpu_group=object()))
        assert ced.negotiate_window(model, t) == (128 if peer == 128 else 0)
        replay.write_batch_kv = lambda *_: None
        assert ced.negotiate_window(model, t) == 0
