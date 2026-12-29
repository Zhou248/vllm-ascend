from types import SimpleNamespace as N

import pytest
import torch
from test_draft_prepare import method

from vllm_ascend.ops.triton import draft_prepare as op


@pytest.mark.parametrize("rows,hc", [(1, 4), (28, 4), (42, 4)])
def test_bfloat16_exact(rows, hc):
    # Includes all BF16 bit patterns: copy semantics preserve NaN payloads too.
    bits = torch.arange(rows * 5120, dtype=torch.int32).to(torch.int16).reshape(rows, 5120)
    hidden = bits.view(torch.bfloat16)
    out, mix = op.try_fused_hc_seed(hidden, hc)
    assert torch.equal(out.view(torch.int16), bits.unsqueeze(1).repeat(1, hc, 1))
    ref = torch.zeros(rows, hc)
    ref[:, 0] = 1
    assert torch.equal(mix, ref)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_model_hc_integration(enabled, sequence_parallel):
    fn, env = method("forward")
    env["envs"] = N(VLLM_MOE_SKIP_PADDING=False)
    env["sp_shard"] = lambda x: x[: len(x) // 2]
    env["sp_all_gather"] = lambda x: torch.cat([x, x], dim=0)
    seen = []

    class Layer:
        def __call__(self, pos, hidden, mix, **kwargs):
            seen.append((hidden.clone(), mix.clone()))
            return hidden, mix

        def hc_collapse(self, hidden, mix):
            return hidden[:, 0]

    x = torch.arange(8 * 17, dtype=torch.float32).reshape(8, 17)
    model = N(
        embed_tokens=lambda ids: x,
        use_sequence_parallel_moe=sequence_parallel,
        hc_mult=4,
        layers={"a": Layer()},
        fused_draft_prepare=enabled,
    )
    result = fn(model, torch.arange(8), torch.arange(8))
    expected = x[:4] if sequence_parallel else x
    assert torch.equal(seen[0][0], expected.unsqueeze(1).repeat(1, 4, 1))
    ref = torch.zeros(len(expected), 4)
    ref[:, 0] = 1
    assert torch.equal(seen[0][1], ref)
    assert torch.equal(result, torch.cat([expected, expected]) if sequence_parallel else expected)


def test_no_cross_call_alias():
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    a, am = op.try_fused_hc_seed(x, 4)
    b, bm = op.try_fused_hc_seed(x + 1, 4)
    assert a.data_ptr() != b.data_ptr() and am.data_ptr() != bm.data_ptr()
    assert torch.equal(a, x.unsqueeze(1).repeat(1, 4, 1))
