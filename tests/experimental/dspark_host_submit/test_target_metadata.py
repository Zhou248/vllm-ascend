import pytest
import torch

from vllm_ascend.host_submit_config import HostSubmitConfig
from vllm_ascend.ops.triton import target_metadata_prepare as op


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [0, 1, 17, 257, 1025])
@pytest.mark.parametrize("ratio", [1, 2, 4, 128])
@pytest.mark.parametrize("skip", [False, True])
def test_slots(dtype, n, ratio, skip):
    s = torch.arange(n, dtype=dtype) * 3 - 5
    pos = torch.arange(n, dtype=dtype)
    q = torch.tensor([0, max(0, n - 3)], dtype=dtype)
    base = torch.full((n + 2, 4), -777, dtype=dtype)
    o = base[:n, :2]
    flat = torch.full((n,), -777, dtype=dtype)
    if n:
        op._target_slots[((n + 255) // 256,)](s, pos, q, o, flat, n, 1, n, ratio, 128, ratio == 2, True, skip, 4, 256)
    active = s.clone()
    if ratio != 1:
        active = torch.where((active >= 0) & ((active + 1) % ratio == 0), active // ratio, -1)
    valid = active >= 0
    if ratio == 2:
        valid = valid & (torch.arange(n) < q[1]) & (pos.remainder(2) == 1)
        if skip:
            valid.zero_()
    physical = active.clamp_min(0)
    ref = torch.stack((torch.where(valid, physical // 128, -1), torch.where(valid, physical % 128, -1)), 1)
    assert torch.equal(o, ref)
    assert torch.equal(flat, torch.where(valid, active, -1))
    assert (base[:, 2:] == -777).all() and (base[n:] == -777).all()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "nr,nt,actual,tokens", [(1, 0, 0, 0), (1, 1, 1, 1), (4, 33, 3, 29), (16, 257, 15, 249), (64, 1025, 64, 1024)]
)
@pytest.mark.parametrize("skip", [False, True])
def test_ring(dtype, nr, nt, actual, tokens, skip):
    q = torch.linspace(0, nt, nr + 1).to(dtype)
    lens = torch.arange(nr, dtype=dtype) * 9 + 20
    pos = torch.arange(nt, dtype=dtype)
    bt = torch.arange(nr * 3, dtype=dtype).reshape(nr, 3)
    ring = torch.full((5, nr + 3), -777, dtype=dtype)
    mask = torch.zeros(nt, dtype=torch.bool)
    src = torch.full((nt,), -777, dtype=dtype)
    op._target_ring[((max(nr, nt) + 255) // 256,)](
        q, lens, pos, bt, ring, mask, src, nr, nt, actual, tokens, skip, 3, nr + 3, 256
    )
    starts = q[:-1].int()
    ends = q[1:].int()
    used = (ends.clamp_max(tokens) - starts).clamp_min(0)
    used = torch.where(torch.arange(nr) < actual, used, 0)
    if skip:
        used.zero_()
    ref = torch.stack(
        ((lens - (ends - starts)).clamp_min(0), used, starts, starts, torch.where(used > 0, bt[:, 0], 0))
    ).to(dtype)
    complete = (pos.remainder(2) == 1) & (torch.arange(nt) < q[actual].clamp_max(tokens))
    if skip:
        complete.zero_()
    assert torch.equal(ring[:, :nr], ref) and (ring[:, nr:] == -777).all()
    assert torch.equal(mask, complete)
    assert torch.equal(src, torch.where(complete, pos - 1, 0))


def test_default_off_and_cpu_fallback():
    assert not HostSubmitConfig().fused_target_metadata
    s = torch.arange(4)
    assert not op.try_target_slots(
        s,
        s,
        s,
        torch.zeros(4, 2, dtype=torch.int64),
        s,
        actual=1,
        tokens=4,
        ratio=1,
        block_size=128,
        c2=False,
        skip=False,
    )


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("ratio", [1, 2, 128])
def test_wrapper_mixed_dtypes(monkeypatch, skip, ratio):
    monkeypatch.setattr(op, "_ints", lambda *xs: all(x.dtype in (torch.int32, torch.int64) for x in xs))
    n = 37
    s = torch.arange(n, dtype=torch.int64)
    q = torch.tensor([0, 25], dtype=torch.int32)
    pos = s.clone()
    coord = torch.full((n, 2), -777, dtype=torch.int32)
    flat = torch.empty_like(s)
    assert op.try_target_slots(
        s, pos, q, coord, flat, actual=1, tokens=n, ratio=ratio, block_size=128, c2=ratio == 2, skip=skip
    )
    active = s if ratio == 1 else torch.where((s + 1) % ratio == 0, s // ratio, -1)
    valid = active >= 0
    if ratio == 2:
        valid &= (s < 25) & (pos % 2 == 1)
        if skip:
            valid.zero_()
    assert torch.equal(flat, torch.where(valid, active, -1))
    assert torch.equal(coord[:, 0], torch.where(valid, active.clamp_min(0) // 128, -1).int())
    assert torch.equal(coord[:, 1], torch.where(valid, active.clamp_min(0) % 128, -1).int())


def test_wrapper_ring_and_strided_fallback(monkeypatch):
    monkeypatch.setattr(op, "_ints", lambda *xs: all(x.dtype in (torch.int32, torch.int64) for x in xs))
    q = torch.tensor([0, 4, 8], dtype=torch.int32)
    lengths = torch.tensor([20, 30], dtype=torch.int32)
    p = torch.arange(8, dtype=torch.int64)
    bt = torch.arange(8, dtype=torch.int32).reshape(2, 4)
    r = torch.full((5, 2), -7, dtype=torch.int64)
    m = torch.zeros(8, dtype=torch.bool)
    src = torch.empty_like(p)
    assert op.try_target_ring(q, lengths, p, bt, r, m, src, num_reqs=2, num_tokens=8, actual=1, tokens=7, skip=False)
    assert torch.equal(r, torch.tensor([[16, 26], [4, 0], [0, 4], [0, 4], [0, 0]]))
    assert torch.equal(m, torch.tensor([False, True, False, True, False, False, False, False]))
    snapshot = r.clone()
    assert not op.try_target_ring(
        q, lengths, p[::2], bt, r, m, src, num_reqs=2, num_tokens=4, actual=1, tokens=4, skip=False
    )
    assert torch.equal(r, snapshot)
