import ast
from pathlib import Path
from types import SimpleNamespace as N

import pytest
import torch

from vllm_ascend.host_submit_config import HostSubmitConfig
from vllm_ascend.ops.triton import draft_prepare as op


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("count", [0, 1, 28, 42, 112, 513, 2049])
@pytest.mark.parametrize("block", [32, 128, 127])
def test_slots(dtype, count, block):
    slots = (torch.arange(count, dtype=dtype) * 137) - 5
    original = slots.clone()
    out = op.try_fused_slot_coordinates(slots, block)
    physical = slots.clamp_min(0)
    ref = torch.stack((physical // block, physical % block), -1).to(torch.int32)
    ref.masked_fill_(~(slots >= 0).unsqueeze(-1), -1)
    assert out.dtype == torch.int32
    assert torch.equal(out, ref) and torch.equal(slots, original)


@pytest.mark.parametrize(
    "slots",
    [
        torch.tensor([-(2**63), -1, 0, 2**31, 2**40, 2**63 - 1], dtype=torch.int64),
        torch.tensor([-(2**31), -1, 0, 2**31 - 1], dtype=torch.int32),
    ],
)
def test_slot_integer_limits(slots):
    b = 128
    out = op.try_fused_slot_coordinates(slots, b)
    p = slots.clamp_min(0)
    ref = torch.stack((p // b, p % b), -1).to(torch.int32)
    ref.masked_fill_(~(slots >= 0).unsqueeze(-1), -1)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "rows,width,hc", [(0, 5120, 4), (1, 17, 1), (3, 127, 4), (28, 5120, 4), (42, 5120, 4), (112, 5120, 4), (5, 257, 8)]
)
def test_hc(dtype, rows, width, hc):
    torch.manual_seed(42)
    x = torch.randn(rows, width, dtype=dtype)
    saved = x.clone()
    expanded, mix = op.try_fused_hc_seed(x, hc)
    assert torch.equal(expanded, x.unsqueeze(1).repeat(1, hc, 1))
    ref = torch.zeros(rows, hc)
    ref[:, 0] = 1
    assert mix.dtype == torch.float32 and torch.equal(mix, ref) and torch.equal(x, saved)
    if rows:
        expanded.zero_()
        assert torch.equal(x, saved)


@pytest.mark.parametrize("kind", ["strided", "float", "rank", "block", "bool_block"])
def test_slots_fallback(kind):
    x = torch.arange(8, dtype=torch.int64)
    b = 128
    if kind == "strided":
        x = x[::2]
    if kind == "float":
        x = x.float()
    if kind == "rank":
        x = x.reshape(4, 2)
    if kind == "block":
        b = 0
    if kind == "bool_block":
        b = True
    assert op.try_fused_slot_coordinates(x, b) is None


@pytest.mark.parametrize("kind", ["strided", "integer", "rank", "hc", "zero_width"])
def test_hc_fallback(kind):
    x = torch.zeros(2, 8)
    hc = 4
    if kind == "strided":
        x = x[:, ::2]
    if kind == "integer":
        x = x.int()
    if kind == "rank":
        x = x.flatten()
    if kind == "hc":
        hc = 0
    if kind == "zero_width":
        x = torch.zeros(2, 0)
    assert op.try_fused_hc_seed(x, hc) is None


def method(name):
    p = Path(__file__).parent / "source/vllm_ascend/models/deepseek_v41/dspark.py"
    tree = ast.parse(p.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41DSparkModel")
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    env = dict(
        torch=torch, try_fused_slot_coordinates=op.try_fused_slot_coordinates, try_fused_hc_seed=op.try_fused_hc_seed
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(p), "exec"), env)
    return env[name], env


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("layout", ["linear", "coordinates", "packed", "empty"])
def test_real_kv_writer_path(enabled, layout):
    fn, env = method("_store_standard_swa_kv")
    calls = []
    packed = []
    env["scatter_cache_sk"] = lambda cache, slot, values: calls.append(slot.clone())
    slots = torch.tensor([-1, 0, 129], dtype=torch.int64)
    if layout == "coordinates":
        slots = torch.tensor([[-1, -1], [0, 0], [1, 1]], dtype=torch.int32)
    if layout == "empty":
        slots = torch.empty(0, dtype=torch.int64)
    attn = N(
        dsa_attn=N(swa_cache_layer=N(block_size=128, kv_cache=None)),
        packed_cache_ops=N(write_attention_cache=lambda *a, **kw: packed.append(a[1])) if layout == "packed" else None,
    )
    original = slots.clone()
    fn(N(fused_draft_prepare=enabled), torch.ones(3, 1, 4), slots, attn)
    if layout == "packed":
        assert len(packed) == 1 and packed[0] is slots and not calls
    elif layout == "empty":
        assert not calls
    else:
        assert torch.equal(calls[0], torch.tensor([[-1, -1], [0, 0], [1, 1]], dtype=torch.int32))
    assert torch.equal(slots, original)


def test_config_default_off_and_typed():
    assert HostSubmitConfig().fused_draft_prepare is False
    assert HostSubmitConfig(fused_draft_prepare=True).fused_draft_prepare is True
    with pytest.raises((TypeError, ValueError)):
        HostSubmitConfig(fused_draft_prepare="true")
