# SPDX-License-Identifier: Apache-2.0
"""CPU checks of real PCP chunk geometry and orchestration, without NPU imports.

Only platform imports, metadata kernels and attention operators are replaced.
Reference attention independently uses absolute token positions and a causal
window; it does not reconstruct the candidate's chunk algorithm.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = ROOT / "vllm_ascend/attention/dsa_pcp_chunking.py"
spec = importlib.util.spec_from_file_location("pcp_chunk_geometry_under_test", HELPER_PATH)
helper = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = helper
spec.loader.exec_module(helper)


class Common(SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(
            **{
                "_seq_lens_cpu": None,
                "positions_cpu": None,
                "seq_lens_cpu_upper_bound": None,
                "is_prefilling": None,
                **kwargs,
            }
        )


def common_metadata(lengths, histories, request_ids=None, padding=0):
    lengths = torch.tensor(lengths, dtype=torch.int32)
    histories = torch.tensor(histories, dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).int()))
    n = int(offsets[-1])
    request_ids = list(range(len(lengths))) if request_ids is None else request_ids
    positions = torch.cat([torch.arange(int(h), int(h + n)) for h, n in zip(histories, lengths)])
    slots = torch.cat([p + rid * 100000 for p, rid in zip(positions.split(lengths.tolist()), request_ids)])
    return Common(
        query_start_loc=offsets.clone(),
        query_start_loc_cpu=offsets,
        seq_lens=histories + lengths,
        seq_lens_cpu=histories + lengths,
        _seq_lens_cpu=histories + lengths,
        seq_lens_cpu_upper_bound=histories + lengths + 9,
        num_computed_tokens_cpu=histories,
        num_reqs=len(lengths),
        num_actual_tokens=n,
        num_input_tokens=n + padding,
        max_query_len=int(lengths.max()) if len(lengths) else 0,
        max_seq_len=int((histories + lengths).max()) if len(lengths) else 0,
        block_table_tensor=torch.tensor(request_ids).view(-1, 1),
        slot_mapping=torch.cat((slots, torch.full((padding,), -1))),
        positions=torch.cat((positions, torch.zeros(padding, dtype=torch.int64))),
        causal=True,
        attn_state="prefill",
        is_prefilling=lengths > 1,
    )


def chunks(common, size):
    return [
        (geometry, helper.slice_pcp_chunk_common_metadata(common, geometry))
        for geometry in helper.compute_pcp_chunk_geometries(common.query_start_loc_cpu, common.num_actual_tokens, size)
    ]


@pytest.mark.parametrize("size", [1, 4, 128, 2048])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_geometry_threshold_and_padding(size, delta):
    n = max(size + delta, 0)
    common = common_metadata([n, 0], [11, 0], padding=7)
    plan = chunks(common, size)
    assert sum(g.end - g.start for g, _ in plan) == n
    assert all(0 < g.end - g.start <= size for g, _ in plan)
    if n:
        assert torch.equal(torch.cat([c.positions for _, c in plan]), common.positions[:n])
        assert torch.equal(torch.cat([c.slot_mapping for _, c in plan]), common.slot_mapping[:n])
        assert all(c.num_input_tokens == c.num_actual_tokens for _, c in plan)


@pytest.mark.parametrize("seed", range(12))
def test_random_geometry_preserves_absolute_query_positions_and_request_identity(seed):
    gen = torch.Generator().manual_seed(seed)
    lengths = torch.randint(0, 40, (8,), generator=gen).tolist()
    histories = torch.randint(0, 200, (8,), generator=gen).tolist()
    common = common_metadata(lengths, histories, request_ids=[0, 1, 2, 0, 1, 2, 3, 3], padding=13)
    before = {name: value.clone() for name, value in vars(common).items() if isinstance(value, torch.Tensor)}
    original_rows = torch.repeat_interleave(common.block_table_tensor[:, 0], torch.tensor(lengths))
    for geometry, sliced in chunks(common, 7 + seed):
        assert torch.equal(
            torch.repeat_interleave(sliced.block_table_tensor[:, 0], sliced.query_start_loc_cpu.diff()),
            original_rows[geometry.start : geometry.end],
        )
        rebuilt_positions = torch.cat(
            [
                torch.arange(int(end - n), int(end))
                for end, n in zip(sliced.seq_lens_cpu, sliced.query_start_loc_cpu.diff())
            ]
        )
        assert torch.equal(rebuilt_positions, common.positions[geometry.start : geometry.end])
        assert torch.equal(sliced._seq_lens_cpu, sliced.seq_lens_cpu)
        assert torch.equal(sliced._num_computed_tokens_cpu, sliced.seq_lens_cpu - sliced.query_start_loc_cpu.diff())
        assert torch.equal(sliced.seq_lens_cpu_upper_bound, sliced.seq_lens_cpu + 9)
    for name, value in before.items():
        assert torch.equal(getattr(common, name), value), name


@pytest.mark.parametrize(
    "offsets,n,size", [([1, 3], 2, 1), ([0, 3, 2], 2, 1), ([0, 2], 3, 1), ([0], -1, 1), ([0], 0, 0)]
)
def test_invalid_geometry_fails_before_execution(offsets, n, size):
    with pytest.raises(ValueError):
        helper.compute_pcp_chunk_geometries(torch.tensor(offsets), n, size)


@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("size", [1, 3, 129, 2048])
def test_global_chunk_geometry_preserves_incremental_compressor_state(ratio, size):
    # Independent CPU state machine: a compressed KV is emitted when a full
    # ratio-sized window ends. Exercise partial prefix state and row changes.
    common = common_metadata([257, 129, 0, 11], [ratio - 1, 3, 0, ratio + 1])
    gen = torch.Generator().manual_seed(901)
    incoming = torch.randn(common.num_actual_tokens, 3, generator=gen, dtype=torch.float64)
    initial = {
        i: [torch.randn(3, generator=gen, dtype=torch.float64) for _ in range(int(h))]
        for i, h in enumerate(common.num_computed_tokens_cpu)
    }

    def execute(parts):
        history = {i: list(values) for i, values in initial.items()}
        compressed = {}
        for start, end, metadata in parts:
            qsl = metadata.query_start_loc_cpu.tolist()
            for row, (left, right) in enumerate(zip(qsl, qsl[1:])):
                rid = int(metadata.block_table_tensor[row, 0])
                expected_start = int(metadata.seq_lens_cpu[row]) - (right - left)
                assert len(history[rid]) == expected_start
                for value in incoming[start + left : start + right]:
                    history[rid].append(value)
                    if len(history[rid]) % ratio == 0:
                        compressed[rid, len(history[rid]) // ratio - 1] = torch.stack(history[rid][-ratio:]).sum(0)
        return history, compressed

    reference = execute([(0, common.num_actual_tokens, common)])
    candidate = execute([(g.start, g.end, c) for g, c in chunks(common, size)])
    assert candidate[1].keys() == reference[1].keys()
    for key in reference[1]:
        assert torch.equal(candidate[1][key], reference[1][key])
    for key in reference[0]:
        assert all(torch.equal(a, b) for a, b in zip(candidate[0][key], reference[0][key]))


@pytest.mark.parametrize("n", [16383, 16384, 16385, 32767])
def test_production_sized_geometry_has_complete_coverage(n):
    common = common_metadata([n // 2, n - n // 2], [71, 131])
    plan = chunks(common, 2048)
    assert torch.equal(torch.cat([c.positions for _, c in plan]), common.positions)
    assert sum(c.num_actual_tokens for _, c in plan) == n
