import numpy as np
import pytest
import torch

from vllm_ascend.worker.v2 import sawtooth_prepare as prepare


@pytest.mark.parametrize("counts", [[1, 1, 1], [128, 1, 64], [1] * 64, [10240]])
def test_packed_inputs_preserve_offsets_and_use_one_h2d(monkeypatch, counts):
    indices = np.arange(len(counts), dtype=np.int64)[::-1]
    query = np.full(66, sum(counts), dtype=np.int32)
    query[: len(counts) + 1] = np.cumsum([0] + counts)
    calls = []

    def transfer(data, device):
        calls.append(data.copy())
        return torch.from_numpy(data.copy())

    monkeypatch.setattr(prepare, "async_tensor_h2d", transfer)
    query_out = torch.empty(66, dtype=torch.int32)
    address = query_out.data_ptr()
    idx, cu, zeros = prepare.copy_packed_inputs(indices, query, query_out, "cpu")
    assert len(calls) == 1
    assert query_out.data_ptr() == address
    assert idx.tolist() == indices.tolist()
    assert query_out.tolist() == query.tolist()
    assert cu.tolist() == list(range(len(counts) + 1))
    assert zeros.tolist() == [0] * len(counts)
    assert idx.dtype == torch.int64 and cu.dtype == zeros.dtype == torch.int32


def test_new_packet_cannot_overwrite_previous_inflight_input(monkeypatch):
    monkeypatch.setattr(prepare, "async_tensor_h2d", lambda data, device: torch.from_numpy(data.copy()))
    out = torch.empty(4, dtype=torch.int32)
    a = prepare.copy_packed_inputs(np.array([3, 7]), np.array([0, 1, 2, 2]), out, "cpu")
    b = prepare.copy_packed_inputs(np.array([8, 9]), np.array([0, 1, 2, 2]), out, "cpu")
    assert a[0].tolist() == [3, 7]
    assert b[0].tolist() == [8, 9]
    assert a[0].untyped_storage().data_ptr() != b[0].untyped_storage().data_ptr()


def test_each_packet_region_is_aligned_and_disjoint():
    packet, spans = prepare.pack_input_arrays(np.array([7, 8, 9]), np.array([0, 1, 2, 3]))
    for i, (start, end) in enumerate(spans):
        assert start % 8 == 0 and end <= packet.size
        if i:
            assert spans[i - 1][1] <= start


def test_bad_shape_is_rejected():
    with pytest.raises(ValueError):
        prepare.pack_input_arrays(np.zeros((2, 2), dtype=np.int64), np.arange(3))


@pytest.mark.parametrize("count", [0, 1, 8, 16, 62, 64])
def test_batch_seq_lens_preserves_shared_storage_and_padding(count):
    from types import SimpleNamespace

    cpu = torch.full((66,), -1, dtype=torch.int32)
    view = cpu.numpy()
    ids = [str(i) for i in reversed(range(count))]
    steps = {key: SimpleNamespace(token_end=131072 + int(key)) for key in ids}
    ptr = cpu.data_ptr()
    prepare.copy_sawtooth_seq_lens(view, ids, steps)
    assert cpu.data_ptr() == ptr
    assert cpu[:count].tolist() == [steps[key].token_end for key in ids]
    assert cpu[count:].tolist() == [-1] * (66 - count)
    # Reusing physical storage must consume this round's positions, not old ones.
    steps = {key: SimpleNamespace(token_end=int(key) + 7) for key in ids}
    prepare.copy_sawtooth_seq_lens(view, ids, steps)
    assert cpu[:count].tolist() == [steps[key].token_end for key in ids]


def test_batch_seq_lens_missing_request_does_not_partially_write():
    from types import SimpleNamespace

    view = np.full(4, -1, dtype=np.int32)
    with pytest.raises(KeyError):
        prepare.copy_sawtooth_seq_lens(view, ["a", "missing"], {"a": SimpleNamespace(token_end=9)})
    assert view.tolist() == [-1] * 4


def test_batch_seq_lens_capacity_guard():
    with pytest.raises(ValueError, match="exceeds"):
        prepare.copy_sawtooth_seq_lens(np.zeros(1, dtype=np.int32), ["a", "b"], {})
