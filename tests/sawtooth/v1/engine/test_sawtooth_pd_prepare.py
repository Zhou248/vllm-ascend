from types import SimpleNamespace

import pytest

from vllm_ascend.sawtooth.config import SawtoothConfig
from vllm_ascend.sawtooth.input_plan import build_cpu_input_plan, get_cpu_input_plan


def output(counts):
    return SimpleNamespace(
        num_scheduled_tokens=counts,
        scheduled_spec_decode_tokens={},
        total_num_scheduled_tokens=sum(counts.values()),
        sawtooth_cpu_input_plan=None,
    )


@pytest.mark.parametrize(
    "counts",
    [
        {"p": 128, "d": 1, "short": 4},
        {"a": 1, "b": 1},
        {"p": 100},
        {f"r{i}": i + 1 for i in range(64)},
    ],
)
def test_early_plan_matches_worker_stable_sort_and_offsets(counts):
    out = output(counts)
    out.sawtooth_cpu_input_plan = build_cpu_input_plan(out)
    ids, sizes, offsets = get_cpu_input_plan(out)
    assert ids == tuple(sorted(counts, key=lambda rid: (counts[rid] != 1, counts[rid])))
    assert offsets[0] == 0 and offsets[-1] == sum(counts.values())
    assert tuple(b - a for a, b in zip(offsets, offsets[1:])) == sizes
    assert counts == out.num_scheduled_tokens


def test_stale_plan_does_not_silently_change_request_mapping():
    out = output({"a": 1, "b": 4})
    out.sawtooth_cpu_input_plan = build_cpu_input_plan(out)
    out.num_scheduled_tokens = {"a": 4, "b": 1}
    with pytest.raises(RuntimeError, match="Stale"):
        get_cpu_input_plan(out)


def test_speculative_requests_validate_width_before_reusing_plan():
    out = output({"a": 8})
    out.scheduled_spec_decode_tokens = {"a": [1] * 7}
    out.sawtooth_cpu_input_plan = build_cpu_input_plan(out, 8)
    assert get_cpu_input_plan(out, 8) == (("a",), (8,), (0, 8))
    assert get_cpu_input_plan(out, 6) is None
    out.scheduled_spec_decode_tokens["a"].pop()
    with pytest.raises(RuntimeError, match="Stale"):
        get_cpu_input_plan(out, 8)


def test_policy_switches_are_mutually_exclusive_and_strict():
    with pytest.raises(ValueError):
        SawtoothConfig(
            enable_single_decode_pad_split=True, enable_native_decode_stagger=True
        )
    for name in ("enable_native_decode_stagger", "enable_pd_cpu_prepare"):
        with pytest.raises(ValueError):
            SawtoothConfig(**{name: "true"})
