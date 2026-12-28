# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm_ascend.sawtooth.scheduler.cost import plan


@pytest.mark.parametrize("pcp", [2, 4, 8])
@pytest.mark.parametrize("width", [4, 6, 8])
def test_graph_limits(pcp, width):
    caps = tuple(pcp * k for k in (1, 2, 3, 4, 6, 7, 8, 10, 12, 16, 24, 32, 48))
    for n in range(2 * pcp, 385):
        for ready in {n - pcp, n // 2, (n + 1) // 2, n * 2 // 3, n}:
            cut = plan(caps, pcp, width, n, ready, n, True)
            if cut is not None:
                top = next(x for x in caps if x * 2 >= n)
                assert pcp <= cut < ready and pcp <= n - cut
                assert max(cut, n - cut) <= top


def test_measured_choice(monkeypatch):
    # Make the 28-tier artificially slow. Verify that timing is used,
    # without leaking these synthetic timings to other cases.
    from vllm_ascend.sawtooth.scheduler import cost

    caps = (24, 28, 32, 40)
    args = (caps, 4, 6, 59, 35, 64)
    plan.cache_clear()
    try:
        assert plan(*args, True) == 31
        monkeypatch.setitem(cost._TIMES, 42, (24000, 24000, 24000, 24000, 4000))
        plan.cache_clear()
        assert plan(*args, True) == 30
        assert plan(*args, False) == 31
    finally:
        plan.cache_clear()
