"""CPU-only timing model for a full-width staggered DSpark pair."""

from bisect import bisect_left
from functools import lru_cache

# Per-card target rows -> (G0, G2, G1, G3, draft) in microseconds.
# hybrid16/broad, rank 0 + rank 4. Keep the two verification paths separate.
_TIMES = {
    36: (11825, 12680, 11118, 8856, 3930),
    42: (12801, 13665, 12086, 9545, 4101),
    48: (13713, 14532, 12910, 10332, 4191),
    60: (14631, 15648, 13708, 11033, 4461),
}


def _cost(cap, pcp, width, calibrated):
    rows = ((cap + pcp - 1) // pcp) * width
    if calibrated:
        a, b, c, d, draft = _TIMES[rows]
        return a + b, c + d + draft
    # Unmeasured graph sizes: compare row counts in one consistent unit.
    return rows, rows


@lru_cache(maxsize=2048)
def plan(caps, pcp, width, total, ready, ceiling, measured):
    """Return a first-admission limit, never granting additional eligibility.

    A delayed row can only move A -> B. Compare both physical stages and
    restrict both heads to the smallest graph that can cover half the pair.
    """
    half = (total + 1) // 2
    if not caps or total < 2 * pcp or half > caps[-1] or ready <= half:
        return None
    upper = caps[bisect_left(caps, half)]
    lo = max(pcp, total - upper)
    hi = min(upper, ready, ceiling, total - pcp)
    if lo > hi:
        return None

    def tier(n):
        return caps[bisect_left(caps, n)]

    # Only use measured timings when the entire search is covered.
    calibrated = (
        measured
        and pcp == 4
        and width == 6
        and all((c // pcp) * width in _TIMES and c % pcp == 0 for c in caps if tier(lo) <= c <= upper)
    )

    def score(a):
        x, y = tier(a), tier(total - a)
        left = _cost(x, pcp, width, calibrated)
        right = _cost(y, pcp, width, calibrated)
        # Steady bottleneck plus a skew penalty for the two synchronization points.
        period = max(left[0] + right[0], left[1] + right[1])
        skew = max(abs(left[0] - right[0]), abs(left[1] - right[1]))
        return 4 * period + skew, x + y, abs(a * 2 - total), -a

    target = min(range(lo, hi + 1), key=score)
    if ready <= hi:
        # No churn between cohorts already using the same graph combination.
        if score(target)[:2] >= score(ready)[:2]:
            return None
    return target if target < ready else None
