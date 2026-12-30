"""Small statistics helpers."""
from __future__ import annotations

from math import sqrt


def wilson_interval(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The range a pass rate plausibly lies in, given how few runs were made.

    Wilson score interval, 95% by default. Unlike the textbook plus-or-minus formula
    it stays sensible for small samples and for 0% or 100%: 5 passes out of 5 gives
    57% to 100%, not a false certainty.
    """
    if total < 1 or not 0 <= passed <= total:
        raise ValueError("need 0 <= passed <= total and total >= 1")
    p, zz = passed / total, z * z / total
    centre = (p + zz / 2) / (1 + zz)
    half = z * sqrt(p * (1 - p) / total + zz / (4 * total)) / (1 + zz)
    return max(0.0, centre - half), min(1.0, centre + half)
