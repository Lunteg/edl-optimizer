"""Tests for the rigorous polygamma enclosures.

The reference values are computed with mpmath at 50 decimal digits; the
enclosures must contain them and stay tight (relative width < 1e-12).
"""

import mpmath as mp
import pytest

from src.rigorous import (
    Interval,
    digamma_iv,
    tetragamma_iv,
    trigamma_iv,
)

mp.mp.dps = 50

GRID = [1.0, 1.0000001, 1.001, 1.5, 2.0, 3.7, 8.0, 11.999, 12.0, 50.0, 1e3, 1e6]

FUNCTIONS = [
    (digamma_iv, 0),
    (trigamma_iv, 1),
    (tetragamma_iv, 2),
]


@pytest.mark.parametrize("x", GRID)
@pytest.mark.parametrize("func,order", FUNCTIONS)
def test_point_enclosure_contains_reference(func, order, x):
    iv = func(x)
    ref = float(mp.polygamma(order, mp.mpf(x)))
    assert iv.lo <= ref <= iv.hi, (func.__name__, x, iv, ref)
    assert iv.width <= 1e-12 * max(abs(ref), 1e-300) + 1e-16


@pytest.mark.parametrize("x0", [1.0, 1.5, 2.0, 12.0, 100.0, 1e4])
@pytest.mark.parametrize("func,order", [(trigamma_iv, 1), (tetragamma_iv, 2)])
def test_interval_enclosure_contains_samples(func, order, x0):
    x1 = x0 * 1.0001
    iv = func(Interval(x0, x1))
    samples = [x0 + (x1 - x0) * t for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    for t in samples:
        ref = float(mp.polygamma(order, mp.mpf(t)))
        assert iv.lo <= ref <= iv.hi, (func.__name__, x0, t, iv, ref)


def test_trigamma_matches_finite_difference_of_digamma():
    """psi' must agree with a central difference of psi to O(h^4)."""
    for x in (1.3, 2.7, 9.5, 40.0):
        h = 1e-4
        fd = (digamma_iv(x + h) - digamma_iv(x - h)) / (2 * h)
        exact = trigamma_iv(x)
        gap = max(abs(fd.lo - exact.hi), abs(exact.lo - fd.hi))
        assert gap < 1e-7 * max(1.0, abs(exact.mid))


def test_interval_arithmetic_outward():
    a = Interval.point(1.0) / Interval.point(3.0)
    assert a.lo <= 1.0 / 3.0 <= a.hi
    b = Interval.point(1e308) * Interval.point(10.0)
    assert b.hi == float("inf")
    with pytest.raises(ZeroDivisionError):
        Interval.point(1.0) / Interval(-1.0, 1.0)
    with pytest.raises(ValueError):
        Interval(2.0, 1.0)


def test_negative_argument_rejected():
    with pytest.raises(ValueError):
        trigamma_iv(0.0)
    with pytest.raises(ValueError):
        tetragamma_iv(Interval(-1.0, 1.0))
