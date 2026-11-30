"""Rigorous (outward-rounded) enclosures for the polygamma functions.

This module is the numerical-certification layer used by
:mod:`src.certified`.  It provides

* a minimal interval arithmetic type with IEEE-754 directed rounding
  emulated through ``math.nextafter`` (every operation is padded by one
  ulp outwards);
* rigorous enclosures for ``psi``, ``psi'`` and ``psi''`` built from the
  recurrence relations combined with the Bernoulli asymptotic expansion
  and an explicit remainder bound.

The remainder of the asymptotic series for the polygamma functions has
the sign of, and is bounded in magnitude by, the first omitted term
(classical Whittaker-Watson expansion).  We truncate after ``B_20`` and
add the magnitude of the first omitted term as a symmetric interval
(``|B_22| / (22 x^22)`` for ``psi``, ``|B_22| / x^23`` for ``psi'`` and
``23 |B_22| / x^24`` for ``psi''``).

The recurrence shifts the argument to ``x >= 8``, where the remainder is
below ``1e-15`` in absolute value, so the enclosures stay tight to a few
ulps while remaining rigorous.

The module has no dependencies besides the standard library, so it can be
used to verify results produced by SciPy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

__all__ = [
    "Interval",
    "digamma_iv",
    "trigamma_iv",
    "tetragamma_iv",
]


# ---------------------------------------------------------------------------
# Directed rounding helpers
# ---------------------------------------------------------------------------

def _down(x: float) -> float:
    """Round ``x`` towards minus infinity by one ulp."""
    return math.nextafter(float(x), -math.inf)


def _up(x: float) -> float:
    """Round ``x`` towards plus infinity by one ulp."""
    return math.nextafter(float(x), math.inf)


Number = Union[int, float]


# ---------------------------------------------------------------------------
# Minimal interval arithmetic
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Interval:
    """Closed interval ``[lo, hi]`` with outward-rounded arithmetic.

    Only the operations needed by the certification layer are provided.
    Division by an interval containing zero raises :class:`ZeroDivisionError`
    instead of returning an unbounded interval, because every division in
    this module is preceded by an explicit positivity check.
    """

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not (self.lo <= self.hi):
            raise ValueError(f"empty interval [{self.lo}, {self.hi}]")
        if math.isnan(self.lo) or math.isnan(self.hi):
            raise ValueError("NaN endpoint")

    # -- constructors -------------------------------------------------------
    @staticmethod
    def point(x: Number) -> "Interval":
        x = float(x)
        return Interval(x, x)

    @staticmethod
    def hull(a: "Interval", b: "Interval") -> "Interval":
        return Interval(min(a.lo, b.lo), max(a.hi, b.hi))

    # -- properties ---------------------------------------------------------
    @property
    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)

    @property
    def width(self) -> float:
        return self.hi - self.lo

    def contains(self, x: Number) -> bool:
        return self.lo <= float(x) <= self.hi

    def contains_zero(self) -> bool:
        return self.lo <= 0.0 <= self.hi

    def intersect(self, other: "Interval") -> "Interval | None":
        lo, hi = max(self.lo, other.lo), min(self.hi, other.hi)
        if lo > hi:
            return None
        return Interval(lo, hi)

    # -- arithmetic ---------------------------------------------------------
    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __add__(self, other: "Interval | Number") -> "Interval":
        o = _as_interval(other)
        return Interval(_down(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    def __sub__(self, other: "Interval | Number") -> "Interval":
        return self + (-_as_interval(other))

    def __rsub__(self, other: "Interval | Number") -> "Interval":
        return _as_interval(other) - self

    def __mul__(self, other: "Interval | Number") -> "Interval":
        o = _as_interval(other)
        products = (
            self.lo * o.lo,
            self.lo * o.hi,
            self.hi * o.lo,
            self.hi * o.hi,
        )
        return Interval(_down(min(products)), _up(max(products)))

    __rmul__ = __mul__

    def __truediv__(self, other: "Interval | Number") -> "Interval":
        o = _as_interval(other)
        if o.contains_zero():
            raise ZeroDivisionError(f"division by interval {o} containing zero")
        quotients = (
            self.lo / o.lo,
            self.lo / o.hi,
            self.hi / o.lo,
            self.hi / o.hi,
        )
        return Interval(_down(min(quotients)), _up(max(quotients)))

    def __rtruediv__(self, other: "Interval | Number") -> "Interval":
        return _as_interval(other) / self

    def __pow__(self, n: int) -> "Interval":
        if not isinstance(n, int) or n < 1:
            raise ValueError("only positive integer powers are supported")
        result = Interval.point(1.0)
        base = self
        while n:
            if n & 1:
                result = result * base
            base = base * base
            n >>= 1
        return result

    def sqrt(self) -> "Interval":
        if self.lo < 0.0:
            raise ValueError("sqrt of interval with negative lower bound")
        return Interval(_down(math.sqrt(self.lo)), _up(math.sqrt(self.hi)))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Interval({self.lo!r}, {self.hi!r})"


def _as_interval(x: "Interval | Number") -> Interval:
    return x if isinstance(x, Interval) else Interval.point(x)



# ---------------------------------------------------------------------------
# Bernoulli numbers and truncation parameters
# ---------------------------------------------------------------------------

#: Even Bernoulli numbers B_2, ..., B_20 (exact rationals).
_BERNOULLI = {
    2: Fraction(1, 6),
    4: Fraction(-1, 30),
    6: Fraction(1, 42),
    8: Fraction(-1, 30),
    10: Fraction(5, 66),
    12: Fraction(-691, 2730),
    14: Fraction(7, 6),
    16: Fraction(-3617, 510),
    18: Fraction(43867, 798),
    20: Fraction(-174611, 330),
}

#: |B_22| / 22, the magnitude of the first omitted digamma term.
_B22_ABS = 854513.0 / 138.0
_SHIFT_THRESHOLD = 8.0        # x + N must reach this before asymptotics
_MAX_SHIFT = 64               # safety cap for arguments close to the pole


def _shift_count(x_lo: float) -> int:
    """Number of recurrence steps needed to reach ``_SHIFT_THRESHOLD``."""
    if x_lo >= _SHIFT_THRESHOLD:
        return 0
    n = int(math.ceil(_SHIFT_THRESHOLD - x_lo))
    if n > _MAX_SHIFT:
        raise ValueError(f"argument {x_lo} too close to the pole")
    return n


# ---------------------------------------------------------------------------
# Rigorous polygamma enclosures
# ---------------------------------------------------------------------------

def _horner(z: Interval, coeffs: list) -> Interval:
    """Evaluate ``sum_j coeffs[j] * z**j`` with Horner's scheme."""
    acc = Interval.point(coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = acc * z + c
    return acc


#: Coefficients for the three series, ordered by increasing subscript.
_COEFF_DIGAMMA = [float(b) / s for s, b in sorted(_BERNOULLI.items())]
_COEFF_TRIGAMMA = [float(b) for _, b in sorted(_BERNOULLI.items())]
_COEFF_TETRAGAMMA = [float((s + 1) * b) for s, b in sorted(_BERNOULLI.items())]


def digamma_iv(x: Interval | Number) -> Interval:
    """Enclosure of ``psi(x)`` for ``x > 0``.

    Uses ``psi(x) = psi(x + N) - sum_{j<N} 1/(x + j)`` with ``x + N >= 8``
    and the Bernoulli expansion ``ln y - 1/(2y) - sum_k B_2k/(2k y^2k)``.
    """
    x = _as_interval(x)
    if x.lo <= 0.0:
        raise ValueError("psi enclosure requires x > 0")
    n = _shift_count(x.lo)
    y = x + float(n)

    # ln(y) is monotone, hence interval-safe.
    value = Interval(_down(math.log(y.lo)), _up(math.log(y.hi)))
    value = value - 1.0 / (2.0 * y)
    z = 1.0 / (y * y)
    value = value - z * _horner(z, _COEFF_DIGAMMA)

    err = _B22_ABS / (22.0 * y.lo ** 22)
    value = Interval(_down(value.lo - err), _up(value.hi + err))

    for j in range(n):
        value = value - 1.0 / (x + float(j))
    return value


def trigamma_iv(x: Interval | Number) -> Interval:
    """Enclosure of ``psi'(x)`` for ``x > 0``.

    ``psi'(x) = psi'(x + N) + sum_{j<N} 1/(x + j)^2`` with the asymptotic
    expansion ``1/x + 1/(2x^2) + sum_k B_2k / x^(2k+1)``, evaluated in
    ``z = 1/x^2`` as ``1/x + z/2 + (z/x) * sum_k B_2k z^(k-1)``, and
    remainder bounded by ``|B_22| / x^23``.
    """
    x = _as_interval(x)
    if x.lo <= 0.0:
        raise ValueError("trigamma enclosure requires x > 0")
    n = _shift_count(x.lo)
    y = x + float(n)

    z = 1.0 / (y * y)
    value = 1.0 / y + 0.5 * z + (z / y) * _horner(z, _COEFF_TRIGAMMA)

    err = _B22_ABS / (y.lo ** 23)
    value = Interval(_down(value.lo - err), _up(value.hi + err))

    for j in range(n):
        value = value + 1.0 / ((x + float(j)) ** 2)
    return value


def tetragamma_iv(x: Interval | Number) -> Interval:
    """Enclosure of ``psi''(x)`` for ``x > 0``.

    ``psi''(x) = psi''(x + N) - 2 sum_{j<N} 1/(x + j)^3`` with the
    expansion ``-1/x^2 - 1/x^3 - sum_k (2k+1) B_2k / x^(2k+2)``,
    evaluated in ``z = 1/x^2``, and remainder bounded by
    ``23 |B_22| / x^24``.
    """
    x = _as_interval(x)
    if x.lo <= 0.0:
        raise ValueError("tetragamma enclosure requires x > 0")
    n = _shift_count(x.lo)
    y = x + float(n)

    z = 1.0 / (y * y)
    value = -z - z / y - (z * z) * _horner(z, _COEFF_TETRAGAMMA)

    err = 23.0 * _B22_ABS / (y.lo ** 24)
    value = Interval(_down(value.lo - err), _up(value.hi + err))

    for j in range(n):
        value = value - 2.0 / ((x + float(j)) ** 3)
    return value
