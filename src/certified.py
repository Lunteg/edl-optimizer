"""Certified face-enumeration solver for the Dirichlet-KL problem.

This module implements the *certified* version of Algorithm 1 described in
the paper.  Compared with :mod:`src.solver` it

* works with rigorous enclosures (see :mod:`src.rigorous`) instead of
  floating point point values, so every reported quantity comes with a
  guaranteed error bound;
* isolates **all** roots of each self-consistency function ``g_p`` on the
  admissible interval ``[K, S_crit]`` (adaptive subdivision + interval
  sign test + interval Newton), instead of trusting a single bracket;
* refuses to guess: whenever a certificate cannot be established the
  status is downgraded to ``"certified_with_flags"`` or ``"failed"`` and
  the reason is recorded in :attr:`Certificate.flags`.

Public API
----------
``solve(eta, lam, K, ...)``
    Returns ``(S, p, alpha, certificate)``.
``solve_certified(eta, lam, K, ...)``
    Convenience wrapper returning only ``(S, p, alpha)``.
``verify_certificate(certificate, eta)``
    Independent re-check of a certificate (does not reuse cached values).

Statuses
--------
``certified``
    Every face admits exactly one simple root (``g_p' > 0``), the absence
    of further roots is proven on the whole scan domain, the activity
    pattern of the reported active set is certified by enclosures, and
    the second-order condition holds.
``certified_with_flags``
    A KKT point with ``g_p' > 0`` was certified, but at least one
    auxiliary statement stayed unresolved; the reasons are listed in
    ``flags`` and the offending scan cells in ``unverified_cells``.
``failed``
    No admissible face was found; ``S = K`` and ``alpha = 1`` are
    returned as a conservative fallback.

Known limitation
----------------
For very small ``lam`` (roughly ``lam < 1e-2``) the function ``g_p``
becomes numerically flat in the tail (``g_p' ~ 1e-2`` while the width of
the derivative enclosure is ``O(1)``), because both ``1/theta'`` and
``1/h'`` grow like ``S^2`` there.  Naive interval evaluation then cannot
prove monotonicity, so the absence of extra roots stays unverified and
the status is ``certified_with_flags``.  The reported solution itself is
still a rigorously certified KKT point with a positive SOSC margin.

Relation to :mod:`src.solver`
-----------------------------
``src.solver.algorithm_1_exact`` brackets ``g_p`` with
:func:`src.core.compute_g_p`.  Releases up to 1.0 (the version that
produced the tables of the first two articles) returned the sentinel
``1e9`` there as soon as an active class had ``alpha <= 1``.  That
sentinel is *positive* at both ends of a bracket, so whole faces were
silently skipped: for the fixture used in ``tests/test_certified.py``
only ``p = 1`` was reported although ``p = 3`` attains a strictly
smaller loss.  ``src.core`` now uses the same continuous extension
``sum_i alpha_i = S - (K - p)`` as this module, and
``tests/test_solver.py`` pins the agreement of the two solvers.  The
interval path is still kept as an independent implementation:
:func:`verify_certificate` re-derives ``S``, ``theta`` and ``alpha`` from
``src.core`` alone and never reuses the interval machinery under test.

Everything is float64-based interval arithmetic: the enclosures are
rigorous up to the correctness of IEEE-754 directed rounding, which is
emulated with ``math.nextafter``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import polygamma

from .core import compute_loss, solve_alpha_for_theta, theta_exact
from .rigorous import Interval, tetragamma_iv, trigamma_iv

__all__ = [
    "CERTIFICATE_VERSION",
    "Certificate",
    "FaceCertificate",
    "alpha_enclosure",
    "g_p_float",
    "g_p_iv",
    "g_p_prime_float",
    "g_p_prime_iv",
    "isolate_roots",
    "solve",
    "solve_certified",
    "s_crit_enclosure",
    "theta_iv",
    "theta_prime_iv",
    "verify_certificate",
]


# ---------------------------------------------------------------------------
# Float helpers (used only for bracketing; never for certification)
# ---------------------------------------------------------------------------

def _theta_float(S: float, lam: float, K: int) -> float:
    return 1.0 / S - lam * (S - K) * polygamma(1, S)


def _h_float(a: float, eta: float, lam: float) -> float:
    return eta / a - lam * (a - 1.0) * polygamma(1, a)


def _alpha_float(eta: float, theta: float, lam: float) -> float:
    """Fast float solve of ``h(alpha) = theta`` (bracketing only)."""
    if eta <= theta:
        return 1.0
    lo, hi = 1.0, 2.0
    while _h_float(hi, eta, lam) > theta:
        hi *= 2.0
        if hi > 1e300:
            return math.inf
    try:
        return brentq(
            lambda a: _h_float(a, eta, lam) - theta, lo, hi, xtol=1e-15, rtol=1e-15
        )
    except (ValueError, RuntimeError):
        return 1.0


# ---------------------------------------------------------------------------
# Interval evaluation of the problem functions
# ---------------------------------------------------------------------------

def theta_iv(S: Interval | float, lam: float, K: int) -> Interval:
    """Enclosure of ``theta(S) = 1/S - lam (S-K) psi'(S)``."""
    S = S if isinstance(S, Interval) else Interval.point(S)
    if S.lo <= 0.0:
        raise ValueError("theta enclosure requires S > 0")
    return 1.0 / S - lam * (S - K) * trigamma_iv(S)


def theta_prime_iv(S: Interval | float, lam: float, K: int) -> Interval:
    """Enclosure of ``theta'(S)`` (negative on the admissible domain)."""
    S = S if isinstance(S, Interval) else Interval.point(S)
    if S.lo <= 0.0:
        raise ValueError("theta' enclosure requires S > 0")
    return -1.0 / (S ** 2) - lam * (trigamma_iv(S) + (S - K) * tetragamma_iv(S))


def h_iv(alpha: Interval | float, eta: float, lam: float) -> Interval:
    """Enclosure of ``h(alpha; eta) = eta/alpha - lam (alpha-1) psi'(alpha)``."""
    a = alpha if isinstance(alpha, Interval) else Interval.point(alpha)
    if a.lo <= 0.0:
        raise ValueError("h enclosure requires alpha > 0")
    return eta / a - lam * (a - 1.0) * trigamma_iv(a)


def h_prime_iv(alpha: Interval | float, eta: float, lam: float) -> Interval:
    """Enclosure of ``h'(alpha; eta)`` (strictly negative)."""
    a = alpha if isinstance(alpha, Interval) else Interval.point(alpha)
    if a.lo <= 0.0:
        raise ValueError("h' enclosure requires alpha > 0")
    return -eta / (a ** 2) - lam * (trigamma_iv(a) + (a - 1.0) * tetragamma_iv(a))



# ---------------------------------------------------------------------------
# Generic interval Newton/bisection refinement for decreasing functions
# ---------------------------------------------------------------------------

def _refine_decreasing(
    func_iv,
    deriv_iv,
    lo: float,
    hi: float,
    tol: float = 1e-13,
    max_iter: int = 200,
) -> Tuple[Interval, bool]:
    """Shrink a sign bracket of a strictly decreasing interval function.

    The bracket invariant ``func_iv(X.lo) >= 0 >= func_iv(X.hi)`` is
    preserved by every step, so the returned interval always contains a
    root.  Newton steps are used whenever the function enclosure at the
    midpoint contains zero; bisection is the fallback.

    Returns
    -------
    (interval, unique)
        ``unique`` is True when the derivative enclosure is strictly
        negative on the bracket, which certifies that the root is simple
        and that no other root exists inside.
    """
    X = Interval(lo, hi)
    for _ in range(max_iter):
        if X.width <= tol * max(1.0, abs(X.hi)):
            break
        m = X.mid
        F = func_iv(m)
        if F.lo > 0.0:
            X = Interval(m, X.hi)
            continue
        if F.hi < 0.0:
            X = Interval(X.lo, m)
            continue
        if deriv_iv is not None:
            D = deriv_iv(X)
            if D.hi < 0.0:
                newton = Interval.point(m) - F / D
                shrunk = X.intersect(newton)
                if shrunk is not None and shrunk.width < 0.5 * X.width:
                    X = shrunk
                    continue
        break
    unique = deriv_iv is not None and deriv_iv(X).hi < 0.0
    return X, unique


# ---------------------------------------------------------------------------
# Alpha enclosure: h(alpha; eta) = theta(S)
# ---------------------------------------------------------------------------

# Relative half-widths tried by the fast bracket search in
# :func:`alpha_enclosure`, from the tightest (full double precision) to the
# loosest (a factor two around the float root).
_TIGHT_REL = (
    1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6,
    1e-5, 1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9,
)

def alpha_enclosure(
    eta: float,
    theta: Interval | float,
    lam: float,
    tol: float = 1e-13,
) -> Tuple[Interval, bool]:
    """Rigorous enclosure of ``alpha_i`` solving ``h(alpha) = theta``.

    Parameters
    ----------
    eta : float
        Class probability.
    theta : Interval or float
        Threshold enclosure ``theta(S)``.
    lam : float
        Regularization strength.
    tol : float, optional
        Relative width target for the fallback bisection; the fast path
        returns the tightest bracket that already satisfies the rigorous
        invariants, so the result is normally much tighter than ``tol``.

    Returns
    -------
    (Interval, bool)
        The enclosure and a flag telling whether the class is certified
        to be *strictly* active (``alpha > 1``).  For an inactive class
        the enclosure is exactly ``[1, 1]`` and the flag is False.
    """
    theta = theta if isinstance(theta, Interval) else Interval.point(theta)

    # Certified inactive: h(1) = eta <= theta
    if eta <= theta.lo:
        return Interval.point(1.0), False

    # The threshold interval straddles eta: alpha decreases in theta, so
    # over theta in [theta.lo, theta.hi] we have alpha in [1, alpha(theta.lo)].
    # This must be a *valid* enclosure, otherwise interval Newton would
    # discard the true root.
    if eta <= theta.hi:
        if theta.lo + lam <= 0.0:  # pragma: no cover - theta > -lam always
            raise ArithmeticError("alpha enclosure: theta <= -lam, no finite root")
        upper, _ = alpha_enclosure(eta, Interval.point(theta.lo), lam, tol)
        return Interval(1.0, max(1.0, upper.hi)), False

    # Fast path: start from the float root and look for the tightest
    # bracket that satisfies the rigorous invariants
    #     h(a) >= theta.hi >= theta.lo >= h(b),   h' < 0 on [a, b].
    # Monotonicity then certifies that the root of h(.; eta) - theta lies
    # in [a, b], and no bisection is needed.
    guess = _alpha_float(eta, theta.mid, lam)
    if math.isfinite(guess) and guess > 1.0:
        for rel in _TIGHT_REL:
            a = max(1.0, guess * (1.0 - rel))
            b = guess * (1.0 + rel)
            if b <= a:
                continue
            if h_iv(a, eta, lam).lo < theta.hi:
                continue
            if h_iv(b, eta, lam).hi > theta.lo:
                continue
            if h_prime_iv(Interval(a, b), eta, lam).hi >= 0.0:
                continue
            X = Interval(a, b)
            return X, bool(a > 1.0 and X.width <= 1e-9 * max(1.0, X.hi))

    # Upper bound for the root: double until h(hi) <= theta.lo.
    hi = 2.0
    for _ in range(400):
        if h_iv(hi, eta, lam).hi <= theta.lo:
            break
        hi *= 2.0
        if not math.isfinite(hi) or hi > 1e300:  # pragma: no cover - defensive
            raise ArithmeticError("alpha enclosure: failed to bracket the root")
    else:  # pragma: no cover - defensive
        raise ArithmeticError("alpha enclosure: bracket expansion exhausted")

    # A tight initial guess keeps the number of interval evaluations low.
    lo = 1.0
    if math.isfinite(guess) and 1.0 < guess < hi:
        lo = max(1.0, guess * (1.0 - 1e-3))
        hi = min(hi, guess * (1.0 + 1e-3))
        # Restore the bracket invariant if the guess was too tight.
        while lo > 1.0 and h_iv(lo, eta, lam).lo < theta.hi:
            lo = max(1.0, lo * (1.0 - 1e-2))
        while h_iv(hi, eta, lam).hi > theta.lo:
            hi *= 1.01
            if hi > 1e300:  # pragma: no cover - defensive
                raise ArithmeticError("alpha enclosure: bracket lost")

    X, unique = _refine_decreasing(
        lambda a: h_iv(a, eta, lam) - theta,
        lambda a: h_prime_iv(a, eta, lam),
        lo,
        hi,
        tol=tol,
    )
    certified = unique and X.width <= 1e-9 * max(1.0, X.hi)
    return X, certified



# ---------------------------------------------------------------------------
# Self-consistency function g_p and its derivative
# ---------------------------------------------------------------------------

def g_p_iv(
    S: Interval | float,
    eta_sorted: Sequence[float],
    p: int,
    lam: float,
    K: int,
) -> Interval:
    """Enclosure of ``g_p(S) = S - (K-p) - sum_{i<p} alpha_i(theta(S))``.

    Inactive classes contribute exactly 1, which is the continuous
    extension of the KKT system to the boundary of the box
    ``alpha >= 1``.  No sentinel values are used, so the sign of the
    enclosure is always meaningful.
    """
    S = S if isinstance(S, Interval) else Interval.point(S)
    theta = theta_iv(S, lam, K)
    acc = S - float(K - p)
    for i in range(p):
        alpha_i, _ = alpha_enclosure(float(eta_sorted[i]), theta, lam)
        acc = acc - alpha_i
    return acc


def _inv_hprime_point(alpha: float, eta: float, lam: float) -> Interval:
    """Enclosure of ``1/h'(alpha)`` for a *point* alpha (h' < 0 strictly)."""
    return 1.0 / h_prime_iv(Interval.point(alpha), eta, lam)


def alpha_deriv_enclosure(
    eta: float,
    theta: Interval | float,
    lam: float,
) -> Interval:
    """Enclosure of ``d/dtheta max(1, alpha(theta))`` over ``theta(X)``.

    Inactive classes contribute exactly zero because ``max(1, alpha)`` is
    constant there.  When the interval straddles the activation boundary
    ``eta = theta`` the derivative jumps (``g_p`` is only ``C^0``), so the
    hull of both one-sided values is returned.

    ``1/h'`` is increasing and negative in ``alpha``, so the envelope is
    obtained from point evaluations at the endpoints of the alpha
    enclosure, which keeps the division well defined even when alpha is
    large.
    """
    theta = theta if isinstance(theta, Interval) else Interval.point(theta)
    if eta <= theta.lo:
        return Interval.point(0.0)
    if eta <= theta.hi:
        upper, _ = alpha_enclosure(eta, Interval.point(theta.lo), lam)
        lo = _inv_hprime_point(max(upper.hi, 1.0), eta, lam)
        return Interval(min(lo.lo, 0.0), 0.0)
    alpha_i, _ = alpha_enclosure(eta, theta, lam)
    lo = _inv_hprime_point(alpha_i.hi, eta, lam)
    hi = _inv_hprime_point(alpha_i.lo, eta, lam)
    return Interval(min(lo.lo, hi.lo), max(lo.hi, hi.hi))


def g_p_prime_iv(
    S: Interval | float,
    eta_sorted: Sequence[float],
    p: int,
    lam: float,
    K: int,
) -> Interval:
    """Enclosure of ``g_p'(S) = 1 - theta'(S) sum_i d/dtheta max(1, alpha_i)``."""
    S = S if isinstance(S, Interval) else Interval.point(S)
    theta = theta_iv(S, lam, K)
    dtheta = theta_prime_iv(S, lam, K)
    total = Interval.point(0.0)
    for i in range(p):
        try:
            total = total + alpha_deriv_enclosure(
                float(eta_sorted[i]), theta, lam
            )
        except (ArithmeticError, OverflowError, ZeroDivisionError):
            # alpha is too large to resolve here (theta close to -lam);
            # each contribution is non-positive, so a one-sided wide
            # enclosure keeps the result rigorous but inconclusive.
            total = Interval(-1e300, 0.0)
            break
    return 1.0 - dtheta * total


def g_p_float(
    S: float,
    eta_sorted: Sequence[float],
    p: int,
    lam: float,
    K: int,
) -> float:
    """Fast float evaluation of ``g_p`` (used for scanning only)."""
    theta = _theta_float(S, lam, K)
    acc = S - (K - p)
    for i in range(p):
        acc -= max(1.0, _alpha_float(float(eta_sorted[i]), theta, lam))
    return acc


def g_p_prime_float(
    S: float,
    eta_sorted: Sequence[float],
    p: int,
    lam: float,
    K: int,
) -> float:
    """Fast float evaluation of ``g_p'`` (used for scanning only)."""
    theta = _theta_float(S, lam, K)
    dtheta = -1.0 / S ** 2 - lam * (
        polygamma(1, S) + (S - K) * polygamma(2, S)
    )
    total = 0.0
    for i in range(p):
        eta_i = float(eta_sorted[i])
        if eta_i <= theta:      # inactive: max(1, alpha) is constant
            continue
        alpha = _alpha_float(eta_i, theta, lam)
        total += 1.0 / (
            -eta_i / alpha ** 2
            - lam * (polygamma(1, alpha) + (alpha - 1.0) * polygamma(2, alpha))
        )
    return 1.0 - dtheta * total


# ---------------------------------------------------------------------------
# Critical threshold S_crit (root of theta)
# ---------------------------------------------------------------------------

def s_crit_enclosure(lam: float, K: int) -> Tuple[Interval, bool]:
    """Enclosure of the unique root of ``theta(S) = 0``, ``S > K``.

    ``S_crit`` is where the threshold changes sign; for ``S > S_crit``
    every class is inactive.  No artificial upper cap is imposed: the
    bracket is grown geometrically, which handles ``S_crit ~ 1/lam`` for
    arbitrarily small ``lam``.
    """
    lo = K + max(1e-12, 1e-14 * K)
    hi = K + 1.0
    for _ in range(2000):
        if _theta_float(hi, lam, K) < 0.0:
            break
        hi = K + 2.0 * (hi - K)
        if not math.isfinite(hi):  # pragma: no cover - defensive
            raise ArithmeticError("S_crit bracket overflow")
    else:  # pragma: no cover - defensive
        raise ArithmeticError("S_crit bracket expansion exhausted")

    X, unique = _refine_decreasing(
        lambda s: theta_iv(s, lam, K),
        lambda s: theta_prime_iv(s, lam, K),
        lo,
        hi,
        tol=1e-14,
    )
    certified = (
        unique
        and theta_iv(lo, lam, K).lo > 0.0
        and theta_iv(hi, lam, K).hi < 0.0
    )
    return X, certified


# ---------------------------------------------------------------------------
# Root isolation for g_p
# ---------------------------------------------------------------------------

@dataclass
class FaceCertificate:
    """Certified stationary points of one active-set face."""

    p: int
    roots: List[Interval]
    g_at_root: List[Interval]
    g_prime_at_root: List[Interval]
    bracket_sign_changes: int
    absence_verified: bool
    flags: List[str] = field(default_factory=list)
    unverified: List[str] = field(default_factory=list)

    @property
    def unique_simple(self) -> bool:
        """True when exactly one root exists and it is a strict minimum."""
        return (
            len(self.roots) == 1
            and self.g_prime_at_root[0].lo > 0.0
            and self.absence_verified
            and not self.flags
        )


def _refine_sign_bracket(
    gfun,
    dgfun,
    a: float,
    b: float,
    increasing: bool,
    tol: float = 1e-12,
    max_iter: int = 120,
) -> Tuple[Interval, bool]:
    """Isolate a root of ``g`` inside a verified sign-change bracket.

    All iterates are intersected with the interval Newton image, so no
    root of ``g`` inside ``[a, b]`` can be lost.  Returns the enclosure
    and whether ``g`` is certified monotone on it (which makes the root
    unique and certifies the second-order condition).
    """
    X = Interval(a, b)
    for _ in range(max_iter):
        if X.width <= tol * max(1.0, abs(X.hi)):
            break
        m = X.mid
        F = gfun(m)
        D = dgfun(X)
        if D.lo > 0.0 or D.hi < 0.0:
            newton = Interval.point(m) - F / D
            shrunk = X.intersect(newton)
            if shrunk is not None and shrunk.width < 0.9 * X.width:
                X = shrunk
                continue
        if increasing:
            if F.hi < 0.0:
                X = Interval(m, X.hi)
                continue
            if F.lo > 0.0:
                X = Interval(X.lo, m)
                continue
        else:
            if F.lo > 0.0:
                X = Interval(m, X.hi)
                continue
            if F.hi < 0.0:
                X = Interval(X.lo, m)
                continue
        break
    D = dgfun(X)
    monotone = D.lo > 0.0 or D.hi < 0.0
    return X, monotone


def _no_root_on(gfun, dgfun, a: float, b: float, depth: int = 0) -> bool:
    """True when ``g`` provably has no root in ``[a, b]``.

    Uses the sign of the derivative enclosure (monotonicity) plus the
    sign at *one* endpoint: an increasing function is positive on
    ``[a, b]`` as soon as ``g(a) > 0``, a decreasing one as soon as
    ``g(b) < 0``.  Inconclusive cells are subdivided a few times.
    """
    D = dgfun(Interval(a, b))
    if D.lo > 0.0:  # strictly increasing: min at a, max at b
        return gfun(a).lo > 0.0 or gfun(b).hi < 0.0
    if D.hi < 0.0:  # strictly decreasing: min at b, max at a
        return gfun(b).lo > 0.0 or gfun(a).hi < 0.0
    if depth >= 3 or b - a <= 1e-14 * max(1.0, abs(b)):
        return False
    m = 0.5 * (a + b)
    return _no_root_on(gfun, dgfun, a, m, depth + 1) and _no_root_on(
        gfun, dgfun, m, b, depth + 1
    )


def isolate_roots(
    eta_sorted: Sequence[float],
    p: int,
    lam: float,
    K: int,
    s_crit: Optional[Interval] = None,
    n_scan: int = 24,
    tol: float = 1e-12,
    verify_absence: bool = True,
) -> FaceCertificate:
    """Isolate every root of ``g_p`` on ``(K, S_hi)``.

    ``S_crit`` is *not* an upper bound for the roots: for ``S > S_crit``
    the threshold is negative, every class is active, and ``g_p`` only
    becomes positive at some ``S_hi > S_crit``.  The bracket is therefore
    grown until ``g_p(S_hi) > 0`` is certified.

    The scan uses cheap float evaluations to locate sign changes; every
    reported root is then certified with interval arithmetic, and
    (unless ``verify_absence`` is False) the remaining subintervals are
    checked to contain no root at all.
    """
    if s_crit is None:
        s_crit, _ = s_crit_enclosure(lam, K)
    flags: List[str] = []
    lo = float(K)
    hi = max(2.0 * K, float(s_crit.hi))
    if hi <= lo:  # pragma: no cover - degenerate
        return FaceCertificate(p, [], [], [], 0, False, ["empty_domain"])

    # Cheap float growth of the upper bracket, then one certified check.
    for _ in range(400):
        if g_p_float(hi, eta_sorted, p, lam, K) > 0.0:
            break
        hi = K + 1.5 * (hi - K)
    if g_p_iv(lo, eta_sorted, p, lam, K).hi >= 0.0:
        flags.append(f"left_endpoint_not_negative_p{p}")
    for _ in range(200):
        if g_p_iv(hi, eta_sorted, p, lam, K).lo > 0.0:
            break
        hi = K + 1.5 * (hi - K)
    else:  # pragma: no cover - defensive
        flags.append(f"no_positive_upper_bracket_p{p}")

    # Fast path: if g_p' has a fixed positive sign on a coarse partition
    # of the domain then g_p is strictly increasing, so there is exactly
    # one root and no absence scan is needed.
    edges = np.geomspace(lo * (1.0 + 1e-12), hi, 5)
    monotone = True
    try:
        for i in range(4):
            D = g_p_prime_iv(Interval(float(edges[i]), float(edges[i + 1])),
                             eta_sorted, p, lam, K)
            if D.lo <= 0.0:
                monotone = False
                break
    except (ArithmeticError, OverflowError, ZeroDivisionError):
        monotone = False
    if monotone:
        gfun = lambda s: g_p_iv(s, eta_sorted, p, lam, K)
        dgfun = lambda s: g_p_prime_iv(s, eta_sorted, p, lam, K)
        X, _ = _refine_sign_bracket(
            gfun, dgfun, float(edges[0]), hi, True, tol=tol
        )
        gx = gfun(X)
        dgx = dgfun(X)
        if not gx.contains_zero():
            flags.append(f"root_without_zero_p{p}")
        return FaceCertificate(
            p=p,
            roots=[X],
            g_at_root=[gx],
            g_prime_at_root=[dgx],
            bracket_sign_changes=1,
            absence_verified=True,
            flags=flags,
        )

    # Geometric scan grid; geometric spacing resolves the 1/S behaviour
    # near K as well as the slow decay towards the upper bracket.
    grid = np.geomspace(lo * (1.0 + 1e-12), hi, n_scan + 1)
    values = np.array([g_p_float(float(s), eta_sorted, p, lam, K) for s in grid])

    candidates: List[Tuple[float, float]] = []
    for i in range(n_scan):
        if values[i] * values[i + 1] < 0.0:
            candidates.append((float(grid[i]), float(grid[i + 1])))

    roots: List[Interval] = []
    g_roots: List[Interval] = []
    gp_roots: List[Interval] = []
    unverified: List[str] = []

    for a, b in candidates:
        ga = g_p_iv(a, eta_sorted, p, lam, K)
        gb = g_p_iv(b, eta_sorted, p, lam, K)
        if ga.hi < 0.0 and gb.lo > 0.0:
            increasing = True
        elif ga.lo > 0.0 and gb.hi < 0.0:
            increasing = False
        else:
            unverified.append(f"bracket [{a:.6g}, {b:.6g}]")
            continue
        X, monotone = _refine_sign_bracket(
            lambda s: g_p_iv(s, eta_sorted, p, lam, K),
            lambda s: g_p_prime_iv(s, eta_sorted, p, lam, K),
            a,
            b,
            increasing,
            tol=tol,
        )
        gx = g_p_iv(X, eta_sorted, p, lam, K)
        dgx = g_p_prime_iv(X, eta_sorted, p, lam, K)
        roots.append(X)
        g_roots.append(gx)
        gp_roots.append(dgx)
        if not monotone:
            flags.append(f"nonmonotone_root_p{p}")

    absence_ok = True
    if verify_absence:
        gfun = lambda s: g_p_iv(s, eta_sorted, p, lam, K)
        dgfun = lambda s: g_p_prime_iv(s, eta_sorted, p, lam, K)
        for i in range(n_scan):
            a, b = float(grid[i]), float(grid[i + 1])
            if any(r.lo <= b and a <= r.hi for r in roots):
                continue
            if not _no_root_on(gfun, dgfun, a, b):
                absence_ok = False
                unverified.append(f"[{a:.6g}, {b:.6g}]")
    if unverified:
        flags.append(
            f"absence_not_verified_p{p}: {len(unverified)} unproven cell(s)"
        )

    return FaceCertificate(
        p=p,
        roots=roots,
        g_at_root=g_roots,
        g_prime_at_root=gp_roots,
        bracket_sign_changes=len(candidates),
        absence_verified=absence_ok,
        flags=flags,
        unverified=unverified,
    )




# ---------------------------------------------------------------------------
# Solve + certificate
# ---------------------------------------------------------------------------

CERTIFICATE_VERSION = "2.0"


@dataclass
class Certificate:
    """Machine-checkable record of one certified solution."""

    status: str
    K: int
    lam: float
    S: float
    S_enclosure: Tuple[float, float]
    p: int
    alpha: List[float]
    alpha_enclosures: List[Tuple[float, float]]
    loss: float
    kkt_residual: float
    sosc_margin: float
    theta: float
    theta_enclosure: Tuple[float, float]
    roots_per_face: Dict[str, int]
    flags: List[str] = field(default_factory=list)
    unverified_cells: Dict[str, List[str]] = field(default_factory=dict)
    s_crit: Optional[Tuple[float, float]] = None
    method: str = "face-enumeration-interval"
    version: str = CERTIFICATE_VERSION

    @property
    def is_certified(self) -> bool:
        """True when no flag was raised and every check passed."""
        return self.status == "certified"

    def to_dict(self) -> dict:
        """JSON-serialisable representation."""
        return {
            "status": self.status,
            "K": int(self.K),
            "lam": float(self.lam),
            "S": float(self.S),
            "S_enclosure": [float(x) for x in self.S_enclosure],
            "p": int(self.p),
            "alpha": [float(a) for a in self.alpha],
            "alpha_enclosures": [[float(a), float(b)]
                                 for a, b in self.alpha_enclosures],
            "loss": float(self.loss),
            "kkt_residual": float(self.kkt_residual),
            "sosc_margin": float(self.sosc_margin),
            "theta": float(self.theta),
            "theta_enclosure": [float(x) for x in self.theta_enclosure],
            "roots_per_face": dict(self.roots_per_face),
            "unverified_cells": {k: list(v)
                                 for k, v in self.unverified_cells.items()},
            "flags": list(self.flags),
            "s_crit": None if self.s_crit is None else [float(x) for x in self.s_crit],
            "method": self.method,
            "version": self.version,
        }

    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        """Serialise to JSON, optionally writing it to ``path``."""
        text = json.dumps(self.to_dict(), indent=indent, sort_keys=True)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text


def _kkt_residual(
    alpha: np.ndarray,
    eta: np.ndarray,
    theta: float,
    lam: float,
) -> float:
    """Max KKT violation of the box-constrained stationarity system."""
    worst = 0.0
    for a, e in zip(alpha, eta):
        if a > 1.0 + 1e-12:
            value = e / a - lam * (a - 1.0) * polygamma(1, a) - theta
            worst = max(worst, abs(value))
        else:
            worst = max(worst, max(0.0, e - theta))
    return worst


def solve(
    eta: Sequence[float] | np.ndarray,
    lam: float,
    K: Optional[int] = None,
    tol: float = 1e-12,
    n_scan: int = 24,
    verify_absence: bool = True,
) -> Tuple[float, int, np.ndarray, Certificate]:
    """Certified face enumeration for the Dirichlet-KL problem.

    Returns ``(S, p, alpha, certificate)`` with ``alpha`` in the original
    class order.  The certificate records enclosures of every reported
    quantity, the number of roots isolated on each active-set face and
    any flag that prevented a fully rigorous statement.
    """
    eta = np.asarray(eta, dtype=float).ravel()
    if K is None:
        K = eta.size
    if K != eta.size:
        raise ValueError(f"K={K} does not match len(eta)={eta.size}")
    if lam <= 0.0:
        raise ValueError("lam must be positive")
    if np.any(eta < 0.0):
        raise ValueError("eta must be non-negative")
    total = float(np.sum(eta))
    if total <= 0.0:
        raise ValueError("eta must have a positive sum")
    eta = eta / total

    order = np.argsort(eta)[::-1]
    eta_sorted = eta[order]
    inverse = np.argsort(order)

    s_crit, s_crit_certified = s_crit_enclosure(lam, K)
    flags: List[str] = []
    if not s_crit_certified:
        flags.append("s_crit_not_certified")

    roots_per_face: Dict[str, int] = {}
    unverified_cells: Dict[str, List[str]] = {}
    candidates: List[dict] = []

    for p in range(1, K + 1):
        face = isolate_roots(
            eta_sorted,
            p,
            lam,
            K,
            s_crit=s_crit,
            n_scan=n_scan,
            tol=tol,
            verify_absence=verify_absence,
        )
        roots_per_face[str(p)] = len(face.roots)
        if face.unverified:
            unverified_cells[str(p)] = list(face.unverified)
        flags.extend(face.flags)

        for X, dgx in zip(face.roots, face.g_prime_at_root):
            theta_x = theta_iv(X, lam, K)
            alpha_iv = [
                alpha_enclosure(float(eta_sorted[i]), theta_x, lam)[0]
                for i in range(p)
            ]
            kkt_ok = True
            for i in range(p):
                if float(eta_sorted[i]) <= theta_x.hi:
                    kkt_ok = False       # activity of class i not certified
            for j in range(p, K):
                if float(eta_sorted[j]) > theta_x.lo:
                    kkt_ok = False       # inactivity of class j not certified
            if not kkt_ok:
                continue

            theta_mid = theta_x.mid
            alpha_sorted = np.ones(K)
            for i in range(p):
                alpha_sorted[i] = max(
                    1.0, _alpha_float(float(eta_sorted[i]), theta_mid, lam)
                )
            alpha = alpha_sorted[inverse]
            candidates.append(
                {
                    "p": p,
                    "X": X,
                    "alpha_sorted": alpha_sorted,
                    "alpha": alpha,
                    "alpha_iv": alpha_iv,
                    "theta": theta_x,
                    "loss": float(compute_loss(alpha, eta, lam)),
                    "sosc": float(dgx.lo),
                    "roots_in_face": len(face.roots),
                    "absence": face.absence_verified,
                }
            )

    if not candidates:
        alpha_prior = np.ones(K)
        cert = Certificate(
            status="failed",
            K=K,
            lam=float(lam),
            S=float(K),
            S_enclosure=(float(K), float(K)),
            p=0,
            alpha=[1.0] * K,
            alpha_enclosures=[(1.0, 1.0)] * K,
            loss=float(compute_loss(alpha_prior, eta, lam)),
            kkt_residual=float("nan"),
            sosc_margin=float("nan"),
            theta=float("nan"),
            theta_enclosure=(float("nan"), float("nan")),
            roots_per_face=roots_per_face,
            flags=flags + ["no_admissible_face"],
            unverified_cells=unverified_cells,
            s_crit=(s_crit.lo, s_crit.hi),
        )
        return float(K), 0, alpha_prior, cert

    best = min(
        candidates,
        key=lambda c: (not (c["roots_in_face"] == 1 and c["absence"]), c["loss"]),
    )
    X = best["X"]
    theta_x = best["theta"]
    sosc = best["sosc"]
    residual = _kkt_residual(
        best["alpha"], eta, theta_x.mid, lam
    ) + abs(float(np.sum(best["alpha"])) - X.mid)

    # alpha enclosures are stored in the original class order, matching
    # ``alpha``; inactive classes contribute the exact value 1.
    alpha_sorted_iv = list(best["alpha_iv"]) + [Interval.point(1.0)] * (
        K - int(best["p"])
    )
    alpha_enclosures = [
        (alpha_sorted_iv[j].lo, alpha_sorted_iv[j].hi) for j in inverse
    ]

    certified = best["roots_in_face"] == 1 and bool(best["absence"])
    if best["roots_in_face"] != 1:
        flags.append("multiple_roots_on_face")
    if not best["absence"]:
        flags.append("absence_not_verified")
    if not (sosc > 0.0):
        flags.append("sosc_not_certified")
    if not (theta_x.lo > -lam and theta_x.hi < 1.0 / K):
        flags.append("theta_out_of_range")

    status = "certified" if (certified and sosc > 0.0 and not flags) else (
        "certified_with_flags"
    )

    cert = Certificate(
        status=status,
        K=K,
        lam=float(lam),
        S=X.mid,
        S_enclosure=(X.lo, X.hi),
        p=int(best["p"]),
        alpha=[float(a) for a in best["alpha"]],
        alpha_enclosures=alpha_enclosures,
        loss=float(best["loss"]),
        kkt_residual=float(residual),
        sosc_margin=float(sosc),
        theta=theta_x.mid,
        theta_enclosure=(theta_x.lo, theta_x.hi),
        roots_per_face=roots_per_face,
        flags=sorted(set(flags)),
        unverified_cells=unverified_cells,
        s_crit=(s_crit.lo, s_crit.hi),
    )
    return float(X.mid), int(best["p"]), best["alpha"].copy(), cert


def solve_certified(
    eta: Sequence[float] | np.ndarray,
    lam: float,
    K: Optional[int] = None,
    **kwargs,
) -> Tuple[float, int, np.ndarray]:
    """Convenience wrapper returning only ``(S, p, alpha)``."""
    S, p, alpha, _ = solve(eta, lam, K, **kwargs)
    return S, p, alpha


def _g_p_reference(
    S: float,
    eta_sorted: np.ndarray,
    p: int,
    lam: float,
    K: int,
) -> float:
    """Reference ``g_p`` built on :mod:`src.core` (brentq-based ``alpha``)."""
    theta = theta_exact(S, lam, K)
    total = 0.0
    for i in range(p):
        total += max(1.0, solve_alpha_for_theta(float(eta_sorted[i]), theta, lam))
    return S - (K - p) - total


def verify_certificate(
    certificate: Certificate,
    eta: Optional[Sequence[float] | np.ndarray] = None,
    kkt_tol: float = 1e-8,
) -> dict:
    """Independent re-check of a certificate.

    The checks deliberately do **not** reuse the interval machinery that
    produced the certificate: ``g_p`` and ``alpha`` are rebuilt from
    :mod:`src.core` (brentq based) and compared against the enclosures.
    Returns ``{"ok": bool, "checks": {...}, "errors": [...]}``.
    """
    checks: Dict[str, bool] = {}
    errors: List[str] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = bool(ok)
        if not ok:
            errors.append(f"{name}: {detail}" if detail else name)

    cert = certificate
    K, lam, p = int(cert.K), float(cert.lam), int(cert.p)
    S_lo, S_hi = cert.S_enclosure
    record("enclosure_ordered", S_lo <= S_hi, f"[{S_lo}, {S_hi}]")
    record("enclosure_positive", S_lo >= float(K) - 1e-12,
           f"S_lo={S_lo} < K={K}")
    record("root_inside_enclosure", S_lo <= cert.S <= S_hi, f"S={cert.S}")
    record("p_in_range", 0 <= p <= K, f"p={p}")

    record("alpha_count", len(cert.alpha) == K, f"len={len(cert.alpha)}")
    alpha = np.asarray(cert.alpha, dtype=float)
    record("alpha_ge_one", bool(np.all(alpha >= 1.0 - 1e-12)),
           f"min={float(np.min(alpha))}")
    record("alpha_matches_enclosures",
           all(lo - 1e-9 <= a <= hi + 1e-9
               for a, (lo, hi) in zip(cert.alpha, cert.alpha_enclosures)),
           "value outside its enclosure")

    eta_arr = None
    if eta is not None:
        eta_arr = np.asarray(eta, dtype=float).ravel()
        record("eta_size", eta_arr.size == K, f"len(eta)={eta_arr.size}")

    sum_lo = sum(lo for lo, _ in cert.alpha_enclosures)
    sum_hi = sum(hi for _, hi in cert.alpha_enclosures)
    record("sum_contained", sum_lo <= S_hi + 1e-9 and sum_hi >= S_lo - 1e-9,
           f"sum=[{sum_lo}, {sum_hi}] vs S=[{S_lo}, {S_hi}]")
    record("sum_close", abs(float(np.sum(alpha)) - cert.S) <= kkt_tol,
           f"|sum-S|={abs(float(np.sum(alpha)) - cert.S):.3e}")

    th_lo, th_hi = cert.theta_enclosure
    theta_at_S = theta_exact(cert.S, lam, K)
    record("theta_inside_enclosure", th_lo - 1e-9 <= theta_at_S <= th_hi + 1e-9,
           f"theta(S)={theta_at_S:.16g} enclosure=[{th_lo}, {th_hi}]")
    if p >= 1:
        record("theta_below_one_over_K", theta_at_S < 1.0 / K,
               f"theta={theta_at_S} >= 1/K={1.0 / K}")
        record("theta_above_minus_lam", theta_at_S > -lam,
               f"theta={theta_at_S} <= -lam={-lam}")




    # --- root + second order condition (independent reference) --------
    if eta_arr is not None and eta_arr.size == K and p >= 1:
        eta_sorted = np.sort(eta_arr)[::-1]
        pad = max(1e-9, 1e-6 * max(abs(S_lo), 1.0))
        g_lo = _g_p_reference(S_lo - pad, eta_sorted, p, lam, K)
        g_hi = _g_p_reference(S_hi + pad, eta_sorted, p, lam, K)
        record("sign_change", g_lo < 0.0 < g_hi,
               f"g(lo)={g_lo:.3e} g(hi)={g_hi:.3e}")

        h_step = max(1e-7, 1e-6 * abs(cert.S))
        g_plus = _g_p_reference(cert.S + h_step, eta_sorted, p, lam, K)
        g_minus = _g_p_reference(cert.S - h_step, eta_sorted, p, lam, K)
        g_prime = (g_plus - g_minus) / (2.0 * h_step)
        record("sosc_positive", g_prime > 0.0, f"g_p'(S) approx {g_prime:.3e}")
        record("sosc_margin_consistent",
               abs(g_prime - cert.sosc_margin) <= 1e-3 * max(1.0, abs(g_prime)),
               f"certificate={cert.sosc_margin:.6e} reference={g_prime:.6e}")

        # --- alpha / KKT, recomputed from scratch --------------------
        alpha_ref = np.ones(K)
        for i in range(p):
            alpha_ref[i] = max(1.0, solve_alpha_for_theta(
                float(eta_sorted[i]), theta_at_S, lam))
        record("alpha_reference",
               float(np.max(np.abs(alpha_ref - np.sort(alpha)[::-1]))) <= 1e-7,
               "recomputed alpha differs")

        worst = 0.0
        for i in range(p):
            value = (float(eta_sorted[i]) / alpha_ref[i]
                     - lam * (alpha_ref[i] - 1.0) * polygamma(1, alpha_ref[i]))
            worst = max(worst, abs(value - theta_at_S))
        for j in range(p, K):
            worst = max(worst, max(0.0, float(eta_sorted[j]) - theta_at_S))
        record("kkt_stationarity", worst <= kkt_tol, f"max violation {worst:.3e}")

        loss_ref = float(compute_loss(alpha_ref[np.argsort(
            np.argsort(eta_arr)[::-1])], eta_arr, lam))
        record("loss_consistent",
               abs(loss_ref - cert.loss) <= 1e-8 * max(1.0, abs(cert.loss)),
               f"certificate={cert.loss:.12g} reference={loss_ref:.12g}")

    record("status_consistent",
           (cert.status == "certified") == (len(cert.flags) == 0),
           f"status={cert.status} flags={cert.flags}")

    return {"ok": all(checks.values()), "checks": checks, "errors": errors}
