"""Tests for the float face-enumeration solver in :mod:`src.solver`.

These tests pin the fix of a defect that affected every released table:
:func:`src.core.compute_g_p` returned the sentinel ``1e9`` as soon as one
of the classes on a face satisfied ``alpha <= 1`` instead of the
continuous extension ``max(1, alpha_i)``.  Since the sentinel is positive,
``g_p`` had the same sign at both ends of a bracket and whole faces were
silently skipped.

References are always independent of the code under test:

* a constrained multi-start ``SLSQP`` minimisation of the objective, and
* the interval certified solver :func:`src.certified.solve`.
"""

import numpy as np
import pytest
from scipy.optimize import minimize

from src.certified import solve
from src.core import compute_g_p, compute_loss, theta_exact
from src.solver import algorithm_1_batch, algorithm_1_exact, compute_S_crit

LAMS = (0.01, 0.1, 0.5, 2.0)


@pytest.fixture(scope="module")
def problems():
    """Random Dirichlet-softmax inputs reused by several tests."""
    rng = np.random.default_rng(2024)
    out = []
    for K in (5, 10):
        for conc in (0.1, 0.5, 2.0):
            for eta in rng.dirichlet(np.full(K, conc), size=2):
                out.append((eta, K))
    return out


# ---------------------------------------------------------------------------
# The defect itself
# ---------------------------------------------------------------------------

def test_g_p_is_negative_at_face_lower_bound(problems):
    """``g_p(K - p + eps) < 0`` for every face.

    This is exactly what the sentinel violated: it returned ``+1e9`` there,
    so no sign change could be bracketed and the face was skipped.
    """
    for eta, K in problems:
        eta_sorted = np.sort(eta)[::-1]
        for p in range(1, K + 1):
            lo = K - p + 1e-5
            g_lo = compute_g_p(lo, eta_sorted, p, 0.1, K)
            assert np.isfinite(g_lo)
            assert abs(g_lo) < 1e6, (p, g_lo)
            assert g_lo < 0.0, (K, p, g_lo)


def test_every_face_can_be_bracketed(problems):
    """Each face ``p = 1, ..., K`` admits a bracket with a sign change."""
    for eta, K in problems:
        eta_sorted = np.sort(eta)[::-1]
        for p in range(1, K + 1):
            lo = K - p + 1e-5
            hi = lo + 1.0
            for _ in range(100):
                if compute_g_p(hi, eta_sorted, p, 0.1, K) > 0:
                    break
                hi *= 1.5
            g_hi = compute_g_p(hi, eta_sorted, p, 0.1, K)
            assert g_hi > 0.0, (K, p, g_hi)


def test_g_p_is_continuous_in_S(problems):
    """No jump of the size of the removed sentinel anywhere on the scan grid."""
    eta, K = problems[0]
    eta_sorted = np.sort(eta)[::-1]
    grid = np.linspace(K + 1e-3, 5 * K, 400)
    for p in range(1, K + 1):
        vals = np.array([compute_g_p(s, eta_sorted, p, 0.1, K) for s in grid])
        assert np.all(np.isfinite(vals))
        assert np.max(np.abs(vals)) < 1e3
        # |g'| is O(1) here, so a step of ~1e-2 admits no jump; the old
        # sentinel produced jumps of 1e9 between neighbouring grid points.
        assert np.max(np.abs(np.diff(vals))) < 1.0, (p, np.max(np.abs(np.diff(vals))))


def test_reported_active_set_matches_alpha(problems):
    """``p*`` is the number of classes with ``alpha > 1``, not a face index."""
    for eta, K in problems:
        for lam in LAMS:
            _, p, alpha = algorithm_1_exact(eta, lam, K)
            assert p == int(np.sum(alpha > 1.0)), (K, lam, p, alpha)
            assert 1 <= p <= K
            assert np.all(alpha >= 1.0)


# ---------------------------------------------------------------------------
# Agreement with independent references
# ---------------------------------------------------------------------------

def test_solver_beats_or_matches_multistart_slsqp(problems):
    """The enumerated optimum is never worse than a constrained SLSQP run."""
    count = 0
    for eta, K in problems:
        for lam in (0.1, 1.0):
            S, p, alpha = algorithm_1_exact(eta, lam, K)
            loss = compute_loss(alpha, eta, lam)
            for offset in (0.0, 0.5, 1.0):
                res = minimize(
                    lambda a: compute_loss(a, eta, lam),
                    x0=np.ones(K) + offset + 0.1 * eta,
                    method="SLSQP",
                    bounds=[(1.0, None)] * K,
                    options={"ftol": 1e-15, "maxiter": 500},
                )
                assert loss <= res.fun + 1e-8, (K, lam, loss, res.fun)
            count += 1
    assert count == len(problems) * 2


def test_solver_matches_certified_solver():
    """Float enumeration and the interval certified solver agree.

    ``solve`` is slow (it isolates *every* root on every face), so only two
    inputs are checked here; the agreement on random Dirichlet draws is
    covered by ``tests/test_certified.py``.
    """
    rng = np.random.default_rng(5)
    for K in (5, 6):
        eta = rng.dirichlet(np.full(K, 0.4))
        for lam in (0.1, 0.5):
            S_f, p_f, a_f = algorithm_1_exact(eta, lam, K)
            S_c, p_c, a_c, cert = solve(eta, lam, K)
            assert p_f == p_c, (K, lam, p_f, p_c)
            assert S_f == pytest.approx(S_c, rel=1e-7), (K, lam, S_f, S_c)
            assert compute_loss(a_f, eta, lam) == pytest.approx(
                cert.loss, rel=1e-7
            ), (K, lam)
            assert cert.status in ("certified", "certified_with_flags")


def test_batch_matches_single_sample():
    """``algorithm_1_batch`` is a thin loop over ``algorithm_1_exact``."""
    rng = np.random.default_rng(9)
    eta_batch = rng.dirichlet(np.full(7, 0.5), size=5)
    S_b, p_b, a_b = algorithm_1_batch(eta_batch, 0.3, 7)
    for i, eta in enumerate(eta_batch):
        S, p, alpha = algorithm_1_exact(eta, 0.3, 7)
        assert S_b[i] == pytest.approx(S, rel=1e-12)
        assert p_b[i] == p
        assert np.allclose(a_b[i], alpha, atol=1e-12)


def test_kkt_and_consistency_of_the_returned_point(problems):
    """``sum(alpha) == S``, activity pattern and inactive classes at ``1``."""
    for eta, K in problems:
        lam = 0.5
        S, p, alpha = algorithm_1_exact(eta, lam, K)
        assert float(np.sum(alpha)) == pytest.approx(S, rel=1e-10)
        theta = theta_exact(S, lam, K)
        order = np.argsort(eta)[::-1]
        eta_sorted, alpha_sorted = eta[order], alpha[order]
        for i in range(p):
            assert eta_sorted[i] > theta
            assert alpha_sorted[i] > 1.0
        for j in range(p, K):
            assert eta_sorted[j] <= theta + 1e-9
            assert alpha_sorted[j] == 1.0


def test_s_crit_forces_all_classes_active():
    """Above ``S_crit`` the threshold is negative, so no class can drop out."""
    for K in (5, 10):
        for lam in LAMS:
            s_crit = compute_S_crit(lam, K)
            assert theta_exact(1.05 * s_crit, lam, K) < 0.0
            assert theta_exact(0.95 * s_crit, lam, K) > 0.0

