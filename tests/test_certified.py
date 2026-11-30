"""Tests for the interval-arithmetic certified solver.

Every reference value is produced by an independent code path
(:mod:`scipy.optimize.brentq` on the :mod:`src.core` functions, or a
constrained numeric minimisation), never by the interval machinery under
test.  Enclosures must always *contain* the reference and stay tight.
"""

import json

import numpy as np
import pytest
from scipy.optimize import minimize

from src.certified import (
    CERTIFICATE_VERSION,
    Certificate,
    alpha_enclosure,
    g_p_float,
    g_p_iv,
    g_p_prime_iv,
    isolate_roots,
    s_crit_enclosure,
    solve,
    solve_certified,
    theta_iv,
    verify_certificate,
)
from src.core import compute_loss, solve_alpha_for_theta, theta_exact
from src.rigorous import Interval
from src.solver import algorithm_1_exact, compute_S_crit

K_TEST = 5
LAM_TEST = 0.1


@pytest.fixture(scope="module")
def solutions():
    """Two certified problems reused by several tests (solve is slow)."""
    rng = np.random.default_rng(7)
    out = []
    for _ in range(2):
        eta = rng.dirichlet(np.full(K_TEST, 0.4))
        S, p, alpha, cert = solve(eta, LAM_TEST, K_TEST)
        out.append((eta, S, p, alpha, cert))
    return out


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("eta", [1e-6, 0.01, 0.25, 0.5, 4.0])
@pytest.mark.parametrize("S", [5.0001, 6.0, 9.0, 14.0, 40.0])
def test_theta_enclosure_contains_reference(eta, S):
    iv = theta_iv(S, LAM_TEST, K_TEST)
    ref = theta_exact(S, LAM_TEST, K_TEST)
    assert iv.lo <= ref <= iv.hi, (S, iv, ref)
    assert iv.width <= 1e-12 * max(abs(ref), 1e-30) + 1e-16


def test_s_crit_enclosure_contains_brentq_root():
    iv, certified = s_crit_enclosure(LAM_TEST, K_TEST)
    ref = compute_S_crit(LAM_TEST, K_TEST)
    assert certified
    assert iv.lo <= ref <= iv.hi, (iv, ref)
    assert iv.width <= 1e-9 * ref


@pytest.mark.parametrize("eta", [1e-4, 0.05, 0.3, 0.55, 1.0])
@pytest.mark.parametrize("theta", [-0.099, -0.05, 0.0, 0.05, 0.1])
def test_alpha_enclosure_contains_reference(eta, theta):
    if theta >= eta:
        pytest.skip("class inactive: alpha is exactly 1")
    iv, _ = alpha_enclosure(eta, theta, LAM_TEST)
    ref = solve_alpha_for_theta(eta, theta, LAM_TEST)
    assert iv.lo <= ref <= iv.hi, (eta, theta, iv, ref)
    assert iv.lo >= 1.0
    assert iv.width <= 1e-8 * max(1.0, ref)


@pytest.mark.parametrize("eta", [0.2, 0.5])
def test_alpha_enclosure_at_activation_boundary(eta):
    """theta == eta gives alpha == 1 exactly; the enclosure must be valid."""
    iv, _ = alpha_enclosure(eta, eta, LAM_TEST)
    assert iv.lo <= 1.0 <= iv.hi
    assert iv.lo >= 1.0 - 1e-12
    assert iv.width <= 1e-9


def test_alpha_enclosure_random_containment():
    """Randomised stress test of the fast bracket path of ``alpha_enclosure``.

    Includes wide ``theta`` intervals (where several classes flip activity),
    tiny ``lam`` and both tight and loose ``eta``.  The reference is a
    high-precision ``brentq`` on the *float* ``h`` of :mod:`src.core`, so
    containment failures would show up as a genuine rigor bug.
    """
    rng = np.random.default_rng(11)
    for _ in range(200):
        lam = float(10.0 ** rng.uniform(-4.0, 1.5))
        eta = float(rng.uniform(1e-6, 0.9))
        theta_lo = float(rng.uniform(-lam * 0.9, eta * 0.999))
        theta_hi = min(eta * 0.999, theta_lo + float(rng.uniform(0.0, 0.3)))
        iv, flag = alpha_enclosure(eta, Interval(theta_lo, theta_hi), lam)
        for theta in (theta_lo, theta_hi, 0.5 * (theta_lo + theta_hi)):
            ref = solve_alpha_for_theta(eta, theta, lam)
            assert iv.lo <= ref + 1e-12 <= iv.hi + 1e-12, (eta, theta, lam, iv, ref)
        assert iv.lo >= 1.0 - 1e-15
        if flag:
            assert iv.width <= 1e-8 * max(1.0, iv.hi)


def test_g_p_prime_matches_finite_difference():
    rng = np.random.default_rng(3)
    eta_sorted = np.sort(rng.dirichlet(np.full(6, 0.5)))[::-1]
    for p in (1, 4, 6):
        for S in (7.0, 11.0, 20.0):
            h = 1e-5 * S
            fd = (g_p_float(S + h, eta_sorted, p, LAM_TEST, 6)
                  - g_p_float(S - h, eta_sorted, p, LAM_TEST, 6)) / (2 * h)
            iv = g_p_prime_iv(Interval.point(S), eta_sorted, p, LAM_TEST, 6)
            assert iv.width <= 1e-9 * max(1.0, abs(iv.mid))
            assert abs(iv.mid - fd) <= 1e-6 * max(1.0, abs(fd)), (p, S, iv, fd)


def test_g_p_iv_contains_float_value():
    rng = np.random.default_rng(5)
    eta_sorted = np.sort(rng.dirichlet(np.full(5, 0.4)))[::-1]
    for p in (1, 3, 5):
        iv = g_p_iv(Interval(9.0, 9.5), eta_sorted, p, LAM_TEST, 5)
        for S in (9.0, 9.25, 9.5):
            assert iv.lo <= g_p_float(S, eta_sorted, p, LAM_TEST, 5) <= iv.hi



# ---------------------------------------------------------------------------
# Root isolation
# ---------------------------------------------------------------------------

def test_isolate_roots_matches_dense_scan():
    """Every certified root contains a brentq root and no root is missed."""
    from scipy.optimize import brentq

    rng = np.random.default_rng(11)
    eta = rng.dirichlet(np.full(4, 0.5))
    eta_sorted = np.sort(eta)[::-1]
    s_crit, _ = s_crit_enclosure(LAM_TEST, 4)

    def g_ref(S, p):
        """Clamped KKT extension of g_p, built on src.core's alpha solve."""
        theta = theta_exact(S, LAM_TEST, 4)
        total = sum(max(1.0, solve_alpha_for_theta(float(eta_sorted[i]),
                                                  theta, LAM_TEST))
                    for i in range(p))
        return S - (4 - p) - total

    for p in range(1, 5):
        face = isolate_roots(eta_sorted, p, LAM_TEST, 4, s_crit=s_crit)
        hi = max(face.roots[-1].hi, float(s_crit.hi)) if face.roots \
            else float(s_crit.hi)
        grid = np.linspace(4.0 + 1e-4, hi * 1.5, 4000)
        values = np.array([g_ref(s, p) for s in grid])
        ref_roots = []
        for i in range(grid.size - 1):
            if values[i] * values[i + 1] < 0.0:
                ref_roots.append(
                    brentq(lambda s: g_ref(s, p), grid[i], grid[i + 1],
                           xtol=1e-14, rtol=1e-14)
                )
        assert len(face.roots) == len(ref_roots), (p, face.roots, ref_roots)
        for iv, ref in zip(face.roots, ref_roots):
            assert iv.lo - 1e-8 <= ref <= iv.hi + 1e-8, (p, iv, ref)
        assert face.absence_verified, (p, face.flags)
        assert face.unique_simple, (p, face.flags, face.g_prime_at_root)


# ---------------------------------------------------------------------------
# End-to-end certificate
# ---------------------------------------------------------------------------

def test_solve_matches_numeric_minimum(solutions):
    """The certified optimum matches SLSQP on the box-constrained problem."""
    for eta, S, p, alpha, cert in solutions:
        res = minimize(
            lambda a: compute_loss(a, eta, LAM_TEST),
            x0=np.maximum(alpha, 1.5),
            method="SLSQP",
            bounds=[(1.0, None)] * K_TEST,
            options={"ftol": 1e-15, "maxiter": 500},
        )
        assert compute_loss(alpha, eta, LAM_TEST) <= res.fun + 1e-9, (p, S)
        assert abs(np.sum(alpha) - S) <= 1e-6 * S
        assert cert.status == "certified", cert.flags



def test_solve_never_worse_than_legacy_algorithm_1(solutions):
    """The certified optimum is at least as good as ``algorithm_1_exact``.

    ``algorithm_1_exact`` builds its brackets with
    :func:`src.core.compute_g_p`, which used to return the sentinel ``1e9``
    as soon as an active class had ``alpha <= 1`` (see the note in
    ``README.md``).  That sentinel was positive at both ends of a bracket
    and therefore hid whole faces: for the first fixture only ``p = 1``
    was reported, although ``p = 3`` attains a strictly smaller loss.
    The sentinel has since been replaced by the continuous extension
    ``sum_i alpha_i = S - (K - p)``, so both solvers must now agree; the
    inequality is kept as the invariant that must hold in any case.
    """
    for eta, S, p, alpha, cert in solutions:
        S_ref, p_ref, alpha_ref = algorithm_1_exact(eta, LAM_TEST, eta.size)[:3]
        loss = compute_loss(alpha, eta, LAM_TEST)
        loss_ref = compute_loss(alpha_ref, eta, LAM_TEST)
        assert loss <= loss_ref + 1e-9, (p, p_ref, S, S_ref)
        assert loss == pytest.approx(loss_ref, abs=1e-8), (p, p_ref, S, S_ref)
        assert p == p_ref, (p, p_ref, S, S_ref)



    """Active classes exceed theta, inactive ones are pinned at alpha == 1."""
    for eta, S, p, alpha, cert in solutions:
        order = np.argsort(eta)[::-1]
        eta_sorted = eta[order]
        alpha_sorted = alpha[order]
        theta = cert.theta
        for i in range(p):
            assert eta_sorted[i] > theta
            assert alpha_sorted[i] >= 1.0
        for j in range(p, K_TEST):
            assert eta_sorted[j] <= theta
            assert alpha_sorted[j] == 1.0
        assert cert.sosc_margin > 0.0
        assert cert.kkt_residual <= 1e-10


def test_certificate_json_roundtrip(tmp_path, solutions):
    eta, S, p, alpha, cert = solutions[0]
    path = tmp_path / "certificate.json"
    text = cert.to_json(str(path))
    assert path.read_text(encoding="utf-8") == text
    payload = json.loads(text)
    assert payload["version"] == CERTIFICATE_VERSION
    assert payload["status"] == "certified"
    assert payload["p"] == p
    assert payload["K"] == K_TEST
    assert payload["S_enclosure"][0] <= payload["S"] <= payload["S_enclosure"][1]
    assert len(payload["alpha"]) == K_TEST
    assert len(payload["alpha_enclosures"]) == K_TEST

    restored = Certificate(
        status=payload["status"],
        K=payload["K"],
        lam=payload["lam"],
        S=payload["S"],
        S_enclosure=tuple(payload["S_enclosure"]),
        p=payload["p"],
        alpha=payload["alpha"],
        alpha_enclosures=[tuple(a) for a in payload["alpha_enclosures"]],
        loss=payload["loss"],
        kkt_residual=payload["kkt_residual"],
        sosc_margin=payload["sosc_margin"],
        theta=payload["theta"],
        theta_enclosure=tuple(payload["theta_enclosure"]),
        roots_per_face=payload["roots_per_face"],
        flags=payload["flags"],
        s_crit=tuple(payload["s_crit"]),
    )
    assert restored.to_dict() == payload
    assert verify_certificate(restored, eta)["ok"]


def test_alpha_enclosures_sum_to_S(solutions):
    for eta, S, p, alpha, cert in solutions:
        lo = sum(a for a, _ in cert.alpha_enclosures)
        hi = sum(b for _, b in cert.alpha_enclosures)
        assert lo <= S + 1e-9
        assert hi >= S - 1e-9
        assert hi - lo <= 1e-7 * S


def test_solve_certified_wrapper(solutions):
    eta, S, p, alpha, cert = solutions[0]
    S2, p2, alpha2 = solve_certified(eta, LAM_TEST, K_TEST)
    assert p2 == p
    assert abs(S2 - S) <= 1e-9 * S
    assert np.allclose(alpha2, alpha, rtol=1e-9, atol=1e-12)


def test_invalid_inputs():
    eta = np.full(3, 1.0 / 3.0)
    with pytest.raises(ValueError):
        solve(eta, -0.1, 3)
    with pytest.raises(ValueError):
        solve(eta, 0.1, 4)
    with pytest.raises(ValueError):
        solve(np.array([1.0, -0.1, 0.1]), 0.1, 3)
    with pytest.raises(ValueError):
        solve(np.zeros(3), 0.1, 3)


def test_certificate_verifies(solutions):
    for eta, S, p, alpha, cert in solutions:
        report = verify_certificate(cert, eta)
        assert report["ok"], report["errors"]
        assert all(report["checks"].values())
