"""Tests for the post-hoc toolkit (:mod:`src.posthoc`).

The reference values come from :func:`src.solver.algorithm_1_exact` applied
sample by sample, i.e. from the batch-free code path.
"""

import numpy as np
import pytest

from src.posthoc import (
    active_set_score,
    mean_vacuity,
    solve_geometry,
    target_lambda,
    vacuity_score,
)
from src.solver import algorithm_1_exact


@pytest.fixture(scope="module")
def eta_batch():
    """Small batch of Dirichlet-drawn softmax vectors."""
    rng = np.random.default_rng(17)
    return rng.dirichlet(np.full(6, 0.4), size=12)


def test_solve_geometry_matches_single_sample(eta_batch):
    for lam in (0.03, 0.3, 3.0):
        S, p = solve_geometry(eta_batch, lam)
        for i, eta in enumerate(eta_batch):
            S_ref, p_ref, _ = algorithm_1_exact(eta, lam, eta.size)
            assert S[i] == pytest.approx(S_ref, rel=1e-12)
            assert p[i] == p_ref
        assert S.shape == (len(eta_batch),)
        assert p.dtype.kind in "iu"


def test_solve_geometry_normalizes_rows(eta_batch):
    scaled = eta_batch * 3.7
    S_a, p_a = solve_geometry(eta_batch, 0.1)
    S_b, p_b = solve_geometry(scaled, 0.1)
    assert np.allclose(S_a, S_b, rtol=1e-12)
    assert np.array_equal(p_a, p_b)


def test_solve_geometry_rejects_bad_input(eta_batch):
    with pytest.raises(ValueError):
        solve_geometry(eta_batch, 0.0)
    with pytest.raises(ValueError):
        solve_geometry(eta_batch, 0.1, K=5)


def test_vacuity_and_active_set_scores(eta_batch):
    S, p = solve_geometry(eta_batch, 0.1)
    u = vacuity_score(S, 6)
    assert np.allclose(u, 6.0 / S)
    assert np.allclose(active_set_score(p), p.astype(float))
    assert np.all((u > 0.0) & (u <= 1.0))
    with pytest.raises(ValueError):
        vacuity_score(np.array([0.0, 1.0]), 6)


def test_predictive_alpha_star_never_sharpens(eta_batch):
    """``alpha*(lam)/S*`` only ever flattens ``eta``.

    This is the structural finding behind the negative pilots: the solution
    family runs from ``eta`` (``lam -> 0``) to uniform (``lam -> inf``), so the
    post-hoc predictive can never raise the top probability or lower the
    entropy.  Guards against a solver change that would silently start
    extrapolating *beyond* the model's softmax.
    """
    def entropy(prob):
        return -(prob * np.log(np.clip(prob, 1e-300, None))).sum()

    K = eta_batch.shape[1]
    for lam in (0.03, 0.3, 3.0):
        for eta in eta_batch:
            S, _, alpha = algorithm_1_exact(eta, lam, K)
            pi = alpha / S
            assert pi.max() <= eta.max() + 1e-9
            assert entropy(pi) >= entropy(eta) - 1e-9


def test_mean_vacuity_is_increasing_in_lambda(eta_batch):
    """Bisection in :func:`target_lambda` needs this monotonicity."""
    lams = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    values = [mean_vacuity(eta_batch, lam) for lam in lams]
    assert all(b > a for a, b in zip(values, values[1:])), values


def test_target_lambda_round_trip(eta_batch):
    target = mean_vacuity(eta_batch, 0.1)
    lam = target_lambda(eta_batch, target, tol=1e-3)
    assert mean_vacuity(eta_batch, lam) == pytest.approx(target, abs=2e-3)


def test_target_lambda_rejects_unattainable_target(eta_batch):
    with pytest.raises(ValueError):
        target_lambda(eta_batch, 1.0, lam_bounds=(0.1, 10.0))
    with pytest.raises(ValueError):
        target_lambda(eta_batch, 0.0)
