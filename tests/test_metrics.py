"""Tests for the OOD detection metrics in :mod:`src.metrics`.

The energy score is checked against its definition
``E(z) = -T * log(sum_k exp(z_k / T))``, not against a reimplementation:
a shift of *all* logits of one sample by ``c`` must shift its energy by
``-c`` (the earlier implementation subtracted ``max_k z_k`` and lost that
dependence, which turned energy into a monotone function of MSP).
"""

import numpy as np
import pytest
from scipy.special import logsumexp

from src.metrics import (
    compute_auroc,
    compute_brier,
    compute_ece,
    compute_energy,
    compute_fpr_at_tpr,
    compute_msp,
    compute_nll,
    compute_vacuity,
)


@pytest.fixture(scope="module")
def logits():
    """Two batches of synthetic logits with a wide dynamic range."""
    rng = np.random.default_rng(0)
    return (
        rng.normal(scale=3.0, size=(64, 5)),
        rng.normal(scale=3.0, size=(64, 5)) * 8.0,
    )


def test_energy_matches_definition(logits):
    for z in logits:
        for T in (1.0, 0.5, 2.0):
            assert compute_energy(z, T=T) == pytest.approx(
                -T * logsumexp(z / T, axis=1), rel=1e-12, abs=1e-12
            )


def test_energy_is_not_shift_invariant(logits):
    """Shifting one sample's logits by ``c`` must change its energy by ``-c``."""
    z, _ = logits
    shift = np.full(z.shape[0], -7.5)
    shifted = z + shift[:, None]
    before = compute_energy(z)
    after = compute_energy(shifted)
    assert np.allclose(after, before - shift, atol=1e-9)


def test_energy_differs_from_msp_in_ranking():
    """Energy must not be a monotone function of the maximum probability."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(200, 4)) * np.array([1.0, 4.0, 4.0, 4.0])
    eta = np.exp(z - z.max(axis=1, keepdims=True))
    eta /= eta.sum(axis=1, keepdims=True)
    order_msp = np.argsort(compute_msp(eta))
    order_energy = np.argsort(compute_energy(z))
    assert not np.array_equal(order_msp, order_energy)


def test_msp_and_vacuity_shapes(logits):
    z, _ = logits
    eta = np.exp(z - z.max(axis=1, keepdims=True))
    eta /= eta.sum(axis=1, keepdims=True)
    msp = compute_msp(eta)
    assert msp.shape == (z.shape[0],)
    assert np.all(msp > 0.0) and np.all(msp <= 1.0)
    vac = compute_vacuity(np.full(10, 10.0), 5)
    assert np.allclose(vac, 0.5)


def test_auroc_and_fpr_extremes():
    perfect_id = np.array([10.0, 11.0, 12.0, 13.0])
    perfect_ood = np.array([0.0, 1.0, 2.0, 3.0])
    assert compute_auroc(perfect_id, perfect_ood) == pytest.approx(1.0)
    assert compute_auroc(perfect_id, perfect_ood, higher_is_id=False) == pytest.approx(0.0)
    # Negating the scores flips the direction of the comparison
    assert compute_auroc(-perfect_id, -perfect_ood) == pytest.approx(0.0)
    assert compute_auroc(-perfect_id, -perfect_ood, higher_is_id=False) == pytest.approx(1.0)
    assert compute_fpr_at_tpr(perfect_id, perfect_ood, higher_is_id=True) == 0.0
    assert compute_fpr_at_tpr(perfect_ood, perfect_id, higher_is_id=True) == 1.0


def test_ece_is_zero_for_a_perfect_forecast():
    labels = np.array([0, 1, 2, 0])
    probs = np.eye(3)[labels]
    assert compute_ece(probs, labels) == pytest.approx(0.0, abs=1e-9)
    assert compute_nll(probs, labels) == pytest.approx(0.0, abs=1e-9)
    assert compute_brier(probs, labels) == pytest.approx(0.0, abs=1e-9)


def test_ece_recovers_a_constant_confidence_gap():
    # Four samples that are all predicted wrong with confidence 0.75.
    labels = np.array([1, 1, 1, 1])
    probs = np.tile(np.array([0.75, 0.25]), (4, 1))
    assert compute_ece(probs, labels, n_bins=1) == pytest.approx(0.75)


def test_calibration_metrics_prefer_the_sharper_forecast():
    labels = np.array([0, 0, 1, 1])
    sharp = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    flat = np.full((4, 2), 0.5)
    # The flat forecast is right only half of the time but always says 0.5,
    # so it is *perfectly* calibrated; NLL and Brier still prefer sharpness.
    assert compute_nll(sharp, labels) < compute_nll(flat, labels)
    assert compute_brier(sharp, labels) < compute_brier(flat, labels)
    assert compute_ece(flat, labels) == pytest.approx(0.0, abs=1e-9)


def test_ece_punishes_overconfidence_on_a_coin_flip():
    # 50% accuracy announced with 99% confidence: ECE ~ 0.49.
    labels = np.array([0, 0, 1, 1])
    overconfident = np.tile(np.array([0.99, 0.01]), (4, 1))
    modest = np.tile(np.array([0.55, 0.45]), (4, 1))
    assert compute_ece(overconfident, labels) > compute_ece(modest, labels)
    assert compute_ece(overconfident, labels) == pytest.approx(0.49, abs=0.02)
