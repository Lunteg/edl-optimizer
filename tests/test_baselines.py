"""Tests for the feature-space baselines (:mod:`src.baselines`).

The invariants checked here are the ones the Pilot 5 numbers rest on: the kNN
score is the k-th order statistic of the distances, ``ReAct`` only ever lowers
activations, ``ASH`` prunes and shaves per sample, and the relative Mahalanobis
score collapses to zero when the class cloud and the background cloud coincide.
"""

import numpy as np
import pytest

from src.baselines import (
    ash_transform,
    knn_distance,
    linear_logits,
    react_clip,
    relative_mahalanobis,
)


@pytest.fixture(scope="module")
def blobs():
    """Two well-separated Gaussian blobs in 6-D."""
    rng = np.random.default_rng(3)
    first = rng.normal(size=(60, 6))
    second = rng.normal(size=(60, 6)) + 8.0
    return first, second


def test_knn_distance_is_zero_for_training_rows(blobs):
    first, _ = blobs
    # the Gram-matrix expansion costs ~1e-16 in squared distance, so the
    # returned (square-rooted) value can be ~1e-8 instead of exactly zero
    assert np.allclose(knn_distance(first, first[:4], k=1), 0.0, atol=1e-6)


def test_knn_distance_is_the_kth_order_statistic(blobs):
    first, second = blobs
    d1 = knn_distance(first, second, k=1)
    d5 = knn_distance(first, second, k=5)
    assert np.all(d5 >= d1 - 1e-12)

    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)  # noqa: E731
    brute = np.sort(np.linalg.norm(unit(first) - unit(second[:1]), axis=1))
    assert d5[0] == pytest.approx(brute[4], rel=1e-9)


def test_knn_normalisation_makes_scaled_queries_equivalent(blobs):
    first, second = blobs
    scaled = knn_distance(first, 5.0 * second, k=3, normalize=True)
    ref = knn_distance(first, second, k=3, normalize=True)
    assert np.allclose(scaled, ref, rtol=1e-9)
    raw_scaled = knn_distance(first, 5.0 * second, k=3, normalize=False)
    raw_ref = knn_distance(first, second, k=3, normalize=False)
    assert not np.allclose(raw_scaled, raw_ref)


def test_knn_chunking_matches_one_call(blobs):
    first, second = blobs
    assert np.allclose(knn_distance(first, second, k=4, chunk=7),
                       knn_distance(first, second, k=4, chunk=512))


def test_knn_rejects_shape_mismatch(blobs):
    first, second = blobs
    with pytest.raises(ValueError):
        knn_distance(first, second[:, :3])


def test_react_clip_caps_activations_at_the_reference_percentile(blobs):
    first, second = blobs
    threshold = np.percentile(first, 90.0)
    clipped = react_clip(second, first, pct=90.0)
    assert clipped.max() == pytest.approx(threshold)
    below = second < threshold
    assert np.allclose(clipped[below], second[below])


def test_react_clip_is_monotone_in_the_percentile(blobs):
    first, second = blobs
    assert react_clip(second, first, pct=50.0).sum() <= \
        react_clip(second, first, pct=95.0).sum()


def test_ash_transform_prunes_and_shaves_per_sample():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(5, 100))
    out = ash_transform(x, prune_pct=65.0, shave_pct=90.0)
    for row_in, row_out in zip(x, out):
        low = np.percentile(row_in, 65.0)
        high = np.percentile(row_in, 90.0)
        assert (row_out[row_in < low] == 0.0).all()
        assert row_out.max() == pytest.approx(high)
        middle = (row_in >= low) & (row_in <= high)
        assert np.allclose(row_out[middle], row_in[middle])


def test_ash_transform_validates_percentiles():
    with pytest.raises(ValueError):
        ash_transform(np.zeros((2, 3)), prune_pct=90.0, shave_pct=65.0)


def test_linear_logits_matches_the_definition():
    rng = np.random.default_rng(5)
    feats = rng.normal(size=(4, 3))
    weight = rng.normal(size=(2, 3))
    bias = rng.normal(size=2)
    expected = feats @ weight.T + bias
    assert np.allclose(linear_logits(feats, weight, bias), expected)
    evidential = linear_logits(feats, weight, bias, evidential=True)
    assert np.all(evidential >= 0.0)
    assert np.allclose(evidential, np.maximum(expected, 0.0))


def test_relative_mahalanobis_is_zero_for_a_single_class():
    rng = np.random.default_rng(7)
    feats = rng.normal(size=(200, 4))
    score = relative_mahalanobis(feats[:10], feats, np.zeros(200, dtype=int))
    assert np.allclose(score, 0.0, atol=1e-6)


def test_relative_mahalanobis_separates_shifted_points(blobs):
    first, second = blobs
    labels = np.array([0] * 30 + [1] * 30)
    train = np.vstack([first[:30], second[:30]])
    near = relative_mahalanobis(first[30:], train, labels)
    far = relative_mahalanobis(second[30:] + 20.0, train, labels)
    assert far.mean() > near.mean()


def test_relative_mahalanobis_rejects_underdetermined_class():
    rng = np.random.default_rng(9)
    train = rng.normal(size=(8, 8))
    with pytest.raises(ValueError):
        relative_mahalanobis(train[:2], train, np.zeros(8, dtype=int))
