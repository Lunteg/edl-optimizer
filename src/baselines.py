"""
Feature-space baselines for OOD detection
=========================================
Training-free detectors that operate on the penultimate activations of an
already trained network.  They are the modern comparators the post-hoc
Dirichlet toolkit has to beat; every one of them needs only features (and, for
``ReAct``/``ASH``, the linear head), so they can be evaluated offline from a
feature cache without touching images or retraining anything.

Scores
------
* ``KNN``   -- distance to the ``k``-th nearest training feature (Sun et al.,
  2022).  Higher = more OOD.
* ``ReAct`` -- activations clipped at a high percentile of the ID *training*
  activations, then the energy score of the head applied to the clipped
  features (Sun et al., 2021).
* ``ASH``   -- per-sample pruning of small activations and shaving of large
  ones, then the same energy score (Djurisic et al., 2023).
* ``RMD``   -- relative Mahalanobis distance: distance to the nearest
  class-conditional Gaussian minus distance to the background Gaussian fitted
  on all ID data (Ren et al., 2021).  Higher = more OOD.

All functions are pure ``numpy``: no torch import, no state.  They are
*inductive* in the sense that only ID training features enter any fit; OOD
features are only ever scored.

References
----------
* Sun, Y. et al. "Out-of-Distribution Detection with Deep Nearest Neighbors."
  ICML 2022.
* Sun, Y. et al. "ReAct: Out-of-Distribution Detection With Rectified
  Activations." ICLR 2022.
* Djurisic, A. et al. "Extremely Simple Activation Shaping for
  Out-of-Distribution Detection." ICLR 2023.
* Ren, J. et al. "A Simple Fix to Mahalanobis Distance for Improving
  Near-OOD Detection." NeurIPS 2021 workshop.
"""

import numpy as np


def _l2_normalize(feats: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation with a guard against zero rows."""
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / np.maximum(norms, 1e-12)


def knn_distance(
    train_feats: np.ndarray,
    query_feats: np.ndarray,
    k: int = 10,
    normalize: bool = True,
    chunk: int = 512,
) -> np.ndarray:
    """Distance to the ``k``-th nearest training feature.

    Parameters
    ----------
    train_feats : np.ndarray
        ID training features of shape ``(M, d)``; the kNN reference pool.
    query_feats : np.ndarray
        Features to score, shape ``(N, d)``.
    k : int, optional
        Neighbourhood size (default: 10).  The score is the distance to the
        ``k``-th neighbour, not the mean over the neighbourhood.
    normalize : bool, optional
        L2-normalise both sides first, as in Sun et al. (default: True).
    chunk : int, optional
        Number of queries scored at once; keeps the distance matrix small
        (default: 512).

    Returns
    -------
    np.ndarray
        Distance to the ``k``-th neighbour per query, shape ``(N,)``;
        higher = more OOD.
    """
    train = np.asarray(train_feats, dtype=float)
    query = np.asarray(query_feats, dtype=float)
    if train.ndim != 2 or query.ndim != 2 or train.shape[1] != query.shape[1]:
        raise ValueError("need train_feats (M, d) and query_feats (N, d)")
    if normalize:
        train = _l2_normalize(train)
        query = _l2_normalize(query)
    k = int(min(max(k, 1), len(train)))

    train_sq = (train * train).sum(axis=1)
    out = np.empty(len(query))
    for start in range(0, len(query), chunk):
        block = query[start:start + chunk]
        d2 = (train_sq[None, :] - 2.0 * block @ train.T
              + (block * block).sum(axis=1)[:, None])
        np.maximum(d2, 0.0, out=d2)   # round-off can make this negative
        out[start:start + chunk] = np.sqrt(
            np.partition(d2, k - 1, axis=1)[:, k - 1])
    return out


def react_clip(
    feats: np.ndarray,
    ref_feats: np.ndarray,
    pct: float = 90.0,
) -> np.ndarray:
    """Clip activations at the ``pct``-th percentile of the ID training set.

    Parameters
    ----------
    feats : np.ndarray
        Activations to clip, shape ``(N, d)``.
    ref_feats : np.ndarray
        ID training activations of shape ``(M, d)`` that define the threshold.
    pct : float, optional
        Percentile over all entries of ``ref_feats`` (default: 90, the value
        used in Sun et al.).

    Returns
    -------
    np.ndarray
        Clipped activations, same shape; the head is applied afterwards.
    """
    threshold = float(np.percentile(np.asarray(ref_feats, dtype=float), pct))
    return np.minimum(np.asarray(feats, dtype=float), threshold)


def ash_transform(
    feats: np.ndarray,
    prune_pct: float = 65.0,
    shave_pct: float = 90.0,
) -> np.ndarray:
    """Per-sample activation shaping (ASH-P + ASH-S) of Djurisic et al.

    For every sample, activations below its own ``prune_pct``-th percentile are
    set to zero and activations above its own ``shave_pct``-th percentile are
    clipped down to it.  No ID data enters the transform, which is why the
    defaults are the ones recommended in the paper.

    Parameters
    ----------
    feats : np.ndarray
        Activations of shape ``(N, d)``.
    prune_pct : float, optional
        Per-sample pruning percentile (default: 65).
    shave_pct : float, optional
        Per-sample shaving percentile (default: 90).

    Returns
    -------
    np.ndarray
        Shaped activations, same shape.
    """
    x = np.asarray(feats, dtype=float)
    if not 0.0 <= prune_pct <= shave_pct <= 100.0:
        raise ValueError("need 0 <= prune_pct <= shave_pct <= 100")
    low = np.percentile(x, prune_pct, axis=1, keepdims=True)
    high = np.percentile(x, shave_pct, axis=1, keepdims=True)
    pruned = np.where(x < low, 0.0, x)
    return np.minimum(pruned, high)


def linear_logits(
    feats: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    evidential: bool = False,
) -> np.ndarray:
    """Apply the network's linear head to features.

    Parameters
    ----------
    feats : np.ndarray
        Features of shape ``(N, d)`` (already flattened).
    weight : np.ndarray
        Head weight of shape ``(K, d)``.
    bias : np.ndarray
        Head bias of shape ``(K,)``.
    evidential : bool, optional
        If True, pass the output through ``ReLU`` (the evidential head
        interprets its output as evidence, ``alpha = ReLU(.) + 1``).

    Returns
    -------
    np.ndarray
        ``W f + b`` (or its ``ReLU``) of shape ``(N, K)``.
    """
    logits = np.asarray(feats, dtype=float) @ np.asarray(weight, dtype=float).T
    logits = logits + np.asarray(bias, dtype=float)
    return np.maximum(logits, 0.0) if evidential else logits


def _fit_gaussian(rows: np.ndarray, shrink: float = 0.01) -> tuple:
    """Mean and lower Cholesky factor of a shrinkage covariance.

    The covariance is ``(1 - shrink) * Sigma + shrink * tr(Sigma)/d * I``, the
    same estimator the manuscript uses for ``D``; the factor ``L`` satisfies
    ``Q = L L^T``, so the squared distance is ``||L^{-1} (x - mu)||^2``.
    """
    mean = rows.mean(axis=0)
    centered = rows - mean
    cov = centered.T @ centered / max(len(rows) - 1, 1)
    d = cov.shape[0]
    cov = (1.0 - shrink) * cov + shrink * np.trace(cov) / d * np.eye(d)
    return mean, np.linalg.cholesky(cov)


def _mahalanobis_sq(feats: np.ndarray, mean: np.ndarray,
                    chol: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance to one Gaussian."""
    solved = np.linalg.solve(chol, (feats - mean).T)
    return (solved * solved).sum(axis=0)


def relative_mahalanobis(
    query_feats: np.ndarray,
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    shrink: float = 0.01,
) -> np.ndarray:
    """Relative Mahalanobis distance (class-conditional minus background).

    ``RMD(x) = min_k d^2(x; mu_k, Sigma_k) - d^2(x; mu_bg, Sigma_bg)``: how much
    closer the sample is to a class cloud than to the ID cloud as a whole.
    Subtracting the background term is what makes the score usable on near-OOD
    data, where raw Mahalanobis collapses towards 0.5 AUROC.

    Parameters
    ----------
    query_feats : np.ndarray
        Features to score, shape ``(N, d)``.
    train_feats : np.ndarray
        ID training features of shape ``(M, d)``.
    train_labels : np.ndarray
        Class labels of ``train_feats`` of shape ``(M,)``.
    shrink : float, optional
        Covariance shrinkage (default: 0.01, as in the manuscript).

    Returns
    -------
    np.ndarray
        RMD per sample, shape ``(N,)``; higher = more OOD.

    Raises
    ------
    ValueError
        If a class of ``train_labels`` has no more rows than ``d``, in which
        case its covariance is not identifiable even after shrinkage.
    """
    train = np.asarray(train_feats, dtype=float)
    query = np.asarray(query_feats, dtype=float)
    labels = np.asarray(train_labels).astype(int)
    classes = np.unique(labels)

    for k in classes:
        if (labels == k).sum() <= train.shape[1]:
            raise ValueError(
                f"class {k} has {(labels == k).sum()} rows, need more than "
                f"d={train.shape[1]} for an identifiable class covariance")

    mean_bg, chol_bg = _fit_gaussian(train, shrink)
    best = np.full(len(query), np.inf)
    for k in classes:
        mean_k, chol_k = _fit_gaussian(train[labels == k], shrink)
        best = np.minimum(best, _mahalanobis_sq(query, mean_k, chol_k))
    return best - _mahalanobis_sq(query, mean_bg, chol_bg)
