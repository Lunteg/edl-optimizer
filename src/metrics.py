"""
OOD Detection Metrics
=====================
Standard out-of-distribution detection metrics used in the paper:
    - MSP (Maximum Softmax Probability)
    - Energy Score
    - Vacuity (EDL epistemic uncertainty)
    - AUROC and FPR@TPR computation
"""

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from typing import Tuple


def compute_msp(eta: np.ndarray) -> np.ndarray:
    """Maximum Softmax Probability (MSP) score.

    MSP(x) = max_k eta_k(x).
    Higher MSP means more confident, hence more likely in-distribution.

    Parameters
    ----------
    eta : np.ndarray
        Softmax probabilities of shape (N, K).

    Returns
    -------
    np.ndarray
        MSP scores of shape (N,).

    References
    ----------
    Hendrycks & Gimpel, "A Baseline for Detecting Misclassified and
    Out-of-Distribution Examples in Neural Networks", ICLR 2017.
    """
    return eta.max(axis=1)


def compute_energy(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Energy Score: -T * logsumexp(z / T).

    **Lower energy means more likely in-distribution** (confident samples
    produce a large log-sum-exp), so pass ``higher_is_id=False`` to
    :func:`compute_auroc`.

    Parameters
    ----------
    logits : np.ndarray
        Raw logits from the neural network, shape (N, K).
    T : float, optional
        Temperature parameter (default: 1.0).

    Returns
    -------
    np.ndarray
        Energy scores of shape (N,).

    Notes
    -----
    The sum is evaluated with a shifted-and-rescaled ``logsumexp``, but the
    shift is *added back*, so the returned value equals
    ``-T * log(sum_k exp(z_k / T))`` exactly.  An earlier version returned
    ``-T * log(sum_k exp(z_k / T - max_k z_k / T))``: because the shift
    depends on the sample, that quantity is a monotone reparametrisation of
    the maximum probability rather than the energy, and it reproduced MSP
    almost perfectly (AUROC identical to three decimals, Spearman > 0.99 on
    CIFAR-10 vs SVHN).

    References
    ----------
    Liu et al., "Energy-based Out-of-distribution Detection", NeurIPS 2020.
    """
    scaled = logits / T
    return -T * logsumexp(scaled, axis=1)


def compute_vacuity(S: np.ndarray, K: int) -> np.ndarray:
    """EDL Vacuity (epistemic uncertainty): u* = K / S*.

    Higher vacuity means more uncertain, hence more likely OOD.

    Parameters
    ----------
    S : np.ndarray
        Sum of Dirichlet parameters, shape (N,).
    K : int
        Number of classes.

    Returns
    -------
    np.ndarray
        Vacuity scores of shape (N,).
    """
    return K / S


def compute_auroc(
    scores_id: np.ndarray,
    scores_ood: np.ndarray,
    higher_is_id: bool = True,
) -> float:
    """Compute AUROC for OOD detection.

    Parameters
    ----------
    scores_id : np.ndarray
        Scores for in-distribution samples.
    scores_ood : np.ndarray
        Scores for out-of-distribution samples.
    higher_is_id : bool, optional
        If True, higher scores indicate ID (default: True).
        If False, lower scores indicate ID.

    Returns
    -------
    float
        AUROC score (0.5 = random, 1.0 = perfect).
    """
    # Labels: ID = 1, OOD = 0
    labels = np.concatenate([
        np.ones(len(scores_id)),
        np.zeros(len(scores_ood)),
    ])
    scores = np.concatenate([scores_id, scores_ood])

    # If lower scores indicate ID, invert
    if not higher_is_id:
        scores = -scores

    return roc_auc_score(labels, scores)


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error with equal-width confidence bins.

    Parameters
    ----------
    probs : np.ndarray
        Predictive probabilities of shape (N, K).
    labels : np.ndarray
        Integer class labels of shape (N,).
    n_bins : int, optional
        Number of confidence bins (default: 15, as in Guo et al. 2017).

    Returns
    -------
    float
        ECE, a weighted average of |accuracy - confidence| per bin.
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right-closed bins (0, 1/n], ..., ((n-1)/n, 1]; the first bin also
    # collects confidence exactly equal to 0.
    idx = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log-likelihood of the true labels.

    Parameters
    ----------
    probs : np.ndarray
        Predictive probabilities of shape (N, K).
    labels : np.ndarray
        Integer class labels of shape (N,).

    Returns
    -------
    float
        Mean NLL (lower is better).
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels)
    p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)
    return float(-np.log(p_true).mean())


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score (mean squared error against the one-hot target).

    Parameters
    ----------
    probs : np.ndarray
        Predictive probabilities of shape (N, K).
    labels : np.ndarray
        Integer class labels of shape (N,).

    Returns
    -------
    float
        Brier score (lower is better).
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_fpr_at_tpr(
    scores_id: np.ndarray,
    scores_ood: np.ndarray,
    tpr_target: float = 0.95,
    higher_is_id: bool = True,
) -> float:
    """Compute FPR at a given TPR (False Positive Rate at True Positive Rate).

    Parameters
    ----------
    scores_id : np.ndarray
        Scores for in-distribution samples.
    scores_ood : np.ndarray
        Scores for out-of-distribution samples.
    tpr_target : float, optional
        Target TPR (default: 0.95 for FPR@95).
    higher_is_id : bool, optional
        If True, higher scores indicate ID.

    Returns
    -------
    float
        FPR at the target TPR (lower is better).
    """
    # Find the threshold that achieves the target TPR on ID
    if higher_is_id:
        threshold = np.percentile(scores_id, 100 * (1 - tpr_target))
        fpr = np.mean(scores_ood > threshold)
    else:
        threshold = np.percentile(scores_id, 100 * tpr_target)
        fpr = np.mean(scores_ood < threshold)

    return fpr