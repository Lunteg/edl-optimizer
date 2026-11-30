"""
Post-hoc uncertainty toolkit for evidential classifiers
=======================================================
Everything here is training-free: the input is the softmax vector ``eta``
of an already trained network, the output is a set of uncertainty scores
derived from the exact solution of the regularized Dirichlet problem

    min_{alpha >= 1}  -sum_k eta_k log alpha_k + log S + lam * KL(Dir(alpha) || Dir(1))

with ``S = sum_k alpha_k``.

Scores
------
* ``vacuity``  -- ``u = K / S*``; the classical EDL epistemic uncertainty.
* ``active set`` -- ``p* = #{k : alpha*_k > 1}``; how many classes the
  model's evidence actually supports.  ``p* = 1`` means "one class, fully
  supported"; ``p* = K`` means "no class exceeds the threshold theta(S*)".

Both are computed by the same exact face enumeration, so they describe the
same optimum; ``p*`` is invariant to the *scale* of the evidence (it is a
cardinality), while ``u`` is a monotone function of it.  That difference is
what makes ``p*`` usable when ``u`` is clipped by the evidence ceiling.

Lambda scaling
--------------
``target_lambda`` inverts the map ``lam -> mean u``.  On the well-behaved
range ``lam >= 1e-2`` the total evidence ``S*`` decreases monotonically in
``lam``, so the mean vacuity increases monotonically and a bisection is
well posed: for any attainable target there is a single regularization
strength producing it.  Below ``lam ~ 1e-3`` the map is *not* monotone
(``S*`` grows like a power of ``1/lam`` and ``g_p`` becomes numerically
flat), which is also where the interval solver reports
``certified_with_flags``; the default search interval therefore starts at
``1e-2``.
"""

import numpy as np
from typing import Sequence, Tuple

from .solver import algorithm_1_exact


def solve_geometry(
    eta: np.ndarray,
    lam: float,
    K: int = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the exact solver on a batch of softmax vectors.

    Parameters
    ----------
    eta : np.ndarray
        Softmax probabilities of shape ``(N, K)`` (rows are normalized here).
    lam : float
        Regularization strength; the only free parameter of the toolkit.
    K : int, optional
        Number of classes (default: ``eta.shape[1]``).

    Returns
    -------
    S : np.ndarray
        Optimal total evidence ``S*`` per sample, shape ``(N,)``.
    p : np.ndarray
        Optimal active-set size ``p*`` per sample, shape ``(N,)``.
    """
    eta = np.atleast_2d(np.asarray(eta, dtype=float))
    if K is None:
        K = eta.shape[1]
    if eta.shape[1] != K:
        raise ValueError(f"K={K} does not match eta.shape[1]={eta.shape[1]}")
    if lam <= 0.0:
        raise ValueError("lam must be positive")

    rows = eta / eta.sum(axis=1, keepdims=True)
    S = np.empty(len(rows))
    p = np.empty(len(rows), dtype=int)
    for i, row in enumerate(rows):
        S[i], p[i], _ = algorithm_1_exact(row, lam, K)
    return S, p


def vacuity_score(S: np.ndarray, K: int) -> np.ndarray:
    """Vacuity ``u = K / S*`` (higher = less evidence = more OOD).

    Parameters
    ----------
    S : np.ndarray
        Total evidence per sample, shape ``(N,)``.
    K : int
        Number of classes.

    Returns
    -------
    np.ndarray
        Vacuity per sample, shape ``(N,)``.
    """
    S = np.asarray(S, dtype=float)
    if np.any(S <= 0.0):
        raise ValueError("S must be positive")
    return K / S


def active_set_score(p: np.ndarray) -> np.ndarray:
    """Active-set size ``p*`` as a score (higher = more classes supported).

    ``p*`` needs no scaling: it is an integer in ``[0, K]`` and does not
    depend on the magnitude of the evidence.

    Parameters
    ----------
    p : np.ndarray
        Active-set sizes, shape ``(N,)``.

    Returns
    -------
    np.ndarray
        ``p*`` as float, shape ``(N,)``.
    """
    return np.asarray(p, dtype=float)


def mean_vacuity(eta: np.ndarray, lam: float, K: int = None) -> float:
    """Mean vacuity of a batch at a given ``lam``.

    Parameters
    ----------
    eta : np.ndarray
        Softmax probabilities of shape ``(N, K)``.
    lam : float
        Regularization strength.
    K : int, optional
        Number of classes (default: ``eta.shape[1]``).

    Returns
    -------
    float
        ``mean(K / S*)`` over the batch.
    """
    if K is None:
        K = np.atleast_2d(eta).shape[1]
    S, _ = solve_geometry(eta, lam, K)
    return float(np.mean(vacuity_score(S, K)))


def target_lambda(
    eta: np.ndarray,
    target_vacuity: float,
    K: int = None,
    lam_bounds: Sequence[float] = (1e-2, 1e2),
    tol: float = 5e-3,
    max_iter: int = 40,
) -> float:
    """Find ``lam`` whose mean vacuity on ``eta`` matches a target level.

    Parameters
    ----------
    eta : np.ndarray
        Reference (in-distribution) softmax probabilities, shape ``(N, K)``.
    target_vacuity : float
        Desired mean vacuity, in ``(0, 1]``.
    K : int, optional
        Number of classes (default: ``eta.shape[1]``).
    lam_bounds : sequence of float, optional
        Search interval for ``lam`` (default: ``(1e-2, 1e2)``).  Values
        below ``1e-2`` are deliberately excluded: there the map
        ``lam -> mean u`` is not monotone and the enumeration is
        numerically flat.
    tol : float, optional
        Absolute tolerance on the mean vacuity (default: 5e-3).
    max_iter : int, optional
        Maximum number of bisection steps (default: 40).

    Returns
    -------
    float
        Regularization strength whose mean vacuity is within ``tol`` of the
        target.

    Raises
    ------
    ValueError
        If the target is not attainable inside ``lam_bounds``.  Larger
        ``lam`` drives ``S*`` down and the vacuity up, so a target below
        ``mean_vacuity(eta, lam_bounds[0])`` or above
        ``mean_vacuity(eta, lam_bounds[1])`` cannot be reached.
    """
    if not 0.0 < target_vacuity <= 1.0:
        raise ValueError("target_vacuity must lie in (0, 1]")
    lo, hi = float(lam_bounds[0]), float(lam_bounds[1])
    u_lo = mean_vacuity(eta, lo, K)     # smallest vacuity (smallest lam)
    u_hi = mean_vacuity(eta, hi, K)     # largest vacuity (largest lam)
    if target_vacuity < u_lo - tol or target_vacuity > u_hi + tol:
        raise ValueError(
            f"target {target_vacuity} outside attainable range "
            f"[{u_lo:.4f}, {u_hi:.4f}] on lam in {lam_bounds}"
        )

    for _ in range(max_iter):
        mid = np.sqrt(lo * hi)          # geometric bisection: lam spans decades
        u_mid = mean_vacuity(eta, mid, K)
        if abs(u_mid - target_vacuity) <= tol:
            return float(mid)
        if u_mid < target_vacuity:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))
