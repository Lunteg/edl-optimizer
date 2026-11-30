"""
Table 1: Synthetic Data Validation
==================================
Compares Algorithm 1 against L-BFGS-B, multi-start SLSQP and PGD on
synthetic data.

The reference solution is the best point found by *any* of the methods
(Algorithm 1 itself included), never Algorithm 1 alone -- a self-comparison
would report a meaningless 100% accuracy by construction.  A subsample is
additionally checked against the interval certified solver
(:func:`src.certified.solve`), which proves global optimality rather than
comparing heuristics.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import polygamma
from sklearn.metrics import accuracy_score
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.certified import solve
from src.solver import algorithm_1_exact
from src.core import compute_loss
from src.utils import set_global_seed


def lbfgsb_solve(eta: np.ndarray, lam: float, K: int) -> np.ndarray:
    """L-BFGS-B baseline with box constraints alpha >= 1."""
    def objective(alpha):
        alpha = np.maximum(alpha, 1.0 + 1e-12)
        return compute_loss(alpha, eta, lam)

    x0 = np.ones(K) * 1.1
    bounds = [(1.0, None)] * K
    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return np.maximum(result.x, 1.0)


def pgd_solve(
    eta: np.ndarray,
    lam: float,
    K: int,
    n_iter: int = 2000,
    lr: float = 0.01,
) -> np.ndarray:
    """Projected Gradient Descent baseline with exact polygamma gradient."""
    alpha = np.ones(K) * 1.5

    for _ in range(n_iter):
        S = alpha.sum()

        # Exact gradient (Eq. 5 in the paper)
        psi1_alpha = polygamma(1, alpha)
        psi1_S = polygamma(1, S)
        grad = (
            1.0 / S
            - eta / alpha
            + lam * ((alpha - 1.0) * psi1_alpha - (S - K) * psi1_S)
        )

        # Gradient step and projection onto box constraint alpha >= 1
        alpha = alpha - lr * grad
        alpha = np.maximum(alpha, 1.0)

    return alpha


def active_set_accuracy(
    alpha_pred: np.ndarray,
    alpha_true: np.ndarray,
    tol: float = 1e-3,
) -> float:
    """Fraction of correctly identified active/inactive classes."""
    active_pred = (alpha_pred > 1.0 + tol).astype(int)
    active_true = (alpha_true > 1.0 + tol).astype(int)
    return accuracy_score(active_true, active_pred) * 100.0


def slsqp_solve(eta: np.ndarray, lam: float, K: int, x0: np.ndarray) -> np.ndarray:
    """Constrained SLSQP baseline with box constraints alpha >= 1."""
    res = minimize(
        lambda a: compute_loss(a, eta, lam),
        x0=x0,
        method="SLSQP",
        bounds=[(1.0, None)] * K,
        options={"ftol": 1e-15, "maxiter": 500},
    )
    return np.maximum(res.x, 1.0)


def reference_solution(
    eta: np.ndarray,
    lam: float,
    K: int,
    n_starts: int = 4,
):
    """Best point found by any method, used as the comparison reference.

    Parameters
    ----------
    eta : np.ndarray
        Softmax probabilities (K,).
    lam : float
        Regularization parameter.
    K : int
        Number of classes.
    n_starts : int, optional
        Number of SLSQP restarts in addition to Algorithm 1 (default: 4).

    Returns
    -------
    alpha_ref : np.ndarray
        Candidate with the smallest objective.
    loss_ref : float
        Its objective value.
    """
    candidates = [algorithm_1_exact(eta, lam, K)[2]]
    for offset in np.linspace(0.0, 1.5, n_starts):
        candidates.append(slsqp_solve(eta, lam, K, np.ones(K) + offset + 0.1 * eta))
    losses = [compute_loss(a, eta, lam) for a in candidates]
    best = int(np.argmin(losses))
    return candidates[best], float(losses[best])


def run_experiment(
    K: int = 10,
    lam: float = 0.1,
    n_configs: int = 1000,
    seed: int = 42,
    n_certified: int = 20,
):
    """Run synthetic validation experiment.

    Parameters
    ----------
    K : int, optional
        Number of classes (default: 10).
    lam : float, optional
        Regularization parameter (default: 0.1).
    n_configs : int, optional
        Number of random Dirichlet configurations (default: 1000).
    seed : int, optional
        RNG seed (default: 42).
    n_certified : int, optional
        How many configurations to cross-check with the interval certified
        solver (default: 20; it costs ~1-2 s per problem).
    """
    set_global_seed(seed)

    print("=" * 70)
    print("Table 1: Synthetic Data Validation")
    print(f"K={K}, lam={lam}, N={n_configs} configurations")
    print("=" * 70)

    # Generate random probability vectors eta from a Dirichlet distribution
    etas = np.random.dirichlet(np.ones(K) * 0.5, size=n_configs)

    # Storage: relative optimality gap (%), active-set mismatch (% of
    # classes with a wrong activity flag) and distance to the reference.
    results = {
        name: {"gap": [], "mismatch": [], "dist": []}
        for name in ("alg1", "lbfgs", "slsqp", "pgd")
    }

    n_certified = min(n_certified, n_configs)
    certified_ok = 0

    for i, eta in enumerate(etas):
        if (i + 1) % 200 == 0:
            print(f"  [{i + 1}/{n_configs}]")

        # Reference: the best point found by ANY method (not Algorithm 1 alone)
        alpha_ref, loss_ref = reference_solution(eta, lam, K)

        # Global-optimality certificate on a subsample
        if i < n_certified:
            _, p_cert, alpha_cert, cert = solve(eta, lam, K)
            agree = (
                cert.loss <= loss_ref + 1e-9
                and abs(cert.loss - loss_ref) <= 1e-7 * max(1.0, loss_ref)
                and int(np.sum(alpha_cert > 1.0)) == p_cert
            )
            certified_ok += int(agree)

        methods = {
            "alg1": algorithm_1_exact(eta, lam, K)[2],
            "lbfgs": lbfgsb_solve(eta, lam, K),
            "slsqp": slsqp_solve(eta, lam, K, np.ones(K) + 0.01),
            "pgd": pgd_solve(eta, lam, K),
        }
        for name, alpha in methods.items():
            loss = compute_loss(alpha, eta, lam)
            results[name]["gap"].append(100.0 * (loss - loss_ref) / abs(loss_ref))
            results[name]["mismatch"].append(
                100.0 - active_set_accuracy(alpha, alpha_ref)
            )
            results[name]["dist"].append(float(np.linalg.norm(alpha - alpha_ref)))

    print("\n" + "-" * 78)
    print(
        f"{'Method':<15} {'Active-set mismatch %':<22} {'Rel. gap %':<14} "
        f"{'Mean ||a - a_ref||':<18}"
    )
    print("-" * 78)

    for name, label in [
        ("alg1", "Alg. 1 (ours)"),
        ("lbfgs", "L-BFGS-B"),
        ("slsqp", "SLSQP"),
        ("pgd", "PGD"),
    ]:
        gap = np.array(results[name]["gap"])
        mismatch = np.array(results[name]["mismatch"])
        dist = np.array(results[name]["dist"])
        print(
            f"{label:<15} {mismatch.mean():<22.2f} {gap.mean():<14.3e} "
            f"{dist.mean():<18.3e}"
        )

    print("-" * 78)
    print(
        f"Certified cross-check: {certified_ok}/{n_certified} subsample problems "
        f"reach the reference objective (interval solver)."
    )


if __name__ == "__main__":
    run_experiment()