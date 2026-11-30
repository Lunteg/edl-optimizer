"""
Table 4: Scalability Benchmark
==============================
Compares wall-clock time and active-set identification accuracy of
Algorithm 1 (exact face enumeration) vs. compiled L-BFGS-B for
K in {10, 50, 100, 500}.

The reference solver is :func:`src.solver.algorithm_1_exact` *after* the
continuous-extension fix (``p* = #{i : alpha_i > 1}``). The sentinel-free
solver is one to three orders of magnitude slower than L-BFGS-B for
``K >= 100``, so the pre-fix reading ("Algorithm 1 is faster") does not
survive the fix; the benchmark therefore also reports how far the
L-BFGS-B endpoint is from the exact one in ``S*`` and in the objective,
not only whether the active set matches.

Usage
-----
    python experiments/run_scalability.py
    python experiments/run_scalability.py --n-trials 5 --k-values 10 50
    python experiments/run_scalability.py --out experiments/scalability_results.json
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.core import compute_loss  # noqa: E402
from src.solver import algorithm_1_exact  # noqa: E402
from src.utils import set_global_seed  # noqa: E402


DEFAULT_K_VALUES = (10, 50, 100, 500)
DEFAULT_LAM = 0.1
DEFAULT_N_TRIALS = 30
DEFAULT_SEED = 42
DEFAULT_OUT = "experiments/scalability_results.json"

# A class counts as active when alpha_i is above the box lower bound by TOL.
ACTIVE_TOL = 1e-3


def generate_confident_eta(K: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a probability vector eta with one dominant class
    (simulating a confident backbone classifier)."""
    dominant = rng.uniform(0.8, 0.95)
    rest = rng.dirichlet(np.ones(K - 1)) * (1.0 - dominant)
    return np.concatenate([[dominant], rest])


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


def active_set_accuracy(
    alpha_pred: np.ndarray,
    alpha_true: np.ndarray,
    tol: float = ACTIVE_TOL,
) -> float:
    """Fraction of correctly identified active/inactive classes."""
    active_pred = (alpha_pred > 1.0 + tol).astype(int)
    active_true = (alpha_true > 1.0 + tol).astype(int)
    return float(np.mean(active_pred == active_true)) * 100.0


def _median_iqr(values):
    arr = np.asarray(values, dtype=float)
    return float(np.median(arr)), [float(np.percentile(arr, 25)),
                                   float(np.percentile(arr, 75))]


def benchmark_k(K: int, lam: float, n_trials: int,
                rng: np.random.Generator) -> dict:
    """Run one K: time both solvers and compare their endpoints."""
    etas = [generate_confident_eta(K, rng) for _ in range(n_trials)]

    alg1_times, alg1_results = [], []
    for eta in etas:
        t0 = time.perf_counter()
        S, p, alpha = algorithm_1_exact(eta, lam, K)
        alg1_times.append((time.perf_counter() - t0) * 1000.0)
        alg1_results.append((S, p, alpha))

    lbfgs_times, lbfgs_alphas = [], []
    for eta in etas:
        t0 = time.perf_counter()
        alpha = lbfgsb_solve(eta, lam, K)
        lbfgs_times.append((time.perf_counter() - t0) * 1000.0)
        lbfgs_alphas.append(alpha)

    accuracies, ds, rel_gaps, exact_matches = [], [], [], 0
    for eta, (S_ref, _, alpha_ref), alpha_lb in zip(etas, alg1_results,
                                                    lbfgs_alphas):
        acc = active_set_accuracy(alpha_lb, alpha_ref)
        accuracies.append(acc)
        if acc == 100.0:
            exact_matches += 1
        ds.append(abs(float(np.sum(alpha_lb)) - float(S_ref)))

        L_ref = compute_loss(alpha_ref, eta, lam)
        L_lb = compute_loss(alpha_lb, eta, lam)
        rel_gaps.append((L_lb - L_ref) / max(abs(L_ref), 1e-12))

    t_alg1, t_alg1_iqr = _median_iqr(alg1_times)
    t_lbfgs, t_lbfgs_iqr = _median_iqr(lbfgs_times)

    return {
        "K": int(K),
        "n_trials": int(n_trials),
        "alg1_ms_median": t_alg1,
        "alg1_ms_iqr": t_alg1_iqr,
        "lbfgs_ms_median": t_lbfgs,
        "lbfgs_ms_iqr": t_lbfgs_iqr,
        "time_ratio": t_alg1 / max(t_lbfgs, 1e-6),
        "active_set_acc_pct": float(np.mean(accuracies)),
        "active_set_acc_min_pct": float(np.min(accuracies)),
        "n_trials_exact_active_set": int(exact_matches),
        "median_abs_dS": float(np.median(ds)),
        "median_abs_dS_max": float(np.max(ds)),
        "median_rel_loss_gap": float(np.median(rel_gaps)),
        "median_rel_loss_gap_max": float(np.max(rel_gaps)),
        "p_star_mean": float(np.mean([p for _, p, _ in alg1_results])),
        "p_star_max": int(np.max([p for _, p, _ in alg1_results])),
    }


def run_experiment(
    K_values=None,
    lam: float = DEFAULT_LAM,
    n_trials: int = DEFAULT_N_TRIALS,
    seed: int = DEFAULT_SEED,
) -> list:
    """Run the scalability benchmark and return one row per K."""
    if K_values is None:
        K_values = list(DEFAULT_K_VALUES)

    set_global_seed(seed)
    rng = np.random.default_rng(seed)

    print("=" * 78)
    print("Table 4: Scalability Benchmark")
    print(f"K in {list(K_values)}, lam={lam}, n_trials={n_trials} per K, "
          f"seed={seed}")
    print("=" * 78)
    print(
        f"\n{'K':<6} {'n':<4} {'Alg.1 (ms)':<12} {'L-BFGS-B (ms)':<15} "
        f"{'Ratio':<9} {'Acc. (%)':<10} {'|dS*|':<10} "
        f"{'rel. loss gap':<14} {'p*'}"
    )
    print("-" * 78)

    rows = []
    for K in K_values:
        row = benchmark_k(K, lam, n_trials, rng)
        rows.append(row)
        print(
            f"{row['K']:<6} {row['n_trials']:<4} "
            f"{row['alg1_ms_median']:>10.2f}  "
            f"{row['lbfgs_ms_median']:>13.2f}  "
            f"{row['time_ratio']:>7.1f}x  "
            f"{row['active_set_acc_pct']:>8.1f}  "
            f"{row['median_abs_dS']:>9.2e}  "
            f"{row['median_rel_loss_gap']:>13.2e}  "
            f"{row['p_star_mean']:>6.1f}"
        )
        sys.stdout.flush()

    print("-" * 78)
    print("Ratio = median Alg.1 time / median L-BFGS-B time "
          "(> 1 means Alg.1 is slower).")
    print("Acc. = share of classes whose active/inactive status matches the "
          "exact reference.")
    print("|dS*| = median |sum(alpha_L-BFGS-B) - S*|; "
          "rel. loss gap = median (L_L-BFGS-B - L_Alg.1) / |L_Alg.1|.")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Table 4: Algorithm 1 vs L-BFGS-B scalability benchmark."
    )
    parser.add_argument("--k-values", nargs="+", type=int,
                        default=list(DEFAULT_K_VALUES),
                        help="K values to benchmark (default: %(default)s)")
    parser.add_argument("--lam", type=float, default=DEFAULT_LAM,
                        help="regularisation strength (default: %(default)s)")
    parser.add_argument("--n-trials", type=int, default=DEFAULT_N_TRIALS,
                        help="random eta draws per K (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="RNG seed for the eta draws (default: %(default)s)")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT,
                        help="JSON output path (default: %(default)s)")
    args = parser.parse_args(argv)

    rows = run_experiment(
        K_values=args.k_values,
        lam=args.lam,
        n_trials=args.n_trials,
        seed=args.seed,
    )

    payload = {
        "meta": {
            "script": "experiments/run_scalability.py",
            "table": "Table 4 (scalability)",
            "solver": "src.solver.algorithm_1_exact "
                      "(continuous extension, p* = #{alpha_i > 1})",
            "lam": args.lam,
            "seed": args.seed,
            "n_trials": args.n_trials,
            "k_values": [int(k) for k in args.k_values],
            "active_tol": ACTIVE_TOL,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "timestamp": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
        },
        "rows": rows,
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent.parent / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n",
                        encoding="utf-8")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
