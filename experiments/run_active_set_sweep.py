"""
Active-set sweep: generic solvers vs exact face enumeration
===========================================================
Table 1 compares the methods at a single operating point (K=10, lam=0.1).
This sweep checks whether the gap between exact and generic solvers grows
with the number of classes and with small regularization, i.e. whether the
compact-core structure actually matters.

For every problem the reference is the best point found by *any* method
(the exact solver included), so the reported numbers are one-sided: a
generic solver can only look worse, never better, than the reference.

Usage
-----
    python experiments/run_active_set_sweep.py
    python experiments/run_active_set_sweep.py --ks 10 100 500 --lams 0.01 1.0
"""

import argparse
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from run_synthetic import lbfgsb_solve, slsqp_solve  # noqa: E402
from src.core import compute_loss  # noqa: E402
from src.solver import algorithm_1_exact  # noqa: E402
from src.utils import set_global_seed  # noqa: E402

TOL = 1e-3


def swap_rate(alpha_a: np.ndarray, alpha_b: np.ndarray) -> float:
    """Percentage of classes on which the two activity patterns differ."""
    return 100.0 * float(np.mean((alpha_a > 1.0 + TOL) != (alpha_b > 1.0 + TOL)))


def run_sweep(ks, lams, n_configs: int, seed: int):
    """Print one line per (K, lam) pair."""
    set_global_seed(seed)
    print(f"\n{'K':<6}{'lam':<8}{'mean p*':<10}{'solver':<10}"
          f"{'worse than ref':<18}{'rel. gap %':<14}{'mismatch %':<12}{'time, s'}")
    print("-" * 78)

    for K in ks:
        for lam in lams:
            etas = np.random.dirichlet(np.ones(K) * 0.5, size=n_configs)
            stats = {m: {"worse": 0, "gap": [], "mis": []}
                     for m in ("L-BFGS-B", "SLSQP")}
            p_values = []
            start = time.perf_counter()
            for eta in etas:
                _, p_exact, alpha_exact = algorithm_1_exact(eta, lam, K)
                p_values.append(p_exact)
                candidates = {
                    "exact": alpha_exact,
                    "L-BFGS-B": lbfgsb_solve(eta, lam, K),
                    "SLSQP": slsqp_solve(eta, lam, K, np.ones(K) + 0.01),
                }
                losses = {m: compute_loss(a, eta, lam) for m, a in candidates.items()}
                ref = min(losses.values())
                for name in stats:
                    stats[name]["worse"] += int(losses[name] > ref + 1e-9)
                    stats[name]["gap"].append(
                        100.0 * (losses[name] - ref) / abs(ref)
                    )
                    stats[name]["mis"].append(
                        swap_rate(alpha_exact, candidates[name])
                    )
            elapsed = f"{time.perf_counter() - start:.0f}"
            for name, row in stats.items():
                print(f"{K:<6}{lam:<8}{np.mean(p_values):<10.1f}{name:<10}"
                      f"{row['worse']:>3}/{n_configs:<14}"
                      f"{np.mean(row['gap']):<14.2e}"
                      f"{np.mean(row['mis']):<12.2f}{elapsed}")
            print("-" * 78)


def main(argv=None):
    """Parse arguments and run the sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks", nargs="+", type=int, default=[10, 50, 100])
    parser.add_argument("--lams", nargs="+", type=float, default=[0.01, 0.1])
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args(argv)
    run_sweep(args.ks, args.lams, args.n, args.seed)


if __name__ == "__main__":
    main()
