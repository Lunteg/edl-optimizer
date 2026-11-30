"""Calibration check for the geometric view on an evidential backbone.

The pilot showed that the post-hoc toolkit is not an OOD detector: on the
trained EDL network the solver returns essentially the network's own
geometry (Spearman(S*, S_model) = 0.9996), so vacuity(S*) ties MSP.  The
second branch of the pre-registered decision rule asks whether the same
one-parameter family is useful for *calibration* instead.

Protocol
--------
Fit the single free parameter on one half of the CIFAR-10 test split and
report ECE / NLL / Brier / accuracy on the other half:

    EDL raw     predictive alpha / S, no parameter
    temp        power scaling  p ~ (alpha / S) ** (1/T), one parameter
    geometry    p ~ alpha*(lam) / S*(lam), one parameter (the toolkit)

Usage::

    python experiments/run_calibration.py --n-samples 4000
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from src.metrics import compute_brier, compute_ece, compute_nll  # noqa: E402
from src.solver import algorithm_1_exact  # noqa: E402
from src.utils import set_global_seed  # noqa: E402
from train_backbone import CIFAR_MEAN, CIFAR_STD, load_backbone  # noqa: E402

CACHE = os.path.join(REPO_ROOT, "data", "calib_edl.npz")
# ``lam < 1e-2`` is excluded on purpose: the enumeration cost grows ~10x there
# (roughly one second per sample) and the paper's numeric bounds already
# restrict the certified solver to ``lam >= 1e-2``.  The trend is measured
# separately: on the fit half, NLL is 1.2040 at 1e-3 and 1.2157 at 3e-3,
# versus 1.1981 for the raw predictive -- i.e. the family approaches, but
# never beats, doing nothing.
LAM_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def extract_with_labels(model, n_samples: int, device: str):
    """Return ``(evidence, alpha, labels)`` for CIFAR-10 test images."""
    import torchvision

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_set = torchvision.datasets.CIFAR10(
        root=os.path.join(REPO_ROOT, "data"), train=False, download=True,
        transform=tf,
    )
    test_set = Subset(test_set, range(min(n_samples, len(test_set))))
    loader = DataLoader(test_set, batch_size=256, shuffle=False)

    evidence, alphas, labels = [], [], []
    with torch.no_grad():
        for x, y in loader:
            out, alpha = model(x.to(device))
            evidence.append(out.cpu().numpy())
            alphas.append(alpha.cpu().numpy())
            labels.append(y.numpy())
    return (np.concatenate(evidence)[:n_samples],
            np.concatenate(alphas)[:n_samples],
            np.concatenate(labels)[:n_samples])


def power_scale(eta: np.ndarray, T: float) -> np.ndarray:
    """``p ~ eta ** (1/T)`` renormalised (temperature on the predictive)."""
    scaled = np.clip(eta, 1e-12, None) ** (1.0 / T)
    return scaled / scaled.sum(axis=1, keepdims=True)


def geometric_predictive(eta: np.ndarray, lam: float, K: int) -> np.ndarray:
    """Predictive ``alpha*(lam) / S*(lam)`` for every row of ``eta``.

    Rows with zero evidence (``eta`` exactly uniform) are returned unchanged
    from ``eta``: their ``alpha*`` is ``1`` up to floating-point noise, so the
    argmax of the solution would be decided by tie-breaking rather than by the
    data.  Keeping ``eta`` makes the reported accuracy independent of that
    noise; the probabilities are identical either way.
    """
    out = np.empty_like(eta)
    for i, row in enumerate(eta):
        S, _, alpha = algorithm_1_exact(row, lam, K)
        pi = alpha / S
        part = np.sort(pi)
        if part[-1] - part[-2] < 1e-12:
            pi = row.copy()
        out[i] = pi
    return out


def summarise(probs: np.ndarray, labels: np.ndarray) -> dict:
    """Accuracy / ECE / NLL / Brier for one predictive distribution."""
    return {
        "acc": float(np.mean(probs.argmax(axis=1) == labels)),
        "ece": compute_ece(probs, labels),
        "nll": compute_nll(probs, labels),
        "brier": compute_brier(probs, labels),
    }


def fit_temperature(eta: np.ndarray, labels: np.ndarray) -> float:
    """Minimise NLL over the single power-scaling exponent."""
    res = minimize_scalar(
        lambda T: compute_nll(power_scale(eta, T), labels),
        bounds=(0.2, 20.0),
        method="bounded",
    )
    return float(res.x)



def main(argv=None):
    """Fit each one-parameter family and print the held-out metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=4000)
    parser.add_argument("--arch", default="cnn64")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--cache", default=CACHE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", default=os.path.join(REPO_ROOT, "experiments",
                                      "calibration_results.json")
    )
    args = parser.parse_args(argv)

    set_global_seed(args.seed)
    os.chdir(REPO_ROOT)
    K = 10

    if os.path.exists(args.cache):
        with np.load(args.cache) as npz:
            evidence, alpha, labels = npz["evidence"], npz["alpha"], npz["labels"]
    else:
        model = load_backbone(
            args.checkpoint or os.path.join(
                REPO_ROOT, f"cifar10_{args.arch}_edl.pth"
            ),
            arch=args.arch, evidential=True, device=args.device,
        )
        evidence, alpha, labels = extract_with_labels(
            model, args.n_samples, args.device
        )
        np.savez_compressed(args.cache, evidence=evidence, alpha=alpha,
                            labels=labels)
        print(f"[INFO] cached to {args.cache}")

    eta = alpha / alpha.sum(axis=1, keepdims=True)
    n = len(labels)
    cut = n // 2
    fit, test = slice(0, cut), slice(cut, n)
    print(f"[INFO] N={n} (fit {cut}, evaluate {n - cut})")

    rows = {"EDL raw": summarise(eta[test], labels[test])}

    T = fit_temperature(eta[fit], labels[fit])
    rows["temperature"] = summarise(power_scale(eta[test], T), labels[test])
    rows["temperature"]["T"] = T

    grid = {}
    for lam in LAM_GRID:
        grid[lam] = compute_nll(geometric_predictive(eta[fit], lam, K),
                                labels[fit])
        print(f"[INFO] lam={lam:<7} fit NLL={grid[lam]:.4f}")
    best_lam = min(grid, key=grid.get)
    rows["geometry"] = summarise(
        geometric_predictive(eta[test], best_lam, K), labels[test]
    )
    rows["geometry"]["lam"] = best_lam
    rows["fit_nll_grid"] = {str(k): v for k, v in grid.items()}

    print("\n" + "=" * 64)
    print(f"{'method':<14}{'params':<8}{'acc':<8}{'ECE':<9}{'NLL':<9}{'Brier'}")
    print("-" * 64)
    for name in ("EDL raw", "temperature", "geometry"):
        r = rows[name]
        params = 0 if name == "EDL raw" else 1
        print(f"{name:<14}{params:<8}{r['acc']:<8.4f}{r['ece']:<9.4f}"
              f"{r['nll']:<9.4f}{r['brier']:.4f}")
    print("=" * 64)
    print(f"best lam on the fit half: {best_lam}   temperature: {T:.3f}")

    with open(args.out, "w") as fh:
        json.dump(rows, fh, indent=2)
    print(f"[INFO] results written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
