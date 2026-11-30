"""
EDL pilot: repeat the toolkit evaluation on an evidential backbone
==================================================================
The first pilot used ``cifar10_resnet18.pth``, a plain cross-entropy model
whose softmax is already informative.  The manuscripts, however, are about
*evidential* networks, where ``alpha = evidence + 1`` is part of the model
and the vacuity ``K / S`` is the network's own uncertainty.  This script
repeats the evaluation on such a backbone
(``experiments/train_backbone.py --objective edl``) and compares:

* ``MSP``            -- ``max_k alpha_k / S`` (the EDL predictive)
* ``Energy``         -- ``-logsumexp`` of the head outputs
* ``vacuity(model)`` -- ``K / S`` of the *network's own* ``alpha``
* ``p*(model)``      -- ``#{k : alpha_k > 1}`` of the network's own ``alpha``
* ``vacuity(post)``  -- ``K / S*`` from the exact solver on ``alpha / S``
* ``p*(post)``       -- active-set size from the exact solver

Usage
-----
    python experiments/run_edl_pilot.py --n-samples 1000
    python experiments/run_edl_pilot.py --datasets ID SVHN --lams 0.03 0.1
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from run_pilot import build_dataset  # noqa: E402
from train_backbone import checkpoint_path, load_backbone  # noqa: E402
from src.metrics import (  # noqa: E402
    compute_auroc,
    compute_energy,
    compute_fpr_at_tpr,
)
from src.posthoc import solve_geometry, vacuity_score  # noqa: E402
from src.utils import set_global_seed  # noqa: E402

CACHE = os.path.join(REPO_ROOT, "data", "logits_edl.npz")
LAMS_DEFAULT = (0.01, 0.03, 0.1, 0.3, 1.0)


@torch.no_grad()
def extract(model, loader, n_samples: int, device: str):
    """Return ``(outputs, alpha, eta)`` for the first ``n_samples`` rows.

    For an evidential model ``eta = alpha / S``; for a cross-entropy model
    ``alpha`` is ``None`` and ``eta = softmax(outputs)``.
    """
    outputs, alphas = [], []
    seen = 0
    for x, _ in loader:
        if seen >= n_samples:
            break
        out, alpha = model(x.to(device))
        outputs.append(out.cpu().numpy())
        if alpha is not None:
            alphas.append(alpha.cpu().numpy())
        seen += x.size(0)
    outputs = np.concatenate(outputs)[:n_samples]
    if alphas:
        alpha = np.concatenate(alphas)[:n_samples]
        eta = alpha / alpha.sum(axis=1, keepdims=True)
    else:
        alpha = np.zeros((0, 0))
        shifted = outputs - outputs.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        eta = exp / exp.sum(axis=1, keepdims=True)
    return outputs, alpha, eta


def load_or_extract(names, n_samples: int, device: str, arch: str,
                    checkpoint: str = None, cache_path: str = CACHE,
                    objective: str = "edl"):
    """Return ``{name: (outputs, alpha, eta)}``, cached on disk."""
    cache = {}
    if os.path.exists(cache_path):
        with np.load(cache_path) as npz:
            cache = {k: npz[k] for k in npz.files}

    missing = [n for n in names if f"{n}_eta" not in cache]
    if missing:
        path = checkpoint or checkpoint_path(arch, objective)
        model = load_backbone(
            path, arch=arch, evidential=(objective == "edl"), device=device
        )
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        for name in missing:
            print(f"[INFO] extracting {n_samples} {objective} outputs for {name}...")
            loader = DataLoader(build_dataset(name), batch_size=256, shuffle=False)
            evidence, alpha, eta = extract(model, loader, n_samples, device)
            cache[f"{name}_evidence"] = evidence
            cache[f"{name}_alpha"] = alpha
            cache[f"{name}_eta"] = eta
        np.savez_compressed(cache_path, **cache)
        print(f"[INFO] cached to {cache_path}")

    return {
        n: (cache[f"{n}_evidence"], cache[f"{n}_alpha"], cache[f"{n}_eta"])
        for n in names
    }


def main(argv=None):
    """Run the EDL pilot and print the score table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--datasets", nargs="+", default=["ID", "SVHN", "CIFAR-100"])
    parser.add_argument("--lams", nargs="+", type=float, default=list(LAMS_DEFAULT))
    parser.add_argument("--arch", default="cnn64")
    parser.add_argument("--objective", choices=("edl", "ce"), default="edl")
    parser.add_argument("--checkpoint", default=None,
                        help="override the default checkpoint path")
    parser.add_argument("--cache", default=None,
                        help="cache path (default: data/logits_<objective>.npz)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", default=os.path.join(REPO_ROOT, "experiments", "edl_pilot_results.json")
    )
    args = parser.parse_args(argv)

    set_global_seed(args.seed)
    os.chdir(REPO_ROOT)
    K = 10

    data = load_or_extract(
        args.datasets, args.n_samples, args.device, args.arch,
        checkpoint=args.checkpoint,
        cache_path=args.cache or os.path.join(
            REPO_ROOT, "data", f"logits_{args.objective}.npz"
        ),
        objective=args.objective,
    )
    ev_id, alpha_id, eta_id = data["ID"]

    base = {
        "MSP": (eta_id.max(axis=1), True),
        "Energy": (compute_energy(ev_id), False),
    }
    if alpha_id.size:
        base["vacuity(model)"] = (vacuity_score(alpha_id.sum(axis=1), K), False)
        base["p*(model)"] = (np.sum(alpha_id > 1.0, axis=1).astype(float), False)

    print("\n" + "=" * 84)
    print(f"EDL PILOT: evidential backbone, N={len(eta_id)}")
    print("=" * 84)
    results = {"n_samples": int(len(eta_id)), "baselines": {}, "lams": {}}

    print(f"\n{'score':<16}" + "".join(f"{n:<14}" for n in args.datasets if n != "ID"))
    print("-" * 84)
    for name, (id_s, higher) in base.items():
        row = []
        for ood in args.datasets:
            if ood == "ID":
                continue
            ev, alpha, eta = data[ood]
            scores = {
                "MSP": eta.max(axis=1),
                "Energy": compute_energy(ev),
            }
            if alpha.size:
                scores["vacuity(model)"] = vacuity_score(alpha.sum(axis=1), K)
                scores["p*(model)"] = np.sum(alpha > 1.0, axis=1).astype(float)
            ood_s = scores[name]
            auroc = compute_auroc(id_s, ood_s, higher_is_id=higher)
            fpr = compute_fpr_at_tpr(id_s, ood_s, higher_is_id=higher)
            results["baselines"].setdefault(ood, {})[name] = {
                "auroc": float(auroc), "fpr95": float(fpr)
            }
            row.append(f"{auroc:.3f}/{fpr:.3f}")
        print(f"{name:<16}" + "".join(f"{v:<14}" for v in row))

    print(f"\n{'lam':<7}{'OOD':<11}{'vac post':<12}{'p* post':<12}"
          f"{'FPR vac':<10}{'FPR p*':<10}{'mean p* ID/OOD'}")
    print("-" * 84)
    for lam in args.lams:
        S_id, p_id = solve_geometry(eta_id, lam)
        vac_id = vacuity_score(S_id, K)
        for ood in args.datasets:
            if ood == "ID":
                continue
            _, _, eta = data[ood]
            S_ood, p_ood = solve_geometry(eta, lam)
            vac_ood = vacuity_score(S_ood, K)
            a_vac = compute_auroc(vac_id, vac_ood, higher_is_id=False)
            a_p = compute_auroc(p_id, p_ood, higher_is_id=False)
            f_vac = compute_fpr_at_tpr(vac_id, vac_ood, higher_is_id=False)
            f_p = compute_fpr_at_tpr(p_id, p_ood, higher_is_id=False)
            print(f"{lam:<7.3f}{ood:<11}{a_vac:<12.3f}{a_p:<12.3f}"
                  f"{f_vac:<10.3f}{f_p:<10.3f}{p_id.mean():.2f}/{p_ood.mean():.2f}")
            results["lams"].setdefault(str(lam), {})[ood] = {
                "auroc_vacuity_posthoc": float(a_vac),
                "auroc_p_posthoc": float(a_p),
                "fpr95_vacuity": float(f_vac),
                "fpr95_p": float(f_p),
                "mean_p_id": float(p_id.mean()),
                "mean_p_ood": float(p_ood.mean()),
                "mean_S_id": float(S_id.mean()),
                "mean_S_ood": float(S_ood.mean()),
            }

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
    print(f"\n[INFO] results written to {args.out}")


if __name__ == "__main__":
    main()
