"""
Sensitivity of the vacuity channel to ``lambda``: one intervention, one axis
===========================================================================
Article 2 fixes ``lambda = 0.1`` and reports one number ``mean p*`` per backbone.
This script turns ``lambda`` into a controlled intervention: the same cached
softmax vectors ``eta`` are solved at several regularisation strengths, so only
the vacuity channel changes while ``D`` and ``H`` stay fixed by construction.

For every ``(backbone, lambda, OOD split)`` it reports ``mean p*`` on the ID pool,
the share of objects with ``p* = 1``, the AUROC of ``u``, ``H``, ``D+H`` and
``TUF``, and the increments ``u - H`` and ``TUF - (D+H)``.  Solving is the
expensive part, so the ``S*`` and ``p*`` arrays are cached per backbone in
``data/lambda_sweep_<tag>.npz`` and reused on a rerun, the way ``run_tuf.py``
caches features.

Usage
-----
    python experiments/run_lambda_sweep.py
    python experiments/run_lambda_sweep.py --lams 0.01 0.1 --out /tmp/lam.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from src.solver import algorithm_1_exact  # noqa: E402
from run_tuf import rank_gauss  # noqa: E402

TAGS = ("cnn64-ce-s42", "cnn64-ce-s43", "cnn64-edl", "resnet18-ce")
LAMS = (0.01, 0.03, 0.1, 0.3, 1.0)
SPLITS = ("SVHN", "CIFAR-100", "Textures")
BASE = ("D", "H")


def auroc(id_scores, ood_scores):
    """AUROC with "higher score = more OOD"."""
    label = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    return float(roc_auc_score(label, np.concatenate([id_scores, ood_scores])))


def solve(eta, lam, K):
    """``(S*, p*)`` of every row of ``eta`` at one value of ``lambda``."""
    total = np.empty(len(eta))
    active = np.empty(len(eta), dtype=int)
    for index, row in enumerate(eta):
        total[index], active[index], _alpha = algorithm_1_exact(row, lam, K)
    return total, active


def cached(cache, path, key, eta, lam, K):
    """Solve one block unless the cached arrays are already on disk."""
    if key + "S" in cache:
        return cache[key + "S"], cache[key + "P"]
    total, active = solve(eta, lam, K)
    cache[key + "S"] = total
    cache[key + "P"] = active
    np.savez(path, **cache)
    return total, active


def run_backbone(tag, lams, cache_dir):
    """One row per ``(lambda, split)`` of a single backbone."""
    cache_path = os.path.join(cache_dir, "lambda_sweep_%s.npz" % tag)
    cache = {}
    if os.path.exists(cache_path):
        with np.load(cache_path) as stored:
            cache = {name: stored[name] for name in stored.files}
    with np.load(os.path.join(REPO_ROOT, "data", "tuf5t_%s.npz" % tag)) as npz:
        eta = {split: npz[split + "_eta"] for split in ("ID",) + SPLITS}
    with np.load(os.path.join(REPO_ROOT, "data",
                              "paper2_scores_%s.npz" % tag)) as npz:
        def score(split, name):
            return npz["0.1__%s__%s" % (split, name)]
        z_id = {name: rank_gauss(score("ID", name), score("ID", name))
                for name in BASE}
        z_ood = {split: {name: rank_gauss(score("ID", name), score(split, name))
                         for name in BASE} for split in SPLITS}
    K = eta["ID"].shape[1]
    rows = []
    for lam in lams:
        start = time.time()
        total_id, active_id = cached(cache, cache_path, "%.3f|ID|" % lam,
                                     eta["ID"], lam, K)
        unit_id = rank_gauss(K / total_id, K / total_id)
        row = {"tag": tag, "lam": lam,
               "mean_p_id": float(active_id.mean()),
               "frac_one_id": float((active_id == 1).mean()),
               "mean_S_id": float(total_id.mean()),
               "ms_per_sample": 1000.0 * (time.time() - start) / len(total_id)}
        for split in SPLITS:
            total_ood, active_ood = cached(cache, cache_path,
                                          "%.3f|%s|" % (lam, split),
                                          eta[split], lam, K)
            unit_ood = rank_gauss(K / total_id, K / total_ood)
            base_id = z_id["D"] + z_id["H"]
            base_ood = z_ood[split]["D"] + z_ood[split]["H"]
            cell = {"mean_p_ood": float(active_ood.mean()),
                    "u": auroc(unit_id, unit_ood),
                    "h": auroc(z_id["H"], z_ood[split]["H"]),
                    "dh": auroc(base_id, base_ood),
                    "tuf": auroc(base_id + unit_id, base_ood + unit_ood)}
            cell["duh"] = cell["u"] - cell["h"]
            cell["dtuf"] = cell["tuf"] - cell["dh"]
            row[split] = cell
        row["mean_duh"] = float(np.mean([row[s]["duh"] for s in SPLITS]))
        row["mean_tuf"] = float(np.mean([row[s]["tuf"] for s in SPLITS]))
        rows.append(row)
        print("[%s lam=%.2f] mean p*=%.3f frac1=%.3f meanTUF=%.4f meanDuH=%+.4f"
              % (tag, lam, row["mean_p_id"], row["frac_one_id"],
                 row["mean_tuf"], row["mean_duh"]), flush=True)
    return rows


def main(argv=None):
    """Solve the grid, print a summary line per cell, dump the JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags", nargs="+", default=list(TAGS))
    parser.add_argument("--lams", nargs="+", type=float, default=list(LAMS))
    parser.add_argument("--cache-dir", default=os.path.join(REPO_ROOT, "data"))
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "experiments",
                                                     "lambda_sweep_results.json"))
    args = parser.parse_args(argv)
    rows = []
    for tag in args.tags:
        rows += run_backbone(tag, args.lams, args.cache_dir)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"lams": args.lams, "rows": rows}, handle, indent=2,
                  ensure_ascii=False)
    print("wrote %s (%d rows)" % (os.path.relpath(args.out, REPO_ROOT), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
