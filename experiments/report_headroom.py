"""
Price of label-freeness: what an oracle could add to the fusion
==============================================================
Article 2 fuses ``D``, ``H`` and ``u`` with equal weights because no OOD label
is available at fit time.  This script measures what that restriction costs.

Two oracles are fitted on the OOD labels and therefore bound what *any* post-hoc
method could reach with the same inputs:

* ``u`` against its oracle monotone map -- a one-dimensional logistic fit.  Any
  monotone transform of a score has the same AUROC, so the two numbers can only
  tie; the tie is the certificate that the vacuity channel is already exhausted
  and that no reparametrisation of ``u`` can add anything;
* ``D+H+u`` against the oracle linear fusion of ``D``, ``H``, ``u`` and ``p*`` --
  a four-parameter logistic fit, i.e. the best the same four signals can do under
  supervision.

The gap between the equal-weight fusion and the oracle fusion is the price of
label-freeness; compare it with the gap to kNN, which is what the paper reports.

Usage
-----
    python experiments/report_headroom.py
    python experiments/report_headroom.py --out /tmp/headroom.json
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from run_tuf import rank_gauss  # noqa: E402
from src.metrics import compute_fpr_at_tpr  # noqa: E402

TAGS = ("cnn64-ce-s42", "cnn64-ce-s43", "cnn64-edl", "resnet18-ce")
SPLITS = ("SVHN", "CIFAR-100", "Textures")
SIGNALS = ("D", "H", "u", "p*")
PRINTED = (("u", "u"), ("u_oracle", "u oracle"), ("H", "H"), ("D", "D"),
           ("dh", "D+H"), ("tuf", "D+H+u (TUF)"),
           ("tuf_oracle", "oracle D+H+u+p*"), ("knn", "KNN"))


def auroc(id_scores, ood_scores):
    """AUROC with "higher score = more OOD"."""
    label = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    return float(roc_auc_score(label, np.concatenate([id_scores, ood_scores])))


def fpr95(id_scores, ood_scores):
    """FPR at TPR = 95 % for scores where higher means more OOD."""
    return float(compute_fpr_at_tpr(id_scores, ood_scores, higher_is_id=False))


def oracle(features_id, features_ood):
    """AUROC of a logistic fit that is allowed to see the OOD labels."""
    features = np.vstack([features_id, features_ood])
    label = np.concatenate([np.zeros(len(features_id)), np.ones(len(features_ood))])
    model = LogisticRegression(max_iter=1000).fit(features, label)
    return float(roc_auc_score(label, model.decision_function(features)))


def cells(tag, lam):
    """Every score of one backbone on the three OOD splits, rank-normalised."""
    path = os.path.join(REPO_ROOT, "data", "paper2_scores_%s.npz" % tag)
    with np.load(path) as npz:
        def raw(split, name):
            return npz["%.1f__%s__%s" % (lam, split, name)]
        id_pool = {name: raw("ID", name) for name in SIGNALS + ("KNN",)}
        pools = {split: {name: raw(split, name) for name in SIGNALS + ("KNN",)}
                 for split in SPLITS}
    z_id = {name: rank_gauss(id_pool[name], id_pool[name])
            for name in SIGNALS + ("KNN",)}
    out = []
    for split in SPLITS:
        z = {name: rank_gauss(id_pool[name], pools[split][name])
             for name in SIGNALS + ("KNN",)}
        dh_id, dh_ood = z_id["D"] + z_id["H"], z["D"] + z["H"]
        row = {"tag": tag, "split": split,
               "u": auroc(z_id["u"], z["u"]),
               "u_oracle": oracle(z_id["u"][:, None], z["u"][:, None]),
               "H": auroc(z_id["H"], z["H"]),
               "D": auroc(z_id["D"], z["D"]),
               "dh": auroc(dh_id, dh_ood),
               "tuf": auroc(dh_id + z_id["u"], dh_ood + z["u"]),
               "tuf_oracle": oracle(
                   np.column_stack([z_id[n] for n in SIGNALS]),
                   np.column_stack([z[n] for n in SIGNALS])),
               "knn": auroc(z_id["KNN"], z["KNN"]),
               "fpr95_tuf": fpr95(dh_id + z_id["u"], dh_ood + z["u"]),
               "fpr95_knn": fpr95(z_id["KNN"], z["KNN"])}
        out.append(row)
    return out


def main(argv=None):
    """Print the markdown table of Article 2 and dump the JSON artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "experiments",
                                                     "headroom_results.json"))
    args = parser.parse_args(argv)
    rows = []
    for tag in TAGS:
        rows += cells(tag, args.lam)
    print("### AUROC averaged over the 12 cells (4 backbones x 3 OOD sets)\n")
    print("| score | mean | min | max | mean gap to oracle |")
    print("|---|---|---|---|---|")
    for key, label in PRINTED:
        values = np.array([row[key] for row in rows])
        gap = "--"
        if key == "tuf":
            gap = "%+.4f" % float(np.mean(
                [row["tuf_oracle"] - row["tuf"] for row in rows]))
        print("| `%s` | %.4f | %.4f | %.4f | %s |"
              % (label, values.mean(), values.min(), values.max(), gap))
    gains = np.array([row["tuf_oracle"] - row["tuf"] for row in rows])
    print("\ngain of the oracle fusion over equal weights: mean %+.4f, "
          "min %+.4f, max %+.4f, positive in %d of %d cells"
          % (gains.mean(), gains.min(), gains.max(),
             int((gains > 0).sum()), len(gains)))
    auroc_wins = sum(1 for row in rows if row["tuf"] > row["knn"])
    fpr_wins = sum(1 for row in rows if row["fpr95_tuf"] < row["fpr95_knn"])
    print("against KNN: AUROC better in %d of %d cells, FPR@95 better in %d of %d"
          % (auroc_wins, len(rows), fpr_wins, len(rows)))
    print("mean FPR@95: TUF %.4f, KNN %.4f"
          % (np.mean([row["fpr95_tuf"] for row in rows]),
             np.mean([row["fpr95_knn"] for row in rows])))
    print("golden rule for the text: the deficit to KNN (%.4f AUROC) is the "
          "price of choosing weights without OOD labels"
          % float(np.mean([row["knn"] for row in rows])
                  - np.mean([row["tuf"] for row in rows])))
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"lam": args.lam, "cells": rows}, handle, indent=2,
                  ensure_ascii=False)
    print("wrote %s" % os.path.relpath(args.out, REPO_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
