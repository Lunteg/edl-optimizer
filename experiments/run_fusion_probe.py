"""
Where does ``u`` help and where does it hurt?  A weight sweep on the fusion
=======================================================================
Article 2 fuses ``D``, ``H`` and ``u`` with equal weights and reports that the
fusion beats ``D+H`` on AUROC but loses on the tail: on ResNet-18 the FPR@95 is
0,1935 / 0,3277 for ``D+H`` against 0,2915 / 0,3564 for ``TUF``.  A recipe that
improves the mean and degrades the tail is not a contradiction -- it says what
the third signal carries -- but the paper owes the mechanism rather than the
observation.

The script measures it directly: the fusion is re-weighted as ``D + H + w u`` and
``w`` is swept from 0 to 1.  If the deficit is caused by ``u`` entering the sum,
the tail must degrade monotonically in ``w`` while the mean improves; if the
deficit comes from the equal weights themselves, some ``w`` in the interior
should beat both ends.  Nothing is trained and nothing is re-solved: the script
reads the cached scores of ``paper2_scores_<tag>.npz``, so the sweep is free and
exactly comparable with Tables 11--13 of the paper.

Reported per cell (4 backbones x 3 OOD sets): AUROC and FPR@95 of ``D``, ``H``,
``u``, ``KNN``, ``D+H``, ``D+H+w u`` for ``w`` in ``--weights``, ``D+u``, ``H+u``,
an ID-standardised mean of the fusion and kNN, and the oracle logistic fits on
``(D,H,u)`` and ``(D,H,u,p*)``.

``--check`` re-derives the committed ``headroom_results.json`` at ``w = 0`` and
``w = 1``, so the sweep cannot drift away from the tables it explains.

Usage
-----
    python experiments/run_fusion_probe.py
    python experiments/run_fusion_probe.py --check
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
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
HEADROOM = os.path.join(REPO_ROOT, "experiments", "headroom_results.json")
OUT = os.path.join(REPO_ROOT, "experiments", "fusion_probe_results.json")
TOL = 5e-4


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


def standardise(id_scores, ood_scores):
    """Divide by the ID standard deviation, so two composites are commensurate."""
    scale = float(np.std(id_scores))
    return id_scores / scale, ood_scores / scale



def cells(tag, lam):
    """Every variant of one backbone on the three OOD splits."""
    path = os.path.join(REPO_ROOT, "data", "paper2_scores_%s.npz" % tag)
    with np.load(path) as npz:
        def raw(split, name):
            return npz["%.1f__%s__%s" % (lam, split, name)]
        names = SIGNALS + ("KNN",)
        id_pool = {name: raw("ID", name) for name in names}
        pools = {split: {name: raw(split, name) for name in names}
                 for split in SPLITS}
    z_id = {name: rank_gauss(id_pool[name], id_pool[name]) for name in names}
    out = []
    for split in SPLITS:
        z = {name: rank_gauss(id_pool[name], pools[split][name])
             for name in names}
        base_id = z_id["D"] + z_id["H"]
        base_ood = z["D"] + z["H"]
        scores = {}

        def add(name, id_scores, ood_scores):
            scores[name] = {"auroc": auroc(id_scores, ood_scores),
                            "fpr95": fpr95(id_scores, ood_scores)}

        add("D", z_id["D"], z["D"])
        add("H", z_id["H"], z["H"])
        add("u", z_id["u"], z["u"])
        add("KNN", z_id["KNN"], z["KNN"])
        add("D+H", base_id, base_ood)
        for weight in WEIGHTS:
            add("D+H+%.2fu" % weight, base_id + weight * z_id["u"],
                base_ood + weight * z["u"])
        add("D+u", z_id["D"] + z_id["u"], z["D"] + z["u"])
        add("H+u", z_id["H"] + z_id["u"], z["H"] + z["u"])
        fused_id, fused_ood = standardise(base_id + z_id["u"],
                                          base_ood + z["u"])
        knn_id, knn_ood = standardise(z_id["KNN"], z["KNN"])
        add("fusion+KNN", fused_id + knn_id, fused_ood + knn_ood)
        for label, used in (("oracle(D,H,u)", ("D", "H", "u")),
                            ("oracle(D,H,u,p*)", SIGNALS)):
            scores[label] = {"auroc": oracle(
                np.column_stack([z_id[name] for name in used]),
                np.column_stack([z[name] for name in used])), "fpr95": None}
        out.append({"tag": tag, "split": split, "scores": scores})
    return out



def summary(rows, lam=0.1):
    """Mean AUROC and FPR@95 of every variant, with the cell counts."""
    names = list(rows[0]["scores"])
    out = {}
    for name in names:
        auroc_all = np.array([row["scores"][name]["auroc"] for row in rows])
        tail = [row["scores"][name]["fpr95"] for row in rows]
        knn_tail = np.array([row["scores"]["KNN"]["fpr95"] for row in rows])
        knn_auroc = np.array([row["scores"]["KNN"]["auroc"] for row in rows])
        entry = {"auroc_mean": float(auroc_all.mean()),
                 "auroc_min": float(auroc_all.min()),
                 "auroc_wins_vs_knn": int((auroc_all > knn_auroc).sum())}
        if all(value is not None for value in tail):
            tail_array = np.array(tail)
            entry["fpr95_mean"] = float(tail_array.mean())
            entry["fpr95_max"] = float(tail_array.max())
            entry["fpr95_wins_vs_knn"] = int((tail_array < knn_tail).sum())
        else:
            entry["fpr95_mean"] = None
        entry["per_split_auroc"] = {
            split: float(np.mean([row["scores"][name]["auroc"]
                                  for row in rows if row["split"] == split]))
            for split in SPLITS}
        entry["per_split_fpr95"] = {
            split: (None if entry["fpr95_mean"] is None else
                    float(np.mean([row["scores"][name]["fpr95"]
                                   for row in rows if row["split"] == split])))
            for split in SPLITS}
        out[name] = entry
    return {"lam": lam, "cells": len(rows), "variants": out}


def check(payload):
    """The sweep must re-derive the committed headroom artifact at w = 0 and 1."""
    problems = []
    with open(HEADROOM, encoding="utf-8") as handle:
        headroom = json.load(handle)
    wanted = {"D+H": "dh", "D+H+1.00u": "tuf", "KNN": "knn",
              "oracle(D,H,u,p*)": "tuf_oracle"}
    for cell in payload["cells"]:
        reference = [item for item in headroom["cells"]
                     if item["tag"] == cell["tag"]
                     and item["split"] == cell["split"]]
        if not reference:
            problems.append("no headroom cell for %s / %s"
                            % (cell["tag"], cell["split"]))
            continue
        reference = reference[0]
        for name, key in wanted.items():
            ours = cell["scores"][name]["auroc"]
            if abs(ours - reference[key]) > TOL:
                problems.append("%s / %s: %s AUROC %.4f, headroom %.4f"
                                % (cell["tag"], cell["split"], name, ours,
                                   reference[key]))
        for name, key in (("D+H+1.00u", "fpr95_tuf"), ("KNN", "fpr95_knn")):
            ours = cell["scores"][name]["fpr95"]
            if abs(ours - reference[key]) > TOL:
                problems.append("%s / %s: %s FPR@95 %.4f, headroom %.4f"
                                % (cell["tag"], cell["split"], name, ours,
                                   reference[key]))
    if len(payload["cells"]) != len(headroom["cells"]):
        problems.append("%d cells against %d in headroom"
                        % (len(payload["cells"]), len(headroom["cells"])))
    for problem in problems[:10]:
        print("  " + problem)
    if problems:
        print("%d problem(s)" % len(problems))
        return 1
    print("check passed: %d cells reproduce headroom_results.json at w = 0 "
          "and w = 1 (tolerance %.0e)" % (len(payload["cells"]), TOL))
    return 0




def main(argv=None):
    """Sweep the weight of ``u``, print the tables, dump the JSON artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        with open(args.out, encoding="utf-8") as handle:
            return check(json.load(handle))
    rows = []
    for tag in TAGS:
        rows += cells(tag, args.lam)
    stats = summary(rows, args.lam)
    variants = stats["variants"]
    order = ["D", "H", "u", "KNN", "D+H"] + \
            ["D+H+%.2fu" % weight for weight in WEIGHTS] + \
            ["D+u", "H+u", "fusion+KNN", "oracle(D,H,u)", "oracle(D,H,u,p*)"]
    print("### AUROC and FPR@95 averaged over the %d cells\n" % stats["cells"])
    print("| score | mean AUROC | mean FPR@95 | AUROC vs KNN | FPR vs KNN |")
    print("|---|---|---|---|---|")
    for name in order:
        entry = variants[name]
        tail = ("--" if entry["fpr95_mean"] is None
                else "%.4f" % entry["fpr95_mean"])
        tail_wins = ("--" if entry["fpr95_mean"] is None
                     else "%d/12" % entry["fpr95_wins_vs_knn"])
        print("| `%s` | %.4f | %s | %d/12 | %s |"
              % (name, entry["auroc_mean"], tail, entry["auroc_wins_vs_knn"],
                 tail_wins))
    print("\n### FPR@95 by OOD split, mean over the four backbones\n")
    splits = list(SPLITS) + ["mean"]
    print("| score | " + " | ".join(splits) + " |")
    print("|" + "---|" * (len(splits) + 1))
    for name in ["D+H"] + ["D+H+%.2fu" % weight for weight in WEIGHTS] + \
            ["KNN"]:
        entry = variants[name]
        cells_out = ["%.4f" % entry["per_split_fpr95"][split]
                     for split in SPLITS] + ["%.4f" % entry["fpr95_mean"]]
        print("| `%s` | %s |" % (name, " | ".join(cells_out)))
    aurocs = [variants["D+H+%.2fu" % weight]["auroc_mean"]
              for weight in WEIGHTS]
    tails = [variants["D+H+%.2fu" % weight]["fpr95_mean"]
             for weight in WEIGHTS]
    print("\nAUROC over w = %s: %s (monotone: %s)"
          % ("/".join("%.2f" % weight for weight in WEIGHTS),
             ", ".join("%.4f" % value for value in aurocs),
             all(right > left for left, right in zip(aurocs, aurocs[1:]))))
    print("FPR@95 over w: %s (monotone: %s)"
          % (", ".join("%.4f" % value for value in tails),
             all(right > left for left, right in zip(tails, tails[1:]))))
    best = min(tails)
    print("best tail over the sweep: %.4f at w = %.2f"
          % (best, WEIGHTS[int(np.argmin(tails))]))
    payload = {"lam": args.lam, "weights": list(WEIGHTS),
               "tags": list(TAGS), "cells": rows, "summary": variants}
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print("wrote %s" % os.path.relpath(args.out, REPO_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
