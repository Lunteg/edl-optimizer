"""
Is ``mean p*`` a law or a trend?  Statistics behind Figure 4
===========================================================
``plot_lambda_collapse.py`` draws the scatter of ``mean p*`` against the vacuity
increment; this script reports the numbers behind it and the tests a referee
asks of a relation fitted on the same quantity it explains.

* **collapse** -- Spearman ``rho`` over the 20 ``(backbone, lambda)`` points of
  ``lambda_sweep_results.json`` and inside every trajectory separately.  The
  pooled value is optimistic because the five ``lambda`` points of one backbone
  are not independent, so the per-trajectory values are the honest ones.
* **monotonicity** -- how many adjacent ``lambda`` steps move ``mean p*`` and
  ``Delta(u - H)`` in the same direction, and where the plateaus are.
* **generalisation** -- leave-one-backbone-out: ``Delta(u - H)`` is regressed on
  ``mean p*`` over the points of the other three backbones and predicted on the
  held-out trajectory.  This is the only test that separates a law from a
  description, because the held-out backbone never enters the fit.
* **matched points** -- pairs from different backbones whose ``mean p*`` agrees
  to within ``TOL``.  If two backbones with the same active-set size show
  different increments, the collapse is not arithmetic in ``p*`` alone, and the
  residual has to be reported.
* **ceiling** -- the ``lambda`` beyond which the increment stops moving.

Reads ``experiments/lambda_sweep_results.json`` and writes
``experiments/law_results.json``; ``--check`` returns a non-zero exit code when
a manuscript-level claim about the law no longer holds.

Usage
-----
    python experiments/report_lambda_law.py
    python experiments/report_lambda_law.py --check
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO_ROOT, "experiments", "lambda_sweep_results.json")
OUT = os.path.join(REPO_ROOT, "experiments", "law_results.json")
TOL = 0.05
PLATEAU = 1e-4
INACTIVE = 0.002
MIN_RHO = 0.9
MIN_PRED_R = 0.8


def load(path):
    """Rows of the sweep grouped by backbone and sorted by ``lambda``."""
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)["rows"]
    grouped = {}
    for row in rows:
        grouped.setdefault(row["tag"], []).append(row)
    for group in grouped.values():
        group.sort(key=lambda item: item["lam"])
    return grouped


def pairs(grouped):
    """``(tag, x, y)`` of every point, ``x = mean p*``, ``y = Delta(u - H)``."""
    out = []
    for tag, group in grouped.items():
        for row in group:
            out.append((tag, float(row["mean_p_id"]), float(row["mean_duh"])))
    return out


def collapse(points):
    """Pooled and per-backbone Spearman correlation."""
    x = np.array([point[1] for point in points])
    y = np.array([point[2] for point in points])
    rho, p_value = spearmanr(x, y)
    per_backbone = {}
    for tag in sorted({point[0] for point in points}):
        sub = [point for point in points if point[0] == tag]
        if len({round(point[2], 12) for point in sub}) < 2:
            per_backbone[tag] = {"rho": None, "p": None, "n": len(sub)}
            continue
        sub_rho, sub_p = spearmanr([point[1] for point in sub],
                                   [point[2] for point in sub])
        per_backbone[tag] = {"rho": float(sub_rho), "p": float(sub_p),
                             "n": len(sub)}
    return {"rho": float(rho), "p": float(p_value), "n": len(points),
            "per_backbone": per_backbone}


def monotone(grouped):
    """Adjacent-``lambda`` steps, counting agreement and flat steps."""
    out = {}
    for tag, group in grouped.items():
        steps, same, flat = 0, 0, 0
        for left, right in zip(group, group[1:]):
            steps += 1
            dy = right["mean_duh"] - left["mean_duh"]
            if abs(dy) <= PLATEAU:
                flat += 1
            elif (right["mean_p_id"] - left["mean_p_id"]) * dy > 0:
                same += 1
        out[tag] = {"steps": steps, "same_direction": same, "flat": flat,
                    "dy": [float(right["mean_duh"] - left["mean_duh"])
                           for left, right in zip(group, group[1:])]}
    return out


def amplitude(grouped):
    """Span of the increment inside every trajectory.

    A backbone whose ``mean p*`` barely moves has no room to show the law: the
    evidential head is the null case of the paper, and its span is what tells
    the null apart from a failed prediction.
    """
    return {tag: float(max(row["mean_duh"] for row in group)
                       - min(row["mean_duh"] for row in group))
            for tag, group in grouped.items()}


def matched(points, tol=TOL):
    """Pairs from different backbones with ``|d mean p*| <= tol``."""
    out = []
    for index, first in enumerate(points):
        for second in points[index + 1:]:
            if first[0] == second[0]:
                continue
            if abs(first[1] - second[1]) <= tol:
                out.append({"a": first[0], "b": second[0],
                            "x": float((first[1] + second[1]) / 2.0),
                            "dy": float(first[2] - second[2])})
    return sorted(out, key=lambda item: abs(item["dy"]), reverse=True)


def loo(points):
    """Leave-one-backbone-out linear fit of ``y`` on ``x``."""
    tags = sorted({point[0] for point in points})
    out = {}
    for tag in tags:
        train = [point for point in points if point[0] != tag]
        test = [point for point in points if point[0] == tag]
        x_train = np.array([point[1] for point in train])
        y_train = np.array([point[2] for point in train])
        slope, intercept = np.polyfit(x_train, y_train, 1)
        actual = np.array([point[2] for point in test])
        predicted = slope * np.array([point[1] for point in test]) + intercept
        out[tag] = {"slope": float(slope), "intercept": float(intercept),
                    "actual": [float(value) for value in actual],
                    "predicted": [float(value) for value in predicted],
                    "mae": float(np.abs(actual - predicted).mean()),
                    "max_error": float(np.abs(actual - predicted).max())}
        if len({round(value, 12) for value in actual}) > 1:
            out[tag]["r"] = float(np.corrcoef(actual, predicted)[0, 1])
        else:
            out[tag]["r"] = None
    x = np.array([point[1] for point in points])
    y = np.array([point[2] for point in points])
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    out["_pooled"] = {"slope": float(slope), "intercept": float(intercept),
                      "r2": float(1.0 - residual.var() / y.var())}
    return out


def build(path):
    """All statistics of the law in one dictionary."""
    grouped = load(path)
    points = pairs(grouped)
    return {"source": os.path.relpath(path, REPO_ROOT),
            "collapse": collapse(points),
            "monotone": monotone(grouped),
            "amplitude": amplitude(grouped),
            "matched": matched(points),
            "loo": loo(points)}


def main(argv=None):
    """Print the report and dump the JSON artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    stats = build(args.source)
    pooled = stats["collapse"]
    print("collapse: rho = %.3f, p = %.2e, n = %d"
          % (pooled["rho"], pooled["p"], pooled["n"]))
    for tag, value in pooled["per_backbone"].items():
        if value["rho"] is None:
            print("  %-14s constant" % tag)
        else:
            print("  %-14s rho = %.3f (p = %.2e, n = %d)"
                  % (tag, value["rho"], value["p"], value["n"]))
    steps = sum(item["steps"] for item in stats["monotone"].values())
    same = sum(item["same_direction"] for item in stats["monotone"].values())
    flat = sum(item["flat"] for item in stats["monotone"].values())
    print("adjacent steps: %d, same direction %d, flat %d"
          % (steps, same, flat))
    for tag, value in stats["amplitude"].items():
        print("amplitude %-14s %.4f" % (tag, value))
    for item in stats["matched"][:6]:
        print("matched x = %.3f: %s vs %s, dy = %+.4f"
              % (item["x"], item["a"], item["b"], item["dy"]))
    for tag, value in stats["loo"].items():
        if tag.startswith("_"):
            continue
        print("LOO %-14s mae = %.4f, max = %.4f, r = %s"
              % (tag, value["mae"], value["max_error"],
                 "--" if value["r"] is None else "%.3f" % value["r"]))
    print("pooled fit: y = %+.4f x %+.4f, R2 = %.3f"
          % (stats["loo"]["_pooled"]["slope"],
             stats["loo"]["_pooled"]["intercept"],
             stats["loo"]["_pooled"]["r2"]))
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)
    print("wrote %s" % os.path.relpath(args.out, REPO_ROOT))
    if args.check:
        return check(stats)
    return 0


def check(stats):
    """Problems that would invalidate the manuscript's wording of the law."""
    problems = []
    if stats["collapse"]["rho"] < MIN_RHO:
        problems.append("pooled rho dropped to %.3f" % stats["collapse"]["rho"])
    flat = [tag for tag, span in stats["amplitude"].items() if span < INACTIVE]
    for tag, value in stats["collapse"]["per_backbone"].items():
        if value["rho"] is None or tag in flat:
            continue
        if value["rho"] < 0.5:
            problems.append("%s trajectory is not monotone: rho = %.3f"
                            % (tag, value["rho"]))
    held_out = [(tag, value) for tag, value in stats["loo"].items()
                if not tag.startswith("_") and value["r"] is not None
                and tag not in flat]
    if not held_out:
        problems.append("no held-out backbone can be correlated")
    for tag, value in held_out:
        if value["r"] < MIN_PRED_R:
            problems.append("leave-one-out prediction of %s fails: r = %.3f"
                            % (tag, value["r"]))
    for problem in problems:
        print("  " + problem)
    if problems:
        print("%d problem(s)" % len(problems))
        return 1
    print("check passed: %d active trajectories, %d inactive (control) skipped"
          % (len(stats["amplitude"]) - len(flat), len(flat)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
