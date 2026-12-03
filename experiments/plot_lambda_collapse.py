"""
Figure 4: the active-set size predicts the vacuity increment
============================================================
Scatter of ``mean p*`` on the ID pool against the mean increment ``u - H`` of the
three OOD sets, for every ``(backbone, lambda)`` of ``run_lambda_sweep.py``.
Points of one backbone are joined in the order of ``lambda``, so the same model
sweeps a trajectory while different backbones populate different regions: the
law is then tested on two independent axes at once instead of on four points
across backbones.

The figure is drawn from ``experiments/lambda_sweep_results.json`` only, so it
cannot drift from the table built from the same file.  ``--check`` verifies the
rank correlation and returns a non-empty problem list on a drift.

Usage
-----
    python experiments/plot_lambda_collapse.py
    python experiments/plot_lambda_collapse.py --check --json /tmp/f4.json
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO_ROOT, "experiments", "lambda_sweep_results.json")
DEFAULT_OUT = os.path.join(REPO_ROOT, "docs", "figures",
                           "article2_fig4_lambda.png")
COLORS = {"cnn64-ce-s42": "#3B6EA5", "cnn64-ce-s43": "#6B9AC4",
          "cnn64-edl": "#B44A4A", "resnet18-ce": "#C77C3A"}
MARKERS = {"cnn64-ce-s42": "o", "cnn64-ce-s43": "s",
           "cnn64-edl": "^", "resnet18-ce": "D"}
MIN_RHO = 0.9

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def load(path):
    """The sweep artifact as ``{tag: [row, ...]}`` sorted by ``lambda``."""
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)["rows"]
    grouped = {}
    for row in rows:
        grouped.setdefault(row["tag"], []).append(row)
    for group in grouped.values():
        group.sort(key=lambda item: item["lam"])
    return grouped


def stats(grouped):
    """``(x, y, rho, p)`` of the collapse across all points."""
    x = np.array([row["mean_p_id"] for group in grouped.values() for row in group])
    y = np.array([row["mean_duh"] for group in grouped.values() for row in group])
    rho, p_value = spearmanr(x, y)
    return x, y, float(rho), float(p_value)


def draw(grouped, out):
    """Scatter with one trajectory per backbone, saved to ``out``."""
    x, y, rho, p_value = stats(grouped)
    figure, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.axhline(0.0, color="#888888", linewidth=0.8, zorder=1)
    for tag, group in grouped.items():
        xs = [row["mean_p_id"] for row in group]
        ys = [row["mean_duh"] for row in group]
        ax.plot(xs, ys, color=COLORS.get(tag, "#444444"), linewidth=0.9,
                marker=MARKERS.get(tag, "o"), markersize=3.4,
                markerfacecolor="white", markeredgewidth=0.9, label=tag,
                zorder=2)
    ax.set_xlabel("mean $p^*$ on the ID pool")
    ax.set_ylabel("mean $\\Delta(u - H)$ over the three OOD sets")
    ax.set_title("Сжатие пустотности предсказывает вклад $u$: "
                 "$\\rho = %.3f$, $n = %d$" % (rho, len(x)))
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25, linewidth=0.6)
    figure.savefig(out)
    plt.close(figure)
    return rho, p_value


def check(path, grouped):
    """Problems that would mean the figure contradicts the table."""
    problems = []
    if len(grouped) < 4:
        problems.append("expected four backbones, found %d" % len(grouped))
    for tag, group in grouped.items():
        if len(group) < 5:
            problems.append("%s has %d lambda values, expected 5"
                            % (tag, len(group)))
    rho, p_value = stats(grouped)[2:]
    if rho < MIN_RHO:
        problems.append("rank correlation dropped to %.3f" % rho)
    if p_value > 1e-3:
        problems.append("rank correlation is not significant: p = %.2e"
                        % p_value)
    return problems


def main(argv=None):
    """Draw the figure, optionally verify it against the artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--json", default="")
    args = parser.parse_args(argv)
    grouped = load(args.source)
    rho, p_value = draw(grouped, args.out)
    print("wrote %s (rho = %.3f, p = %.2e)" % (args.out, rho, p_value))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"rho": rho, "p": p_value,
                       "points": sum(len(group) for group in grouped.values())},
                      handle, indent=2)
    if args.check:
        problems = check(args.source, grouped)
        for problem in problems:
            print("  " + problem)
        if problems:
            return 1
        print("check passed: %d points, rho = %.3f"
              % (sum(len(group) for group in grouped.values()), rho))
    return 0


if __name__ == "__main__":
    sys.exit(main())
