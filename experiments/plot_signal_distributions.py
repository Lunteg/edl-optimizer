"""
Figure 3: distributions of the three uncertainty signals, ID against OOD
=======================================================================
Draws the 3x3 panel of Article 2 (rows ``D``, ``H``, ``u``; columns SVHN,
CIFAR-100, Textures) from the per-sample dumps of ``run_tuf.py --save-scores``.
Each panel shows the violin of the ID pool next to the violin of the OOD pool,
with the median and the interquartile range drawn as lines, and prints in the
panel title the AUROC of that signal *computed by the paper's own protocol*:
the mean over five independent 1 000/1 000 draws with seeds 42...46, exactly as
``run_tuf.seed_means`` does it.  The titles therefore coincide with tables
3a--3c instead of drifting from them by the subsampling noise.

Nothing is read from the manuscript: every number comes from the frozen
checkpoints, so the figure cannot contradict the tables.  ``--json`` writes the
twelve panel AUROCs for ``tests/test_figure3.py``; ``--check`` compares them
with ``experiments/pilot5_textures_<tag>.json`` and fails on a mismatch.

Usage
-----
    python experiments/plot_signal_distributions.py
    python experiments/plot_signal_distributions.py --out docs/figures/f3.png
    python experiments/plot_signal_distributions.py --check --json /tmp/f3.json
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ("SVHN", "CIFAR-100", "Textures")
SIGNALS = ("D", "H", "u")
SIGNAL_RU = {"D": "$D$", "H": "$H$", "u": "$u$"}
N_DRAWS = 1000
SEEDS = (42, 43, 44, 45, 46)

COLOR_ID = "#3B6EA5"
COLOR_OOD = "#C77C3A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})



def load_scores(path: str, lam: float) -> dict:
    """Return ``{split: {signal: array}}`` for the ID pool and every OOD set."""
    with np.load(path) as npz:
        keys = npz.files
        out = {}
        for split in ("ID",) + SPLITS:
            prefix = f"{lam:g}__{split}__"
            if prefix + "D" not in keys:
                raise SystemExit(f"missing {prefix}D in {path}")
            out[split] = {name: npz[prefix + name] for name in SIGNALS}
    return out


def auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """AUROC with "higher score = more OOD" (the convention of the article)."""
    label = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    return float(roc_auc_score(label, np.concatenate([id_scores, ood_scores])))


def seed_mean_auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Mean AUROC over the five 1 000/1 000 draws of ``run_tuf.seed_means``."""
    per_seed = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        ii = rng.choice(len(id_scores), N_DRAWS, replace=False)
        io = rng.choice(len(ood_scores), N_DRAWS, replace=False)
        per_seed.append(auroc(id_scores[ii], ood_scores[io]))
    return float(np.mean(per_seed))


def panel_table(scores: dict) -> dict:
    """``{split: {signal: seed-mean AUROC}}`` for the nine panels."""
    return {split: {name: seed_mean_auroc(scores["ID"][name],
                                          scores[split][name])
                    for name in SIGNALS}
            for split in SPLITS}



def draw_panel(ax, values_id, values_ood) -> None:
    """One violin pair with median and interquartile lines."""
    parts = ax.violinplot([values_id, values_ood], positions=(0, 1),
                          widths=0.72, showextrema=False, points=200)
    for body, color in zip(parts["bodies"], (COLOR_ID, COLOR_OOD)):
        body.set_facecolor(color)
        body.set_edgecolor("black")
        body.set_linewidth(0.4)
        body.set_alpha(0.85)
    for position, values in enumerate((values_id, values_ood)):
        q1, median, q3 = np.percentile(values, (25, 50, 75))
        ax.plot([position - 0.3, position + 0.3], [median, median],
                color="white", linewidth=1.6, solid_capstyle="butt", zorder=4)
        ax.plot([position - 0.3, position + 0.3], [median, median],
                color="black", linewidth=0.7, solid_capstyle="butt", zorder=5)
        for quartile in (q1, q3):
            ax.plot([position - 0.22, position + 0.22], [quartile, quartile],
                    color="black", linewidth=0.5, linestyle=(0, (1.5, 1.2)),
                    zorder=4)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks((0, 1))
    ax.set_xticklabels(("ID", "OOD"))
    ax.tick_params(length=2.5, pad=1.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def figure(scores: dict, aurocs: dict):
    """Build the 3x3 figure and return it."""
    fig, axes = plt.subplots(len(SIGNALS), len(SPLITS),
                             figsize=(6.9, 6.1), sharex="col", squeeze=False)
    for column, split in enumerate(SPLITS):
        for row, name in enumerate(SIGNALS):
            ax = axes[row][column]
            values_id = scores["ID"][name]
            values_ood = scores[split][name]
            if name == "H":
                values_id = np.log10(np.clip(values_id, 1e-12, None))
                values_ood = np.log10(np.clip(values_ood, 1e-12, None))
            draw_panel(ax, values_id, values_ood)
            label = f"AUROC = {aurocs[split][name]:.4f}".replace(".", ",")
            ax.set_title(f"{split}\n{label}" if row == 0 else label, pad=3)
            if name == "H":
                ticks = [-5, -4, -3, -2, -1, 0]
                ax.set_yticks(ticks)
                ax.set_yticklabels([f"$10^{{{t}}}$" for t in ticks])
            if column == 0:
                ax.set_ylabel(SIGNAL_RU[name], fontsize=9)
    handles = [Patch(facecolor=COLOR_ID, edgecolor="black", linewidth=0.4,
                     label="ID"),
               Patch(facecolor=COLOR_OOD, edgecolor="black", linewidth=0.4,
                     label="OOD"),
               Line2D([], [], color="black", linewidth=0.7, label="медиана"),
               Line2D([], [], color="black", linewidth=0.5,
                      linestyle=(0, (1.5, 1.2)), label="квартили")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.005), handlelength=1.6,
               columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=0.6, w_pad=0.4)
    return fig


def check(aurocs: dict, path: str, tag: str, lam: float) -> list:
    """Compare the panel AUROCs with ``pilot5_textures_<tag>.json``."""
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)[tag]
    problems = []
    for split in SPLITS:
        for name in SIGNALS:
            target = record["lams"][f"{lam:g}"]["splits"][split]["auroc"][name]
            if abs(aurocs[split][name] - target) > 5e-5:
                problems.append(f"{split} / {name}: plotted "
                                f"{aurocs[split][name]:.6f}, artefact "
                                f"{target:.6f}")
    return problems


def main(argv=None) -> int:
    """Draw the figure, optionally writing and checking the AUROC table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="resnet18-ce")
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--scores", default=None,
                        help="default: data/paper2_scores_<tag>.npz")
    parser.add_argument("--out", default=os.path.join(
        REPO_ROOT, "docs", "figures", "article2_fig3_signals.png"))
    parser.add_argument("--json", default=None,
                        help="write {split: {signal: AUROC}} here")
    parser.add_argument("--check", action="store_true",
                        help="compare with experiments/pilot5_textures_<tag>.json")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    path = args.scores or os.path.join(REPO_ROOT, "data",
                                       f"paper2_scores_{args.tag}.npz")
    scores = load_scores(path, args.lam)
    aurocs = panel_table(scores)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig = figure(scores, aurocs)
    fig.savefig(args.out, dpi=args.dpi)
    plt.close(fig)

    print(f"wrote {os.path.relpath(args.out, REPO_ROOT)}")
    for split in SPLITS:
        cells = ", ".join(f"{name} {aurocs[split][name]:.4f}"
                          for name in SIGNALS)
        print(f"  {split}: {cells}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(aurocs, handle, ensure_ascii=False, indent=2)
        print(f"wrote {args.json}")

    if args.check:
        pilot = os.path.join(REPO_ROOT, "experiments",
                             f"pilot5_textures_{args.tag}.json")
        problems = check(aurocs, pilot, args.tag, args.lam)
        for problem in problems:
            print(f"  {problem}")
        if problems:
            return 1
        print("panel AUROCs match experiments/pilot5_textures_"
              f"{args.tag}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

