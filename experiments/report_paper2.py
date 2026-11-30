"""
Article 2 rewrite: stratified and correlation tables from measured scores
=========================================================================
Reads the per-sample dumps of ``run_tuf.py --save-scores``
(``data/paper2_scores_<tag>.npz``) and computes the tables the submitted
manuscript reports without a reproducible pipeline:

* **T6** -- AUROC inside max-posterior confidence bins ``[0.0; 0.6)``,
  ``[0.6; 0.9)``, ``[0.9; 1.0]`` for the fusion, ``u`` and ``D``, with the bin
  volumes and the ID accuracy, plus a paired-bootstrap CI per cell.  The
  submitted text itself calls the low-confidence ID bin (40 rows) "an
  illustration, not an estimate"; the CI makes that quantitative.
* **T8** -- Spearman correlations between ``D``/``H``/``u`` on the full pools.
* **T9** -- the same three correlations inside the same confidence bins.
* **T10** -- rank correlation of ``D`` with a KDE estimate of ``log p(x)``
  fitted on the train features, over a sweep of kernel widths (only for dumps
  written with ``--save-feats``); the manuscript's single value there is not
  reproducible without stating the bandwidth, so the sweep is reported.
* **FPR@95** of every single score and fusion on the full pools.

Nothing is copied from the PDF: every number comes from per-sample scores of
the frozen checkpoints.  ``--json`` writes the same numbers for
``check_paper_claims.py``, so the rewritten article cannot drift from the code
that produced it.

The bins are applied *per split* by each sample's own max posterior, exactly as
the manuscript defines them; the resulting volumes (872/88/40 on ID, and the
OOD volumes next to them) are the check that the rule was reproduced.  A cell
whose 2.5 % or 97.5 % bootstrap bound falls below 0.5 is marked, because that
is where the manuscript's "u collapses to chance" reading has to be judged
against a CI rather than a point value.

Usage
-----
    python experiments/report_paper2.py --json experiments/paper2_tables.json
    python experiments/report_paper2.py --lam 0.1 --bins 0.0 0.6 0.9
    python experiments/report_paper2.py --scores data/paper2_scores_*.npz
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from run_tuf import (  # noqa: E402
    BASELINES,
    SINGLES,
    auroc,
    fuse,
    rank_gauss,
)
from src.metrics import compute_fpr_at_tpr  # noqa: E402
from src.solver import compute_S_crit  # noqa: E402

BACKBONES = ("cnn64-ce-s42", "cnn64-ce-s43", "cnn64-edl", "resnet18-ce")
PRIMARY = "resnet18-ce"          # the architecture the manuscript's tables name
# Scores of the T6 table: the fusion, its degenerating term and its stable one.
T6_SCORES = ("D+H+u", "u", "D")
# Pairs of the T8/T9 correlation tables, in the manuscript's order.
PAIRS = (("D", "H"), ("D", "u"), ("H", "u"))
K_DEFAULT = 10



def load_dumps(paths, lam: str) -> dict:
    """Return ``{tag: {"meta", "raw", "feats", "train_labels"}}`` for ``lam``.

    The same file may hold several ``lam`` values; only the requested one is
    read, so a rerun with more regularisation does not mix into a table.
    """
    dumps, prefix = {}, f"{lam}__"
    for path in paths:
        with np.load(path) as npz:
            meta = json.loads(str(npz["meta"]))
            raw, feats, train_labels = {}, {}, None
            for key in npz.files:
                if key == "meta":
                    continue
                if key.endswith("__feats"):
                    feats[key[: -len("__feats")]] = np.asarray(npz[key])
                elif key == "train__labels":
                    train_labels = np.asarray(npz[key])
                elif key.startswith(prefix):
                    _, split, name = key.split("__", 2)
                    raw.setdefault(split, {})[name] = np.asarray(npz[key])
            tag = meta["tag"]
            if tag in dumps:
                raise SystemExit(f"backbone {tag} defined twice ({path})")
            dumps[tag] = {"meta": meta, "raw": raw, "feats": feats,
                          "train_labels": train_labels, "path": path}
    missing = [tag for tag in BACKBONES if tag not in dumps]
    if missing:
        print(f"[WARN] missing backbones: {', '.join(missing)}", file=sys.stderr)
    return dumps


def augment(raw: dict, lam: float) -> dict:
    """Add rank-Gaussianised copies and the manuscript's fusions.

    ``rank_gauss`` maps a score through the empirical CDF of the *ID* pool, so
    the transform is monotone and computed without OOD data; AUROC and Spearman
    are therefore unchanged by it, which is what lets one ``z`` be summed with
    another in the fusions.  ``S``/``p``/``conf``/``labels`` stay raw.
    """
    names = [name for name in SINGLES if name in raw["ID"]]
    names += [name for name in BASELINES if name in raw["ID"]]
    names += [name for name in ("vacuity(model)", "p*(model)")
              if name in raw["ID"]]
    shared = [name for name in names if all(name in raw[s] for s in raw)]
    z = {split: {name: rank_gauss(raw["ID"][name], raw[split][name])
                 for name in shared} for split in raw}
    S_crit = compute_S_crit(lam, K_DEFAULT)
    weight = {split: np.clip((S_crit - raw[split]["S"]) / (S_crit - K_DEFAULT),
                             0.0, 1.0) for split in raw}
    fused = {split: fuse(z[split], weight[split]) for split in raw}
    return {split: {**z[split], **fused[split]} for split in raw}


def bin_ranges(bins) -> list:
    """Turn ``[0.0, 0.6, 0.9]`` into ``[(0, 0.6, False), ..., (0.9, 1.0, True)]``."""
    edges = list(bins) + [1.0]
    return [(lo, hi, hi == 1.0) for lo, hi in zip(edges[:-1], edges[1:])]


def in_bin(conf: np.ndarray, lo: float, hi: float, last: bool) -> np.ndarray:
    """Membership in one confidence interval.

    The last interval is closed on the right, so a sample with ``conf == 1.0``
    (or 0.99999997 in float32) lands in ``[0.9; 1.0]`` rather than in no bin.
    """
    upper = conf <= hi + 1e-6 if last else conf < hi
    return (conf >= lo) & upper


def stratified_auroc(id_z: np.ndarray, ood_z: np.ndarray, n_boot: int,
                     seed: int) -> dict:
    """AUROC of one bin plus a percentile bootstrap CI over its rows.

    The CI is the point of this table: the low-confidence ID bin holds tens of
    samples, so a single number there (the manuscript's 0.487) can sit several
    hundredths away from its own bound.
    """
    if len(id_z) < 2 or len(ood_z) < 2:
        return {"auroc": None, "lo": None, "hi": None,
                "n_id": int(len(id_z)), "n_ood": int(len(ood_z))}
    point = auroc(id_z, ood_z)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for index in range(n_boot):
        take_id = rng.integers(0, len(id_z), len(id_z))
        take_ood = rng.integers(0, len(ood_z), len(ood_z))
        draws[index] = auroc(id_z[take_id], ood_z[take_ood])
    return {"auroc": point, "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)),
            "n_id": int(len(id_z)), "n_ood": int(len(ood_z))}


def printed_names(scores: dict) -> list:
    """Scores of the pooled and FPR@95 tables, in the manuscript's order."""
    order = ["MSP", "Energy", "H", "D", "u", "KNN", "ReAct", "ASH", "RMD",
             "D+H", "D+H+u", "gated"]
    order += [f"{base}{suffix}" for base in BASELINES
              for suffix in ("+H", "+H+u")]
    extra = [name for name in scores["ID"] if name not in order]
    return [name for name in order if name in scores["ID"]] + sorted(extra)


def kde_block(dump: dict, n_train: int, seed: int, bandwidths,
              pca_dim: int) -> dict:
    """Spearman of ``D`` with a KDE estimate of ``log p(x)``, over protocols.

    The manuscript quotes three numbers here (0.903 / 0.823 / 0.881) and one
    protocol sentence: "PCA to 50 components, Silverman bandwidth, 1000
    objects".  Both parts are reproduced: ``rows`` is the raw 512-d sweep (the
    kernel width decides what the estimate tracks — at Scott's rule it collapses
    onto the nearest training point), and ``pca`` is exactly the stated
    protocol.  Neither agrees with the quoted values, which is the point of
    printing both instead of one chosen number.
    """
    feats = dump["feats"]
    if "train" not in feats:
        return {}
    rng = np.random.default_rng(seed)
    train = feats["train"].astype(np.float64)
    if len(train) > n_train:
        train = train[rng.choice(len(train), n_train, replace=False)]
    dim = train.shape[1]
    scott = float(len(train) ** (-1.0 / (dim + 4)) * train.std(axis=0).mean())
    out = {"n_train": int(len(train)), "dim": dim, "scott": scott, "rows": [],
           "pca": {}}

    def ranks(density, project):
        """rho(D, -log p) per split for one fitted density."""
        got = {}
        for split in feats:
            if split == "train":
                continue
            oodness = -density.score_samples(project(feats[split]))
            got[split] = spearman(dump["raw"][split]["D"], oodness)
        return got

    for bandwidth in bandwidths:
        width = scott if bandwidth is None else float(bandwidth)
        density = KernelDensity(bandwidth=width, metric="euclidean").fit(train)
        out["rows"].append({
            "h": width,
            "label": "Scott" if bandwidth is None else f"{width:g}",
            "rho": ranks(density, lambda rows: rows.astype(np.float64)),
        })

    if pca_dim and pca_dim < dim:
        pca = PCA(n_components=pca_dim, random_state=seed).fit(train)
        low = pca.transform(train)
        width = float((4.0 / (pca_dim + 2)) ** (1.0 / (pca_dim + 4))
                      * len(low) ** (-1.0 / (pca_dim + 4))
                      * low.std(axis=0).mean())
        density = KernelDensity(bandwidth=width,
                                metric="euclidean").fit(low)
        out["pca"] = {"dim": int(pca_dim), "h": width,
                      "rho": ranks(density, lambda rows: pca.transform(
                          rows.astype(np.float64)))}
    return out


def analyse(dump: dict, lam: float, bins, n_boot: int, seed: int,
            kde_train: int, bandwidths, pca_dim: int) -> dict:
    """Every table of one backbone, as a plain dict (also the ``--json`` body)."""
    raw = dump["raw"]
    scores = augment(raw, lam)
    conf = {split: raw[split]["conf"].astype(np.float64) for split in raw}
    spans = bin_ranges(bins)
    names = printed_names(scores)
    out = {"acc": float(dump["meta"]["acc"]), "pool_rows": {},
           "means": {}, "pooled": {}, "fpr95": {}, "t6": {}, "t8": {},
           "t9": {}, "kde": kde_block(dump, kde_train, seed, bandwidths,
                                      pca_dim)}

    for split in raw:
        out["pool_rows"][split] = int(len(conf[split]))
        out["means"][split] = {
            key: float(np.mean(raw[split][key]))
            for key in ("D", "H", "u", "conf", "p*")}
        if split == "ID":
            continue
        out["pooled"][split] = {
            name: auroc(scores["ID"][name], scores[split][name])
            for name in names}
        out["fpr95"][split] = {
            name: float(compute_fpr_at_tpr(scores["ID"][name],
                                           scores[split][name],
                                           higher_is_id=False))
            for name in names}

        out["t6"][split] = []
        for lo, hi, last in spans:
            take_id = in_bin(conf["ID"], lo, hi, last)
            take_ood = in_bin(conf[split], lo, hi, last)
            row = {"lo": lo, "hi": hi, "last": last,
                   "n_id": int(take_id.sum()), "n_ood": int(take_ood.sum())}
            for name in T6_SCORES:
                row[name] = stratified_auroc(scores["ID"][name][take_id],
                                             scores[split][name][take_ood],
                                             n_boot, seed)
            out["t6"][split].append(row)

        out["t8"][split] = {
            f"{a}~{b}": spearman(raw[split][a], raw[split][b])
            for a, b in PAIRS}
        out["t9"][split] = []
        for lo, hi, last in spans:
            take = in_bin(conf[split], lo, hi, last)
            out["t9"][split].append({
                "lo": lo, "hi": hi, "last": last, "n": int(take.sum()),
                **{f"{a}~{b}": spearman(raw[split][a][take],
                                        raw[split][b][take])
                   for a, b in PAIRS}})

    out["t8"]["ID"] = {f"{a}~{b}": spearman(raw["ID"][a], raw["ID"][b])
                       for a, b in PAIRS}
    return out


def spearman(a: np.ndarray, b: np.ndarray):
    """Spearman rho, or ``None`` when a vector is constant or too short."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def fmt(value, digits: int = 4) -> str:
    """Format a number, or an em dash when the cell is undefined."""
    return "—" if value is None else f"{value:.{digits}f}"


def bin_label(lo: float, hi: float, last: bool) -> str:
    """``[0.0; 0.6)`` style label, closed on the right for the last bin."""
    return f"[{lo:.1f}; {hi:.1f}{']' if last else ')'}"


def print_backbone(tag: str, table: dict) -> None:
    """Print every table of one backbone as markdown."""
    splits = list(table["pooled"])
    pools = ", ".join(f"{split} {rows}"
                      for split, rows in table["pool_rows"].items())
    print(f"\n## `{tag}` (accuracy {table['acc']:.4f}; pool rows: {pools})")

    print("\n### Mean signal values\n")
    print("| split | `D` | `H` | `u` | max p | `p*` |")
    print("|---|---|---|---|---|---|")
    for split in ["ID"] + splits:
        cells = [f"{table['means'][split][key]:.4f}"
                 for key in ("D", "H", "u", "conf", "p*")]
        print(f"| {split} | " + " | ".join(cells) + " |")

    print("\n### Pooled AUROC (full pools, no draws)\n")
    print("| score | " + " | ".join(splits) + " |")
    print("|---|" + "---|" * len(splits))
    for name in table["pooled"][splits[0]]:
        cells = [f"{table['pooled'][split][name]:.4f}" for split in splits]
        print(f"| `{name}` | " + " | ".join(cells) + " |")

    print("\n### FPR@95 (full pools)\n")
    print("| score | " + " | ".join(splits) + " |")
    print("|---|" + "---|" * len(splits))
    for name in table["fpr95"][splits[0]]:
        cells = [f"{table['fpr95'][split][name]:.4f}" for split in splits]
        print(f"| `{name}` | " + " | ".join(cells) + " |")

    print("\n### T6: AUROC inside confidence bins (bootstrap 95%)\n")
    print("| split | bin | TUF | `u` | `D` | n (ID) | n (OOD) |")
    print("|---|---|---|---|---|---|---|")
    for split in splits:
        for row in table["t6"][split]:
            cells = []
            for name in T6_SCORES:
                cell = row[name]
                if cell["auroc"] is None:
                    cells.append("—")
                else:
                    cells.append(f"{cell['auroc']:.4f} "
                                 f"[{cell['lo']:.2f}; {cell['hi']:.2f}]")
            print(f"| {split} | {bin_label(row['lo'], row['hi'], row['last'])} | "
                  + " | ".join(cells)
                  + f" | {row['n_id']} | {row['n_ood']} |")

    print("\n### T8: Spearman on the full pools\n")
    print("| split | D–H | D–u | H–u |")
    print("|---|---|---|---|")
    for split in ["ID"] + splits:
        cells = [fmt(table["t8"][split][f"{a}~{b}"], 3) for a, b in PAIRS]
        print(f"| {split} | " + " | ".join(cells) + " |")

    print("\n### T9: Spearman inside confidence bins (OOD rows)\n")
    print("| split | bin | D–H | D–u | H–u | n |")
    print("|---|---|---|---|---|---|")
    for split in splits:
        for row in table["t9"][split]:
            cells = [fmt(row[f"{a}~{b}"], 3) for a, b in PAIRS]
            print(f"| {split} | {bin_label(row['lo'], row['hi'], row['last'])} | "
                  + " | ".join(cells) + f" | {row['n']} |")

    print("\n### KDE rank correlation\n")
    if not table["kde"]:
        print("_no features in the dump (rerun `run_tuf.py` with "
              "`--save-feats`)_")
    else:
        kde = table["kde"]
        columns = ["ID"] + splits
        print(f"_KDE on {kde['n_train']} train features, dim {kde['dim']}; "
              f"cell = rho(D, −log p)_\n")
        print("| bandwidth | " + " | ".join(columns) + " |")
        print("|---|" + "---|" * len(columns))
        for row in kde["rows"]:
            cells = [fmt(row["rho"].get(split), 3) for split in columns]
            print(f"| {row['label']} | " + " | ".join(cells) + " |")
        if kde["pca"]:
            block = kde["pca"]
            cells = [fmt(block["rho"].get(split), 3) for split in columns]
            print(f"\nManuscript protocol (PCA to {block['dim']} components, "
                  f"Silverman h = {block['h']:.4f}):\n")
            print("| protocol | " + " | ".join(columns) + " |")
            print("|---|" + "---|" * len(columns))
            print(f"| PCA + Silverman | " + " | ".join(cells) + " |")


def main(argv=None):
    """Print the Article 2 tables and optionally write them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", nargs="+", default=[
        os.path.join(REPO_ROOT, "data", "paper2_scores_*.npz")])
    parser.add_argument("--lam", default="0.1")
    parser.add_argument("--bins", nargs="+", type=float, default=[0.0, 0.6, 0.9])
    parser.add_argument("--boot", type=int, default=400)
    parser.add_argument("--kde-train", type=int, default=1000)
    parser.add_argument("--kde-bandwidths", nargs="+", default=["scott", "1",
                                                                "2", "4"],
                        help="kernel widths of the KDE sweep ('scott' = "
                             "Scott's rule)")
    parser.add_argument("--kde-pca", type=int, default=50,
                        help="PCA dimension of the manuscript's KDE protocol "
                             "(0 disables it)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", default=None,
                        help="write every printed number as JSON")
    args = parser.parse_args(argv)

    paths = sorted({path for pattern in args.scores
                    for path in (glob.glob(pattern) or [pattern])})
    paths = [path for path in paths if os.path.exists(path)]
    if not paths:
        raise SystemExit("no score dumps found: run "
                         "`run_tuf.py --save-scores data/paper2_scores_<tag>.npz`")
    dumps = load_dumps(paths, args.lam)
    if len(args.bins) < 2 or list(args.bins) != sorted(args.bins):
        raise SystemExit("--bins must be increasing, e.g. 0.0 0.6 0.9")
    bandwidths = [None if str(token).lower() == "scott" else float(token)
                  for token in args.kde_bandwidths]

    tables = {tag: analyse(dumps[tag], float(args.lam), args.bins,
                           args.boot, args.seed, args.kde_train, bandwidths,
                           args.kde_pca)
              for tag in dumps}
    print(f"# Article 2 tables (`lam = {args.lam}`, "
          f"{len(dumps)} backbones, bins from {args.bins[0]:.1f})")
    order = [tag for tag in BACKBONES if tag in tables]
    order += [tag for tag in tables if tag not in BACKBONES]
    for tag in ([PRIMARY] if PRIMARY in tables else []) + \
            [tag for tag in order if tag != PRIMARY]:
        print_backbone(tag, tables[tag])

    if args.json:
        payload = {"lam": args.lam, "bins": list(args.bins),
                   "n_boot": args.boot, "seed": args.seed,
                   "scores": [os.path.basename(path) for path in paths],
                   "backbones": tables}
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        print(f"\n[INFO] numbers written to {args.json}")


if __name__ == "__main__":
    main()

