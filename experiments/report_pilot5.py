"""
Pilot 5 report: the "u vs modern baselines" table for the article
==================================================================
Reads ``experiments/pilot5_results.json`` and prints the Gate-1 artefacts:

* the AUROC table of every single score and fusion, one table per OOD set;
* the paired-bootstrap deltas that the pre-registered hypotheses H5/H6 need;
* the H5/H6 verdicts against the decision rules written in
  ``docs/pilot_notes.md`` *before* the run (H7 is exploratory and is printed
  as the raw sign pattern).

The script never writes to the results file; it only formats it.  Every number
it prints is a value stored by ``experiments/run_tuf.py``, so the tables in the
paper and the JSON cannot drift apart.

Usage
-----
    python experiments/report_pilot5.py
    python experiments/report_pilot5.py --lam 0.1 \\
        --json experiments/pilot5_results.json

With the Textures extension (four per-backbone files, one per backbone), which
already contain the two pre-registered splits as well:

    python experiments/report_pilot5.py --splits SVHN CIFAR-100 Textures \\
        --json experiments/pilot5_textures_*.json

The H5/H6 verdicts are always computed on the eight *pre-registered*
(backbone x SVHN/CIFAR-100) cells, whatever ``--splits`` asks the tables to
print: the extension cells are descriptive and cannot revise a verdict.
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

BACKBONES = ("cnn64-ce-s42", "cnn64-ce-s43", "cnn64-edl", "resnet18-ce")
# Pre-registered OOD sets: the H5/H6/H7 verdicts are defined on these cells.
SPLITS = ("SVHN", "CIFAR-100")
BASELINES = ("KNN", "ReAct", "ASH", "RMD")
SINGLES = ("MSP", "Energy", "H", "D", "u", "KNN", "ReAct", "ASH", "RMD")
FUSIONS = ("D+H", "D+H+u", "gated") + tuple(
    f"{b}{suffix}" for b in BASELINES for suffix in ("+H", "+H+u"))


def load(paths) -> dict:
    """Load one or more results files and fail loudly on a missing backbone.

    Files are merged by backbone tag, so the Pilot 5 artefact and the four
    per-backbone Textures extension files can be read together.
    """
    if isinstance(paths, str):
        paths = [paths]
    data = {}
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for tag, record in json.load(handle).items():
                if tag in data:
                    raise SystemExit(f"backbone {tag} defined twice ({path})")
                data[tag] = record
    missing = [tag for tag in BACKBONES if tag not in data]
    if missing:
        raise SystemExit(f"missing backbones in {', '.join(paths)}: "
                         f"{', '.join(missing)}")
    return data


def cell(data: dict, tag: str, lam: str, split: str) -> dict:
    """The ``(backbone, lam, split)`` record."""
    return data[tag]["lams"][lam]["splits"][split]


def markdown(data: dict, lam: str, split: str, rows) -> str:
    """One markdown table: ``rows`` x backbones, AUROC over 1 000/1 000."""
    header = ["score"] + list(BACKBONES)
    lines = ["| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    for name in rows:
        cells = []
        for tag in BACKBONES:
            value = cell(data, tag, lam, split)["auroc"].get(name)
            cells.append("—" if value is None else f"{value:.4f}")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def delta_line(data: dict, lam: str, split: str, key: str) -> str:
    """One row of paired-bootstrap deltas (mean and 95% CI) per backbone."""
    cells = []
    for tag in BACKBONES:
        record = cell(data, tag, lam, split)["delta"].get(key)
        cells.append("—" if record is None else
                     f"{record['mean']:+.4f} [{record['lo']:+.4f}; "
                     f"{record['hi']:+.4f}]")
    return f"| `{key}` | " + " | ".join(cells) + " |"


def best_baseline(data: dict, tag: str, lam: str, split: str) -> str:
    """The strongest feature-space baseline of one cell (test-selected)."""
    auroc = cell(data, tag, lam, split)["auroc"]
    return max(BASELINES, key=lambda name: auroc[name])


def h5_verdict(data: dict, lam: str) -> tuple:
    """Count cells where kNN beats ``u``, and where kNN is the best single."""
    wins, best, violations, detail = 0, 0, [], []
    for tag in BACKBONES:
        for split in SPLITS:
            record = cell(data, tag, lam, split)
            auroc = record["auroc"]
            wins += int(auroc["KNN"] > auroc["u"])
            best += int(record["best_single_all"] == "KNN")
            margin = auroc["u"] - auroc["KNN"]
            if margin > 0.01:
                violations.append(f"{tag}/{split} ({margin:+.4f})")
            detail.append((tag, split, margin))
    ok = wins >= 6 and best >= 4 and not violations
    return ok, wins, best, violations, detail


def h6_verdict(data: dict, lam: str) -> tuple:
    """Cells where ``B+H+u`` beats ``B+H`` with a CI excluding 0."""
    wins, rows = 0, []
    for tag in BACKBONES:
        for split in SPLITS:
            best = best_baseline(data, tag, lam, split)
            key = f"{best}+H+u - {best}+H"
            record = cell(data, tag, lam, split)["delta"].get(key)
            if record is None:
                continue
            rows.append((tag, split, best, record))
            wins += int(record["lo"] > 0.0)
    ok = wins >= 4 and sum(r[3]["mean"] > 0.0 for r in rows) > len(rows) // 2
    return ok, wins, rows


def h7_report(data: dict, lam: str) -> list:
    """Sign of ``u - H`` on near-OOD (CIFAR-100) and far-OOD (SVHN)."""
    rows = []
    for tag in BACKBONES:
        near = cell(data, tag, lam, "CIFAR-100")["delta"]["u - H"]["mean"]
        far = cell(data, tag, lam, "SVHN")["delta"]["u - H"]["mean"]
        rows.append((tag, near, far))
    return rows


def main(argv=None):
    """Print the Gate-1 report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", nargs="+", default=[os.path.join(
        REPO_ROOT, "experiments", "pilot5_results.json")])
    parser.add_argument("--lam", default="0.1")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS),
                        help="OOD sets to tabulate (verdicts stay on the "
                             "pre-registered two)")
    args = parser.parse_args(argv)

    data = load(args.json)
    print(f"# Pilot 5 report (`lam = {args.lam}`)\n")
    print("| backbone | accuracy | pool rows |")
    print("|---|---|---|")
    for tag in BACKBONES:
        rows = data[tag].get("pool_rows") or {}
        if rows:
            pools = ", ".join(f"{k} {v}" for k, v in rows.items())
        else:
            pools = f"{(data[tag].get('pool') or 0)} (requested)"
        print(f"| {tag} | {data[tag]['acc']:.4f} | {pools} |")

    for split in args.splits:
        print(f"\n## Singles, `{split}`\n")
        print(markdown(data, args.lam, split, SINGLES))
        print(f"\n## Fusions, `{split}`\n")
        print(markdown(data, args.lam, split, FUSIONS))

    print("\n## Paired-bootstrap deltas (95%)\n")
    keys = ["u - H", "u - KNN", "KNN - H", "D+H+u - D+H"]
    keys += [f"{b}+H+u - {b}+H" for b in BASELINES]
    keys += [f"D+H+u - {b}" for b in BASELINES]
    for split in args.splits:
        print(f"\n### `{split}`\n")
        header = ["delta"] + list(BACKBONES)
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for key in keys:
            print(delta_line(data, args.lam, split, key))

    ok5, wins5, best5, violations, _ = h5_verdict(data, args.lam)
    print(f"\n## H5 (kNN beats `u`): {'PASS' if ok5 else 'FAIL'}\n")
    cells = len(BACKBONES) * len(SPLITS)
    print(f"* cells with `AUROC(KNN) > AUROC(u)`: {wins5}/{cells} "
          f"(rule: >= 6)")
    print(f"* cells where KNN is the best single: {best5}/{cells} "
          f"(rule: >= 4)")
    print(f"* cells where `u` beats KNN by > +0.01: "
          f"{', '.join(violations) if violations else 'none'} (rule: none)")

    ok6, wins6, rows6 = h6_verdict(data, args.lam)
    print(f"\n## H6 (`u` adds on top of the best baseline): "
          f"{'PASS' if ok6 else 'FAIL'}\n")
    print(f"* cells with CI(`B+H+u - B+H`) above 0: {wins6}/{cells} "
          f"(rule: >= 4)")
    print("\n| backbone | split | B | B+H+u - B+H |")
    print("|---|---|---|---|")
    for tag, split, best, record in rows6:
        print(f"| {tag} | {split} | {best} | {record['mean']:+.4f} "
              f"[{record['lo']:+.4f}; {record['hi']:+.4f}] |")

    print("\n## H7 (exploratory): sign of `u - H`\n")
    print("| backbone | CIFAR-100 (near) | SVHN (far) |")
    print("|---|---|---|")
    for tag, near, far in h7_report(data, args.lam):
        print(f"| {tag} | {near:+.4f} | {far:+.4f} |")


if __name__ == "__main__":
    main()
