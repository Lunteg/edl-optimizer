"""
Audit the numbers of ``docs/article2_v2_ru.md`` against the artefacts
====================================================================
Every table of the rewritten article is generated from two JSON files:

* ``experiments/paper2_tables.json`` -- stratified AUROC, Spearman tables,
  the KDE sweep, FPR@95 and the mean signal values, all derived from the
  per-sample dumps of ``run_tuf.py --save-scores``;
* ``experiments/pilot5_textures_<tag>.json`` -- seed-mean AUROC and the
  paired-bootstrap deltas of the four backbones on the three OOD sets.

This script re-derives each table row from those files and compares it with the
markdown cell by cell, with a half-ulp tolerance on the printed precision (the
same rule as ``check_docs_p5.py``).  A table whose caption disappeared counts as
a failure, so deleting a table cannot silently remove it from the audit.

Usage
-----
    python experiments/check_paper_claims.py
    python experiments/check_paper_claims.py --article docs/article2_v2_ru.md
"""

import argparse
import glob
import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTICLE = os.path.join(REPO_ROOT, "docs", "article2_v2_ru.md")
TABLES = os.path.join(REPO_ROOT, "experiments", "paper2_tables.json")
PILOT = os.path.join(REPO_ROOT, "experiments", "pilot5_textures_*.json")

BACKBONES = ("cnn64-ce-s42", "cnn64-ce-s43", "cnn64-edl", "resnet18-ce")
PRIMARY = "resnet18-ce"
SPLITS = ("SVHN", "CIFAR-100", "Textures")
SINGLES_RU = ("MSP", "Energy", "`H`", "`D`", "`u`", "KNN", "ReAct", "ASH",
              "RMD")
SINGLE_KEYS = ("MSP", "Energy", "H", "D", "u", "KNN", "ReAct", "ASH", "RMD")
FUSIONS_RU = ("`D`", "`D+H`", "`D+u`", "`D+H+u` (TUF)", "`gated`")
FUSION_KEYS = ("D", "D+H", "D+u", "D+H+u", "gated")
T6_KEYS = ("D+H+u", "u", "D")

NUMBER = re.compile(r"[-−+]?\d+(?:[.,]\d+)?")


def load() -> tuple:
    """Return ``(tables, pilot)``: the Article 2 JSON and the Pilot 5 files."""
    if not os.path.exists(TABLES):
        raise SystemExit("missing experiments/paper2_tables.json: run "
                         "`report_paper2.py --json experiments/paper2_tables.json`")
    with open(TABLES, encoding="utf-8") as handle:
        tables = json.load(handle)
    pilot = {}
    paths = sorted(glob.glob(PILOT))
    if not paths:
        raise SystemExit("missing experiments/pilot5_textures_*.json")
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            pilot.update(json.load(handle))
    return tables, pilot


def split_row(line: str) -> list:
    """Cells of one markdown table row."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def is_separator(line: str) -> bool:
    """True for the ``|---|---|`` line under a header."""
    body = line.replace("|", "").replace(" ", "")
    return bool(body) and set(body) <= set("-:")


def parse_tables(text: str) -> list:
    """Return ``[(caption, header, rows)]`` for every markdown table."""
    lines = text.splitlines()
    found, index = [], 0
    while index < len(lines):
        header = lines[index]
        if header.startswith("|") and index + 1 < len(lines) \
                and is_separator(lines[index + 1]):
            caption = ""
            for back in range(index - 1, max(index - 6, -1), -1):
                if lines[back].startswith("**Таблица"):
                    caption = lines[back]
                    break
            rows, cursor = [], index + 2
            while cursor < len(lines) and lines[cursor].startswith("|"):
                rows.append(split_row(lines[cursor]))
                cursor += 1
            found.append((caption, split_row(header), rows))
            index = cursor
        else:
            index += 1
    return found


def numbers(cells) -> list:
    """All numeric tokens of ``cells`` as ``(value, decimals)``, in order."""
    out = []
    for cell in cells:
        for token in NUMBER.findall(cell):
            text = token.replace("−", "-").replace(",", ".")
            decimals = len(text.split(".")[1]) if "." in text else 0
            out.append((float(text), decimals))
    return out


def label(text: str) -> str:
    """Normalise a label cell (backticks and spacing are cosmetic)."""
    return " ".join(text.replace("`", "").split())


def bin_label(lo: float, hi: float, last: bool) -> str:
    """``[0,0; 0,6)`` with a Russian decimal comma."""
    left = f"{lo:.1f}".replace(".", ",")
    right = f"{hi:.1f}".replace(".", ",")
    return f"[{left}; {right}{']' if last else ')'}"



def spec_backbones(tables, pilot) -> list:
    """Таблица 2: accuracy and solver diagnostics per checkpoint."""
    rows = []
    for tag in BACKBONES:
        record = pilot[tag]
        diag = record["lams"]["0.1"]["diag"]
        head = "EDL" if record["objective"] == "edl" else "CE"
        rows.append(((tag, head),
                     [record["acc"], diag["mean_p_star"], diag["mean_S_id"],
                      diag["headroom"]]))
    return rows


def spec_signals(tables, pilot) -> list:
    """Таблица 2б: mean signal values, ResNet-18 with cnn64 in brackets."""
    rows = []
    for name, key in zip(("ID (CIFAR-10)", "SVHN", "CIFAR-100", "Textures"),
                         ("ID",) + SPLITS):
        main = tables["backbones"][PRIMARY]["means"][key]
        weak = tables["backbones"]["cnn64-ce-s42"]["means"][key]
        rows.append(((name,), [main["D"], weak["D"], main["H"], weak["H"],
                               main["u"], weak["u"], main["conf"],
                               weak["conf"]]))
    return rows


def spec_auroc(tables, pilot, split: str) -> list:
    """Таблица 3a–3c: seed-mean AUROC of every single score."""
    return [((text,), [pilot[tag]["lams"]["0.1"]["splits"][split]["auroc"][key]
                       for tag in BACKBONES])
            for text, key in zip(SINGLES_RU, SINGLE_KEYS)]


def spec_fusions(tables, pilot, split: str) -> list:
    """Таблица 4a–4c: seed-mean AUROC of the aggregations."""
    return [((text,), [pilot[tag]["lams"]["0.1"]["splits"][split]["auroc"][key]
                       for tag in BACKBONES])
            for text, key in zip(FUSIONS_RU, FUSION_KEYS)]


def spec_ablation(tables, pilot) -> list:
    """Таблица 5: ΔAUROC = D+H+u − D+H with its interval."""
    rows = []
    for split in SPLITS:
        values = []
        for tag in BACKBONES:
            cell = pilot[tag]["lams"]["0.1"]["splits"][split]["delta"][
                "D+H+u - D+H"]
            values += [cell["mean"], cell["lo"], cell["hi"]]
        rows.append(((split,), values))
    return rows


def spec_tuf_vs_best(tables, pilot) -> list:
    """Таблица 6: TUF against the best single score of the same cell."""
    rows = []
    for tag in BACKBONES:
        for split in SPLITS:
            record = pilot[tag]["lams"]["0.1"]["splits"][split]
            best = record["best_single_all"]
            delta = record["delta"][f"D+H+u - {best}"]
            rows.append(((tag, split),
                         [record["auroc"]["D+H+u"], record["auroc"][best],
                          delta["mean"], delta["lo"], delta["hi"]]))
    return rows


def spec_stratified(tables, pilot) -> list:
    """Таблица 7: AUROC inside confidence bins with its bootstrap interval."""
    rows = []
    for split in SPLITS:
        for cell in tables["backbones"][PRIMARY]["t6"][split]:
            values = []
            for key in T6_KEYS:
                values += [cell[key]["auroc"], cell[key]["lo"], cell[key]["hi"]]
            values += [cell["n_id"], cell["n_ood"]]
            rows.append(((split, bin_label(cell["lo"], cell["hi"],
                                           cell["last"])), values))
    return rows


def spec_spearman(tables, pilot) -> list:
    """Таблица 8: Spearman correlations on the full pools."""
    rows = []
    order = (PRIMARY,) + tuple(tag for tag in BACKBONES if tag != PRIMARY)
    for tag in order:
        for split in ("ID",) + SPLITS:
            cell = tables["backbones"][tag]["t8"][split]
            rows.append(((tag, split),
                         [cell["D~H"], cell["D~u"], cell["H~u"]]))
    return rows


def spec_spearman_strata(tables, pilot) -> list:
    """Таблица 9: Spearman correlations inside confidence bins (ResNet-18)."""
    rows = []
    for split in SPLITS:
        for cell in tables["backbones"][PRIMARY]["t9"][split]:
            rows.append(((split, bin_label(cell["lo"], cell["hi"],
                                           cell["last"])),
                         [cell["D~H"], cell["D~u"], cell["H~u"], cell["n"]]))
    return rows


def spec_kde(tables, pilot) -> list:
    """Таблица 10: the KDE sweep and the manuscript's own protocol."""
    kde = tables["backbones"][PRIMARY]["kde"]
    dim = kde["dim"]
    rows = []
    for row in kde["rows"]:
        if row["label"] == "Scott":
            text = f"{dim} измерений, правило Скотта (h = {row['h']:.4f})"
        else:
            text = f"{dim} измерений, h = {row['h']:g}"
        rows.append(((text.replace(".", ","),),
                     [row["rho"].get(split) for split in ("ID",) + SPLITS]))
    if kde["pca"]:
        block = kde["pca"]
        text = (f"PCA до {block['dim']} компонент, правило Сильвермана "
                f"(h = {block['h']:.4f})").replace(".", ",")
        rows.append(((text,), [block["rho"].get(split)
                               for split in ("ID",) + SPLITS]))
    return rows


def spec_fpr95(tables, pilot) -> list:
    """Таблица 11: FPR at TPR = 95 %, ResNet-18."""
    names = (("MSP", "MSP"), ("Energy", "Energy"), ("`D`", "D"), ("`u`", "u"),
             ("KNN", "KNN"), ("`D+H`", "D+H"), ("`D+H+u` (TUF)", "D+H+u"))
    return [((text,), [tables["backbones"][PRIMARY]["fpr95"][split][key]
                       for split in SPLITS]) for text, key in names]



CAPTION = re.compile(r"\*\*Таблица\s+([0-9]+[абвa-c]?)\.\*\*")


def caption_key(caption: str) -> str:
    """``**Таблица 3a.** ...`` -> ``3a`` (empty when not a caption)."""
    match = CAPTION.search(caption)
    return match.group(1) if match else ""


def specs(tables, pilot) -> list:
    """Every table of the article as ``(name, [(labels, values)])``."""
    return [
        ("2", spec_backbones(tables, pilot)),
        ("2б", spec_signals(tables, pilot)),
        ("3a", spec_auroc(tables, pilot, "SVHN")),
        ("3b", spec_auroc(tables, pilot, "CIFAR-100")),
        ("3c", spec_auroc(tables, pilot, "Textures")),
        ("4a", spec_fusions(tables, pilot, "SVHN")),
        ("4b", spec_fusions(tables, pilot, "CIFAR-100")),
        ("4c", spec_fusions(tables, pilot, "Textures")),
        ("5", spec_ablation(tables, pilot)),
        ("6", spec_tuf_vs_best(tables, pilot)),
        ("7", spec_stratified(tables, pilot)),
        ("8", spec_spearman(tables, pilot)),
        ("9", spec_spearman_strata(tables, pilot)),
        ("10", spec_kde(tables, pilot)),
        ("11", spec_fpr95(tables, pilot)),
    ]


def compare(name: str, expected: list, rows: list) -> tuple:
    """Cell-by-cell comparison of one table; half-ulp tolerance per number."""
    if len(rows) != len(expected):
        return [f"Таблица {name}: {len(rows)} rows in the article, "
                f"{len(expected)} expected"], 0
    problems, checked = [], 0
    for (labels, values), row in zip(expected, rows):
        want = [label(text) for text in labels]
        got_labels = [label(cell) for cell in row[:len(want)]]
        if got_labels != want:
            problems.append(f"Таблица {name}: row {got_labels} != {want}")
            continue
        got = numbers(row[len(want):])
        if len(got) != len(values):
            problems.append(f"Таблица {name} {want}: {len(got)} numbers, "
                            f"expected {len(values)}")
            continue
        for (value, decimals), target in zip(got, values):
            if target is None:
                problems.append(f"Таблица {name} {want}: unexpected dash")
                continue
            if abs(value - target) > 0.5 * 10 ** (-decimals) + 1e-9:
                problems.append(f"Таблица {name} {want}: printed {value:g}, "
                                f"artefact {target:.6g} ({decimals} dp)")
            else:
                checked += 1
    return problems, checked


def main(argv=None):
    """Compare the article with the artefacts and report every mismatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--article", default=ARTICLE)
    args = parser.parse_args(argv)

    tables, pilot = load()
    with open(args.article, encoding="utf-8") as handle:
        text = handle.read()
    index = {}
    for caption, _header, rows in parse_tables(text):
        key = caption_key(caption)
        if key:
            index.setdefault(key, []).append((caption, rows))

    expected_all = specs(tables, pilot)
    problems, checked, total = [], 0, 0
    for name, expected in expected_all:
        total += sum(len(values) for _, values in expected)
        found = index.get(name)
        if not found:
            problems.append(f"Таблица {name}: caption not found")
            continue
        if len(found) > 1:
            problems.append(f"Таблица {name}: defined {len(found)} times")
        _caption, rows = found[0]
        new, done = compare(name, expected, rows)
        problems += new
        checked += done

    print(f"checked {checked}/{total} numbers in {len(expected_all)} tables of "
          f"{os.path.basename(args.article)}")
    for problem in problems:
        print(f"  {problem}")
    if problems:
        print(f"{len(problems)} problem(s)")
        return 1
    print("no problems: every table matches experiments/paper2_tables.json "
          "and experiments/pilot5_textures_*.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
