"""Guard: tables 14–16 of Article 2 follow their artifacts.

Three blocks were added after submission: the stability matrix of the exact
solver (``experiments/run_stability.py`` → table 14), the weight sweep of ``u``
(``experiments/run_fusion_probe.py`` → table 15) and the equal-weight hybrid of
the fusion with kNN (same script, ``hybrid`` block → table 16).
``check_paper_claims.py`` audits tables 1–13 only, so the new tables are gated
here:

* both scripts must pass their own ``--check``, which encodes the claims the
  manuscript makes about them (the corpus mean does not move, the detector does
  not move, the sweep re-derives ``headroom_results.json`` at ``w = 0`` and
  ``w = 1``, and the hybrid bootstrap re-derives with the stored seed);
* every number printed in the three markdown tables must equal the artifact,
  after the decimal comma of the manuscript is turned back into a point;
* the artifacts must keep the schema the text relies on (4 backbones x 2
  ``lambda`` x 2 pools, six noise levels; 12 hybrid cells with both intervals).
"""

import json
import os
import re
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RU_MD = os.path.join(REPO_ROOT, "docs", "article2_v2_ru.md")
STABILITY = os.path.join(REPO_ROOT, "experiments", "stability_results.json")
FUSION = os.path.join(REPO_ROOT, "experiments", "fusion_probe_results.json")
SCRIPTS = os.path.join(REPO_ROOT, "experiments")

pytestmark = pytest.mark.skipif(
    not os.path.exists(STABILITY) or not os.path.exists(FUSION),
    reason="run `python experiments/run_stability.py` and "
           "`python experiments/run_fusion_probe.py`")


@pytest.fixture(scope="module")
def stability():
    """Parsed ``stability_results.json``."""
    with open(STABILITY, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def fusion():
    """Parsed ``fusion_probe_results.json``."""
    with open(FUSION, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def manuscript():
    """Lines of the Russian manuscript."""
    with open(RU_MD, encoding="utf-8") as handle:
        return handle.read().splitlines()


def table_rows(lines, caption):
    """Rows of the markdown table that follows a ``**Table N.**`` caption."""
    start = next(index for index, line in enumerate(lines)
                 if line.startswith(caption))
    rows, index = [], start + 1
    while index < len(lines) and not lines[index].startswith("|"):
        index += 1
    while index < len(lines) and lines[index].startswith("|"):
        cells = [cell.strip() for cell in lines[index].strip("|").split("|")]
        if not all(set(cell) <= set("-: ") for cell in cells):
            rows.append(cells)
        index += 1
    return rows[1:]


def number(text):
    """First decimal number of a cell, with the manuscript's comma."""
    cleaned = text.replace("−", "-").replace(" ", "")
    match = re.search(r"[-+]?\d+[.,]?\d*", cleaned)
    assert match, "no number in %r" % text
    return float(match.group(0).replace(",", "."))


def run_check(script):
    """Run ``<script> --check`` in a subprocess and return its output."""
    result = subprocess.run([sys.executable, os.path.join(SCRIPTS, script),
                             "--check"], capture_output=True, text=True,
                            timeout=600, cwd=REPO_ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_stability_check_passes():
    """The stability claims of §5.9 hold on the committed artifact."""
    assert "check passed" in run_check("run_stability.py")


def test_fusion_check_passes():
    """The sweep still re-derives the committed headroom artifact."""
    assert "check passed" in run_check("run_fusion_probe.py")


def test_stability_schema(stability):
    """Four backbones x two lambdas x two pools x six noise levels."""
    assert stability["configs"], "no configuration was measured"
    assert len({config["tag"] for config in stability["configs"]}) == 4
    assert len({config["lam"] for config in stability["configs"]}) == 2
    for config in stability["configs"]:
        assert set(config["pools"]) == {"ID", "SVHN"}
        for cell in config["pools"].values():
            assert len(cell["rows"]) == len(stability["sigmas"])
    assert len(stability["sigmas"]) == 6


def test_stability_table_matches_artifact(stability, manuscript):
    """Every number of table 14 is the artifact's."""
    rows = table_rows(manuscript, "**Таблица 14.**")
    assert len(rows) == len(stability["configs"])
    indexed = {(config["tag"], config["lam"]): config
               for config in stability["configs"]}
    for row in rows:
        tag, lam = re.match(r"`([^`]+)`\s*/\s*λ\s*=\s*([\d.,]+)",
                            row[0]).groups()
        config = indexed[(tag, float(lam.replace(",", ".")))]
        ident = config["pools"]["ID"]
        assert number(row[2]) == pytest.approx(ident["mean_p"], abs=5e-4), tag
        assert number(row[3]) == pytest.approx(
            100.0 * ident["frac_zero"], abs=0.6), tag
        for column, label, at_last in ((4, "ID", False), (5, "SVHN", False),
                                       (4, "ID", True), (5, "SVHN", True)):
            cells = [cell.strip() for cell in row[column].split("/")]
            published = number(cells[-1 if at_last else 0])
            sigma = 0.1 if at_last else 0.01
            measured = 100.0 * next(
                item["flip_rate"] for item in config["pools"][label]["rows"]
                if abs(item["sigma"] - sigma) < 1e-9)
            assert published == pytest.approx(measured, abs=0.06), \
                "%s %s sigma=%s" % (tag, label, sigma)
        for column, key in ((7, "rel_ds"), (6, "rel_dp")):
            printed = number(row[column])
            measured = next(item[key] for item in ident["rows"]
                            if abs(item["sigma"] - 0.1) < 1e-9)
            expected = 1.0 + measured if measured > 1.0 else 100.0 * measured
            assert printed == pytest.approx(expected, abs=0.06), (tag, key)
        printed = number(row[8])
        measured = next(item["d_auroc"] for item in config["auroc_u"]["rows"]
                        if abs(item["sigma"] - 0.1) < 1e-9)
        assert printed == pytest.approx(measured, abs=5e-5), tag



def weight_of(label):
    """Weight written in the first cell of a sweep row, ``None`` for kNN."""
    match = re.match(r"\s*([\d.,]+)", label)
    return None if match is None else float(match.group(1).replace(",", "."))


def test_fusion_table_matches_artifact(fusion, manuscript):
    """Table 15 is the artifact, and the two claims about its shape hold."""
    rows = table_rows(manuscript, "**Таблица 15.**")
    assert len(rows) == 6
    variants = fusion["summary"]
    sweep = []
    for row in rows:
        weight = weight_of(row[0])
        entry = variants["KNN" if weight is None else "D+H+%.2fu" % weight]
        assert number(row[1]) == pytest.approx(entry["auroc_mean"], abs=5e-5)
        assert number(row[2]) == pytest.approx(entry["fpr95_mean"], abs=5e-5)
        if weight is not None:
            sweep.append((weight, entry["auroc_mean"], entry["fpr95_mean"]))
    # The tail degrades monotonically in w: the FPR@95 deficit is the price of u.
    assert all(right[2] > left[2] for left, right in zip(sweep, sweep[1:]))
    # The AUROC maximum is interior, and the equal weight sits on its plateau.
    best = max(sweep, key=lambda item: item[1])
    assert best[0] == pytest.approx(0.5)
    assert abs(best[1] - sweep[-1][1]) == pytest.approx(0.0017, abs=5e-5)
    assert sweep[-1][2] - best[2] == pytest.approx(0.034, abs=5e-5)


def test_manuscript_quotes_the_sweep(manuscript):
    """The numbers the text draws from table 15 are the table's numbers."""
    text = "\n".join(manuscript)
    for token in ("0,0017", "0,034", "0,4156", "0,4713", "0,8967"):
        assert token in text, token


def interval(text):
    """The two bounds of a ``[+a; +b]`` cell, with the manuscript's comma."""
    inside = text[text.index("[") + 1:text.index("]")]
    return [number(part) for part in inside.split(";")]


def test_hybrid_table_matches_artifact(fusion, manuscript):
    """Table 16 is the artifact's hybrid block, cell by cell."""
    rows = table_rows(manuscript, "**Таблица 16.**")
    hybrid = fusion["hybrid"]
    assert len(rows) == len(hybrid["cells"]) == 12
    for row, cell in zip(rows, hybrid["cells"]):
        tag, split = [part.strip() for part in row[0].split("/")]
        assert tag == "`%s`" % cell["tag"] and split == cell["split"], row[0]
        assert number(row[1]) == pytest.approx(cell["auroc"], abs=5e-5)
        assert number(row[2]) == pytest.approx(cell["auroc_knn"], abs=5e-5)
        assert number(row[3]) == pytest.approx(cell["d_auroc"], abs=5e-5)
        assert interval(row[3]) == pytest.approx(
            [cell["d_auroc_lo"], cell["d_auroc_hi"]], abs=5e-5)
        assert number(row[4]) == pytest.approx(cell["fpr95"], abs=5e-5)
        assert number(row[5]) == pytest.approx(cell["fpr95_knn"], abs=5e-5)
        assert number(row[6]) == pytest.approx(cell["d_fpr95"], abs=5e-5)
        assert interval(row[6]) == pytest.approx(
            [cell["d_fpr95_lo"], cell["d_fpr95_hi"]], abs=5e-5)
    # The sign convention is the caption's: a positive delta favours the hybrid.
    for cell in hybrid["cells"]:
        assert cell["d_auroc"] == pytest.approx(
            cell["auroc"] - cell["auroc_knn"], abs=1e-12)
        assert cell["d_fpr95"] == pytest.approx(
            cell["fpr95_knn"] - cell["fpr95"], abs=1e-12)
    # The counts and the means are the ones §5.11 quotes.
    summary = hybrid["summary"]
    assert summary["auroc_positive"] == 9
    assert summary["auroc_negative"] == 2
    assert summary["fpr95_positive"] == 3
    assert summary["fpr95_negative"] == 2
    assert summary["d_auroc_mean"] == pytest.approx(0.0119, abs=5e-5)
    assert summary["d_fpr95_mean"] == pytest.approx(0.0190, abs=5e-5)


def test_manuscript_quotes_the_hybrid(manuscript):
    """The numbers the text draws from table 16 are the table's numbers."""
    text = "\n".join(manuscript)
    for token in ("0,9106", "0,8987", "+0,0119", "0,1110", "0,9088", "9 ячейках"):
        assert token in text, token
    # The hybrid section exists and the abstract points at it.
    assert "### 5.11." in text
    assert "(§5.11)" in text
