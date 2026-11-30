"""Artifact test: ``experiments/paper2_tables.json`` vs the score dumps.

The Article 2 tables come from two files -- the per-sample dumps of
``run_tuf.py --save-scores`` and the JSON that ``report_paper2.py`` derives from
them.  This test recomputes the cheap cells (pooled AUROC, bin volumes, the
point estimate of every stratified AUROC and every Spearman rho) straight from
the dumps, so a hand-edit of the JSON, a stale dump or a changed binning rule
fails here instead of in the manuscript.
"""

import glob
import json
import os
import sys

import pytest
from scipy.stats import spearmanr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

from report_paper2 import (  # noqa: E402
    BACKBONES,
    T6_SCORES,
    augment,
    bin_ranges,
    in_bin,
    load_dumps,
)
from run_tuf import auroc  # noqa: E402

DUMPS = sorted(glob.glob(os.path.join(REPO_ROOT, "data",
                                      "paper2_scores_*.npz")))
TABLES = os.path.join(REPO_ROOT, "experiments", "paper2_tables.json")
pytestmark = pytest.mark.skipif(
    not DUMPS or not os.path.exists(TABLES),
    reason="run `run_tuf.py --save-scores` then `report_paper2.py --json`")


@pytest.fixture(scope="module")
def loaded():
    """Return ``(tables, dumps)`` once per module."""
    with open(TABLES, encoding="utf-8") as handle:
        tables = json.load(handle)
    return tables, load_dumps(DUMPS, tables["lam"])


def test_every_backbone_is_tabulated(loaded):
    """All four backbones of the pilot must be in the artefact."""
    tables, dumps = loaded
    assert set(tables["backbones"]) == set(BACKBONES) == set(dumps)


def test_pooled_auroc_matches_dumps(loaded):
    """Full-pool AUROC recomputed from raw scores equals the stored value."""
    tables, dumps = loaded
    for tag in BACKBONES:
        scores = augment(dumps[tag]["raw"], float(tables["lam"]))
        for split, cells in tables["backbones"][tag]["pooled"].items():
            for name, want in cells.items():
                got = auroc(scores["ID"][name], scores[split][name])
                assert got == pytest.approx(want, abs=1e-9), (tag, split, name)


def test_stratified_volumes_and_auroc(loaded):
    """Bin volumes partition each split and the point AUROCs recompute."""
    tables, dumps = loaded
    for tag in BACKBONES:
        scores = augment(dumps[tag]["raw"], float(tables["lam"]))
        assert "conf" in dumps[tag]["raw"]["ID"]
        conf = dumps[tag]["raw"]["ID"]["conf"]
        for split, rows in tables["backbones"][tag]["t6"].items():
            spans = bin_ranges([row["lo"] for row in rows])
            assert len(rows) == len(spans) == 3
            id_total = ood_total = 0
            for row, (lo, hi, last) in zip(rows, spans):
                take_id = in_bin(conf, lo, hi, last)
                take_ood = in_bin(dumps[tag]["raw"][split]["conf"], lo, hi, last)
                assert row["n_id"] == int(take_id.sum())
                assert row["n_ood"] == int(take_ood.sum())
                id_total += row["n_id"]
                ood_total += row["n_ood"]
                for score in T6_SCORES:
                    cell = row[score]
                    if cell["auroc"] is None:
                        continue
                    got = auroc(scores["ID"][score][take_id],
                                scores[split][score][take_ood])
                    assert got == pytest.approx(cell["auroc"], abs=1e-9)
                    assert cell["lo"] <= cell["auroc"] <= cell["hi"]
            assert id_total == len(conf)
            assert ood_total == len(dumps[tag]["raw"][split]["conf"])


def test_spearman_tables(loaded):
    """T8/T9 rhos recompute from the raw signals of the same rows."""
    tables, dumps = loaded
    for tag in BACKBONES:
        raw = dumps[tag]["raw"]
        for split, cells in tables["backbones"][tag]["t8"].items():
            for pair, want in cells.items():
                left, right = pair.split("~")
                got = spearmanr(raw[split][left], raw[split][right]).statistic
                assert got == pytest.approx(want, abs=1e-9), (tag, split, pair)
        for split, rows in tables["backbones"][tag]["t9"].items():
            spans = bin_ranges([row["lo"] for row in rows])
            for row, (lo, hi, last) in zip(rows, spans):
                take = in_bin(raw[split]["conf"], lo, hi, last)
                assert row["n"] == int(take.sum())
                for pair in ("D~H", "D~u", "H~u"):
                    left, right = pair.split("~")
                    want = row[pair]
                    if want is None:
                        continue
                    got = spearmanr(raw[split][left][take],
                                    raw[split][right][take]).statistic
                    assert got == pytest.approx(want, abs=1e-9)
