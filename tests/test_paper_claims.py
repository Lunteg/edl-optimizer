"""Guard: every number in ``docs/article2_v2_ru.md`` still matches the artefacts.

``experiments/check_paper_claims.py`` re-derives each table of the rewritten
Article 2 from ``experiments/paper2_tables.json`` and the four
``experiments/pilot5_textures_*.json`` files and compares it cell by cell; this
test only runs it.  An edit of the manuscript that drifts from the code fails
the suite instead of being caught by eye.

The test is skipped when the artefacts are absent, because they come from a run
that needs the pretrained checkpoints.
"""

import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

import check_paper_claims  # noqa: E402

ARTIFACTS = [
    os.path.join(REPO_ROOT, "experiments", "paper2_tables.json"),
    os.path.join(REPO_ROOT, "docs", "article2_v2_ru.md"),
] + [
    os.path.join(REPO_ROOT, "experiments", f"pilot5_textures_{tag}.json")
    for tag in check_paper_claims.BACKBONES
]


@pytest.mark.skipif(
    not all(os.path.exists(path) for path in ARTIFACTS),
    reason="Article 2 artefacts are not in this checkout",
)
def test_article_matches_artifacts():
    """``check_paper_claims.main()`` returns 0 when no cell has drifted."""
    assert check_paper_claims.main([]) == 0
