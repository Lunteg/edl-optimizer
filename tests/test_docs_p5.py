"""Guard: every Pilot 5 number quoted in the docs still matches the JSON.

``experiments/check_docs_p5.py`` is the single place where that audit lives (it
walks the tables of ``docs/pilot_notes.md`` §1–3 and §6–7 and the two fenced
blocks of ``README.md``); this test only runs it.  A documentation edit that
drifts from ``experiments/pilot5_results.json`` or from the four
``experiments/pilot5_textures_*.json`` files therefore fails the suite instead
of being caught by eye in a review.

The test is skipped when the Textures artefacts are absent, because they are
produced by a run that needs the pretrained checkpoints.
"""

import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))

import check_docs_p5  # noqa: E402

ARTIFACTS = [
    os.path.join(REPO_ROOT, "experiments",
                 f"pilot5_textures_{tag}.json")
    for tag in check_docs_p5.TAGS
]


@pytest.mark.skipif(
    not all(os.path.exists(path) for path in ARTIFACTS),
    reason="Textures extension artefacts are not in this checkout",
)
def test_docs_match_pilot5_json():
    """``check_docs_p5.main()`` returns 0 when no quoted cell has drifted."""
    assert check_docs_p5.main() == 0
