"""Check that every Pilot 5 number quoted in the docs matches the JSON.

Scope (printed per section, so the count is never ambiguous):

* ``docs/pilot_notes.md`` §1 (AUROC singles) and §2 (AUROC fusions) —
  8 cells per row, the pre-registered (backbone x SVHN/CIFAR-100) grid;
* ``docs/pilot_notes.md`` §3 (deltas) — the label carries the split;
* ``docs/pilot_notes.md`` §6 (Textures AUROC) and §7 (Textures deltas) —
  4 cells per row, the descriptive extension;
* ``README.md``: the fenced ``AUROC, lam = 0.1`` block (8 cells) and the
  ``AUROC on Textures`` block (4 cells).

The script only reads files; a mismatch is reported with the section and the
printed cell so it can be fixed by hand.  Exit code 1 means the docs drifted.

Usage
-----
    python experiments/check_docs_p5.py
"""

import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = ("cnn64-ce-s42", "cnn64-ce-s43", "cnn64-edl", "resnet18-ce")
SPLIT_OLD = ("SVHN", "CIFAR-100")
HEADING = re.compile(r"^#{2,3} ", re.M)


def load():
    """Frozen Pilot 5 artefact plus the four Textures extension files."""
    with open(os.path.join(REPO_ROOT, "experiments", "pilot5_results.json"),
              encoding="utf-8") as handle:
        old = json.load(handle)
    new = {}
    for tag in TAGS:
        path = os.path.join(REPO_ROOT, "experiments",
                            f"pilot5_textures_{tag}.json")
        with open(path, encoding="utf-8") as handle:
            new.update(json.load(handle))
    return old, new


def section(text: str, heading: str) -> str:
    """The lines of one ``### heading`` block, up to the next heading."""
    start = text.index(heading)
    match = HEADING.search(text, start + len(heading))
    return text[start:match.start() if match else len(text)]


def rows(block: str):
    """Yield the cell lists of the table rows inside ``block``."""
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) > 1:
            yield cells


def score_key(label: str) -> str:
    """``u (proposed)`` -> ``u``; ``KNN (k=10)`` -> ``KNN``."""
    return label.split(" (")[0]


def readme_key(token: str) -> str:
    """``kNN(k=10)`` -> ``KNN``; ``D+H+u`` unchanged."""
    return re.split(r"[ (]", token)[0].replace("kNN", "KNN")


def quoted(cells) -> str:
    """The backticked label of a row, e.g. ``u`` in ``| `u` (proposed) |``."""
    match = re.search(r"`([^`]+)`", cells[0])
    return match.group(1) if match else None


def delta_key(label: str) -> str:
    """``KNN+H+u - (KNN+H)`` -> ``KNN+H+u - KNN+H`` (the JSON key)."""
    return label.replace("(", "").replace(")", "")


def decimals(cell: str) -> int:
    """Decimals printed in ``cell`` (3 for AUROC, 4 for deltas)."""
    match = re.search(r"\d\.(\d+)", cell)
    return len(match.group(1)) if match else 0


def close(cell: str, value: float) -> bool:
    """Does the printed number agree with ``value`` at its own precision?

    The tolerance is half a unit in the last printed place, so a TIED value
    rounded "half up" by hand and "half to even" by Python both pass, while a
    genuine transcription error (>= 1 ulp) is still reported.
    """
    digits = decimals(cell)
    try:
        printed = float(cell.replace("−", "-").lstrip("+"))
    except ValueError:
        return False
    return abs(printed - value) <= 0.5 * 10 ** -digits + 1e-9


def check_auroc(block, split_of, get, problems) -> int:
    """Compare every AUROC cell of a 4- or 8-column table."""
    checked = 0
    for cells in rows(block):
        label = quoted(cells)
        if label is None:
            continue          # header or a marker row such as ``**singles**``
        name = score_key(label)
        values = cells[1:len(split_of) + 1]
        if len(values) != len(split_of):
            problems.append(("auroc", name, "cell count", len(values)))
            continue
        for index, cell in enumerate(values):
            split = split_of[index]
            if split is None:
                continue
            want = get(TAGS[index % 4], split, name)
            checked += 1
            if want is None:
                problems.append(("auroc", name, split, "missing in JSON"))
            elif not close(cell.strip("*"), want):
                problems.append(("auroc", name, split, cell, f"{want:.3f}"))
    return checked


def check_deltas(block, split_of, get, problems) -> int:
    """Compare delta cells printed as ``+0.0123 [+0.0100; +0.0140]``."""
    checked = 0
    for cells in rows(block):
        raw = quoted(cells)
        if raw is None:
            continue
        tail = cells[0].split("`")[-1].strip(" ,")
        if tail in SPLIT_OLD:
            key, values, splits = delta_key(raw), cells[1:5], [tail] * 4
        else:
            key, values, splits = delta_key(raw), cells[1:5], split_of
        if len(values) != len(splits):
            problems.append(("delta", key, "cell count", len(values)))
            continue
        for index, cell in enumerate(values):
            if splits[index] is None:
                continue
            record = get(TAGS[index % 4], splits[index], key)
            checked += 1
            if record is None:
                problems.append(("delta", key, splits[index], "missing"))
                continue
            numbers = re.findall(r"[+-]?\d\.\d+", cell.replace("−", "-"))
            if len(numbers) not in (1, 3):
                problems.append(("delta", key, splits[index], cell))
                continue
            want = [record["mean"], record["lo"], record["hi"]]
            for got, value in zip(numbers, want):
                if not close(got, value):
                    problems.append(("delta", key, splits[index], cell,
                                     f"{value:+.4f}"))
                    break
    return checked


def check_readme(block, split_of, get, problems) -> int:
    """Compare a whitespace-aligned fenced block from ``README.md``."""
    checked = 0
    lines = [line for line in block.splitlines() if line.strip()]
    for line in lines[2:]:                 # skip the title and the header
        parts = line.split()
        name = readme_key(parts[0])
        for index, cell in enumerate(parts[1:]):
            if index >= len(split_of) or split_of[index] is None:
                continue
            want = get(TAGS[index % 4], split_of[index], name)
            checked += 1
            if want is None:
                problems.append(("readme", name, split_of[index], "missing"))
            elif not close(cell, want):
                problems.append(("readme", name, split_of[index], cell,
                                 f"{want:.3f}"))
    return checked


def main() -> int:
    """Run every section check and print a per-section tally."""
    old, new = load()

    def get_old(tag, split, name):
        return old[tag]["lams"]["0.1"]["splits"][split]["auroc"].get(name)

    def delta_old(tag, split, key):
        return old[tag]["lams"]["0.1"]["splits"][split]["delta"].get(key)

    def get_new(tag, split, name):
        return new[tag]["lams"]["0.1"]["splits"][split]["auroc"].get(name)

    def delta_new(tag, split, key):
        return new[tag]["lams"]["0.1"]["splits"][split]["delta"].get(key)

    notes = open(os.path.join(REPO_ROOT, "docs", "pilot_notes.md"),
                 encoding="utf-8").read()
    readme = open(os.path.join(REPO_ROOT, "README.md"),
                  encoding="utf-8").read()

    eight = ["SVHN"] * 4 + ["CIFAR-100"] * 4
    four = ["Textures"] * 4
    head_main = "AUROC, lam = 0.1"
    head_tex = "AUROC on Textures (extension), lam = 0.1"

    plan = [
        ("pilot_notes §1 singles", check_auroc,
         section(notes, "### 1. AUROC, singles"), eight, get_old),
        ("pilot_notes §2 fusions", check_auroc,
         section(notes, "### 2. AUROC, fusions"), eight, get_old),
        ("pilot_notes §3 deltas", check_deltas,
         section(notes, "### 3. The deltas"), [None] * 4, delta_old),
        ("pilot_notes §6 Textures", check_auroc,
         section(notes, "### 6. Textures (extension)"), four, get_new),
        ("pilot_notes §7 Textures deltas", check_deltas,
         section(notes, "### 7. Textures (extension)"), four, delta_new),
        ("README main block", check_readme,
         readme[readme.index(head_main):readme.index("```",
                                                    readme.index(head_main))],
         eight, get_old),
        ("README Textures block", check_readme,
         readme[readme.index(head_tex):readme.index("```",
                                                   readme.index(head_tex))],
         four, get_new),
    ]

    problems, total = [], 0
    for title, function, block, split_of, get in plan:
        before = len(problems)
        checked = function(block, split_of, get, problems)
        total += checked
        print(f"{title:<30} {checked:>4} cells, "
              f"{len(problems) - before} problem(s)")

    print(f"\ncells checked: {total} | problems: {len(problems)}")
    for row in problems:
        print("  ", row)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

