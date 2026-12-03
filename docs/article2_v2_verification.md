# Verification log (Article 2, branch `article-2`)

Everything below was run on 3 December 2026 on the machine that produced the
artifacts; each line is the actual output of the command, so a referee can
compare a fresh clone against this record.

## Gates

| command | output |
|---|---|
| `python -m pytest -q` | `187 passed, 4 skipped` (the skips need `data/`, which is not tracked) |
| `python experiments/check_paper_claims.py` | `checked 536/536 numbers in 15 tables`, `no problems` |
| `python experiments/run_lambda_sweep.py` (2 rows, `λ = 0.1`) | max abs difference against the committed artifact `0.0` |
| `python experiments/report_lambda_law.py --check` | `check passed` |
| `python experiments/run_fusion_probe.py --check` | `check passed: 12 cells reproduce headroom_results.json at w = 0 and w = 1 (tolerance 5e-04); the hybrid bootstrap re-derives on 12 cells` |
| `python experiments/run_stability.py --check` | `check passed: 8 configurations`; `flip <= 0.115`, `drift of mean p* <= 0.006`, `rel change of S*: ID <= 0.0037, SVHN <= 0.0085`, `AUROC(u) moves by <= 0.0078` |
| `python experiments/build_article2_docx.py --audit` | `644732 bytes: 22 tables, 4 figures, 6 equations, 18 + 18 references`, `audit passed` |

## Artifacts of the three new blocks

| file | bytes | sha256 (first 16) |
|---|---|---|
| `experiments/stability_results.json` | 37 015 | `1294ad5759731308` |
| `experiments/fusion_probe_results.json` | 32 149 | `911c80264f80dd00` |
| `docs/article2_v2_ru.docx` | 644 732 | `e81dcc0629b7efa7` |

## How the stability matrix was produced

The exact solver is the bottleneck and its cost grows with the size of the
active set, so the matrix was computed one backbone per process and merged:

```bash
for tag in cnn64-ce-s42 cnn64-ce-s43 cnn64-edl resnet18-ce; do
    python experiments/run_stability.py --tags $tag --draws 1 --out /tmp/stab_$tag.json &
done
wait
python experiments/run_stability.py --merge /tmp/stab_cnn64-ce-s42.json \
    /tmp/stab_cnn64-ce-s43.json /tmp/stab_cnn64-edl.json \
    /tmp/stab_resnet18-ce.json
```

Each process took 370–384 s of wall time (1583 s of CPU in total); the merge only
re-orders `configs` in `--tags` order and recomputes the ceilings, and
`--check` passes on the merged file. `--draws 1` is recorded inside the artifact
(`"draws": 1`), so the noise budget of every number is explicit.

## How the hybrid block (table 16) was produced

`run_fusion_probe.py` reuses the cached per-object scores and the protocol of
§5.4–5.6. Both composites are divided by the ID standard deviation (otherwise the
sum is dominated by the scale of `D`), added with weights 0,5/0,5 — no fitting, no
OOD labels anywhere in the construction — and the difference against kNN is
bootstrapped over objects: 600 resamples, seed 2026, the ID and the OOD pool
resampled independently and the same indices scoring both detectors. The full run
takes 23 s and `--check` 25 s; the check recomputes the bootstrap from the scores
and compares it with the artifact at 2e-3, then tests the claims §5.11 makes
(mean gain, and how many cells have an interval clear of zero on either side).

The result is not a seed artefact: rerunning the same bootstrap with seed 11
leaves every count unchanged — 9 cells above zero and 2 below for AUROC, 3 above
and 2 below for FPR@95 — so the intervals that carry the claims of §5.11 do not
depend on the seed.
