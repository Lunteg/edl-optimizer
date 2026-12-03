# Verification log (Article 2, branch `article-2`)

Everything below was run on 3 December 2026 on the machine that produced the
artifacts; each line is the actual output of the command, so a referee can
compare a fresh clone against this record.

## Gates

| command | output |
|---|---|
| `python -m pytest -q` | `185 passed, 4 skipped` (the skips need `data/`, which is not tracked) |
| `python experiments/check_paper_claims.py` | `checked 536/536 numbers in 15 tables`, `no problems` |
| `python experiments/run_lambda_sweep.py` (2 rows, `λ = 0.1`) | max abs difference against the committed artifact `0.0` |
| `python experiments/report_lambda_law.py --check` | `check passed` |
| `python experiments/run_fusion_probe.py --check` | `check passed: 12 cells reproduce headroom_results.json at w = 0 and w = 1` |
| `python experiments/run_stability.py --check` | `check passed: 8 configurations`; `flip <= 0.115`, `drift of mean p* <= 0.006`, `rel change of S*: ID <= 0.0037, SVHN <= 0.0085`, `AUROC(u) moves by <= 0.0078` |
| `python experiments/build_article2_docx.py --audit` | `640348 bytes: 21 tables, 4 figures, 6 equations, 18 + 18 references`, `audit passed` |

## Artifacts of the two new blocks

| file | bytes | sha256 (first 16) |
|---|---|---|
| `experiments/stability_results.json` | 37 015 | `1294ad5759731308` |
| `experiments/fusion_probe_results.json` | 26 105 | `60aaa3148412d415` |
| `docs/article2_v2_ru.docx` | 640 348 | `abab9a0a68b8b23b` |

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
