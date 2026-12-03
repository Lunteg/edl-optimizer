# Article 2 — claim-by-claim map of the rewrite

This file records, claim by claim, what the submitted manuscript said, what the
measurement says, and where the new number comes from. It is the companion of
`docs/article2_v2_ru.md`. The article's tables 1–13 are checked against the
artefacts by `experiments/check_paper_claims.py` (536 cells, 0 problems); tables
14–16 are outside that audit and are gated instead by `--check` in
`experiments/run_stability.py`, `experiments/run_fusion_probe.py` (which also
recomputes the hybrid bootstrap of table 16 and tests the claims §5.11 makes
about it) and by `tests/test_article2_artifacts.py`. The numbers below are copied
from those tables except where the row says otherwise (the `mean p*` ordering and
`K/S_crit` are recomputed from the same artefacts).

Legend for the source column:

| shorthand | command |
|---|---|
| `p5` | `python experiments/report_pilot5.py --splits SVHN CIFAR-100 Textures --json experiments/pilot5_textures_*.json` |
| `p2` | `python experiments/report_paper2.py --json experiments/paper2_tables.json` |
| `sweep` | `python experiments/run_lambda_sweep.py` (artifact: `experiments/lambda_sweep_results.json`) |
| `law` | `python experiments/report_lambda_law.py --check` (artifact: `experiments/law_results.json`) |
| `head` | `python experiments/report_headroom.py` (artifact: `experiments/headroom_results.json`) |
| `stab` | `python experiments/run_stability.py` (artifact: `experiments/stability_results.json`) |
| `fuse` | `python experiments/run_fusion_probe.py` (artifact: `experiments/fusion_probe_results.json`) |
| `rev` | `docs/revision_notes.md` §5c (scalability run) |

## 1. Claims that changed level

| # | submitted text | measured | source |
|---|---|---|---|
| 1 | "post-hoc vacuity improves OOD detection by 2–4 AUROC points" | against entropy: `u − H` = +0,0027…+0,0094 on the two CE trunks, −0,0067…+0,0000 on the EDL head, −0,0014 on ResNet-18/SVHN | `p5` |
| 2 | "the triple aggregation beats every single detector in 7 of 8 cells" | true in 2 of 12 cells, both ResNet-18: SVHN +0,0271 [+0,0193; +0,0343], Textures +0,0164 [+0,0122; +0,0210]; against kNN it is behind in 7 of 12 cells, significantly in 6 | `p5` |
| 3 | "the evidential term is a component of the detector" | **withdrawn**: `B+H+u − (B+H)` ≤ 0 in 7 of 8 pre-registered cells, CI above 0 in none | `p5` (H6) |
| 4 | "competitive with the state of the art" | replaced by a boundary: within ±0,03 AUROC of kNN (0,8950 vs 0,8987 averaged over the 12 cells); better FPR@95 in 3 of 12 cells (mean 0,4713 vs 0,4082), the three being the ones where `D` separates ID and OOD on ResNet-18; and the deficit to kNN is 3,7× smaller than the measured price of supervision (row 25) | `p2`, `head` |
| 5 | "the gain also holds on Textures, kNN there is 0.95+" | kNN on DTD = 0,8736–0,9268; `u` behind it by 0,0258–0,1866; `u` on top of kNN adds nothing (CI below 0 in 4/4) | `p5` |
| 6 | "Spearman(D, KDE log p) = 0.903 / 0.823 / 0.881" | with the stated protocol (PCA→50, Silverman): −0,087 / 0,480 / 0,402; the value is set by the bandwidth — the 512-d sweep spans 0,006–0,525 | `p2` |
| 7 | "AUROC(u) falls below chance in the low-confidence bin (0.487)" | reproduced in level: 0,4404 with CI [0,36; 0,51] on SVHN [0,0; 0,6); "below chance" is not significant and is written as such | `p2` |
| 8 | "aggregation reaches 0.943 in the high-confidence bin" | TUF = 0,9717 [0,97; 0,98] on SVHN [0,9; 1,0], and it beats both `u` (0,9112) and `D` (0,9278) there — the only bin where it does | `p2` |
| 9 | "Spearman(D, u) rises from −0.079 to 0.359; Spearman(H, u) falls to 0.295" | `D–u` reproduces in shape (−0,371 → −0,112 → +0,015); `H–u` does not (0,985 → 0,909 → 0,989) | `p2` |
| 10 | "50 % of projections reject normality, yet D stays monotone in log p" | the empirical corollary is bandwidth-dependent (row 6); the theoretical statement (proposition 1) is unchanged, the measurement is restricted to ID data (0,590–0,696) | `p2` |

## 2. Claims removed rather than re-measured

| # | item in the submitted text | why removed |
|---|---|---|
| 11 | Adversarial rows (PGD, ε = 8/255, tables 3, 5–9) | no attack generator in the repository; re-quoting numbers from an unknown pipeline would repeat the defect fixed in release 1.1 |
| 12 | WideResNet-40-2 (tables 3b, 5, 7) and the "Deep KNN = 0.449 on WRN" anomaly | the checkpoint and the Outlier-Exposure training run are not in the artefacts |
| 13 | ViM comparison | the implementation is not part of the pipeline and no score was stored |
| 14 | weighted aggregation `(1; 0.5; 0.5)` = 0.912 on SVHN (table 4) | no weight sweep is registered; the equal-weight rule is the only pre-registered configuration, so a table of hand-tuned weights would be a new experiment, not a re-measurement |
| 15 | "the algorithm is 2.1× faster than compiled L-BFGS-B at K = 500" | consequence of the release-1.0 sentinel; measured: 353.6× slower at `K = 500`, 15.7× at `K = 10` |
| 16 | "active set determined with 100 % accuracy, baselines 64–86 %" | both figures came from the buggy reference; `rev` gives the measured L-BFGS-B agreement (99.6–100 % per class up to `K = 500`, exact pattern in 19–30 of 30 draws) |

## 3. Claims that survived unchanged

| # | statement | verification |
|---|---|---|
| 17 | Theorem 1 / corollary 1: `S* < S_crit`, `u` saturated | `S_crit = 19.749`; measured mean `u` on ResNet-18 is 0,5264–0,5626 and no row of the pools exceeds the bound |
| 18 | Proposition 1 / corollaries 2–4: `D` monotone in `−log p` under a Gaussian model | statement unchanged; rank normalisation makes the fusion invariant to that monotone transform |
| 19 | rank normalisation on ID data only, equal weights, no tuning | `experiments/run_tuf.py` builds the CDF from the ID pool; the weights are literals in `fuse()` |
| 20 | `mean p*` predicts applicability without OOD data (H4) | 0,95 < 1,53 < 2,39 = 2,39 orders `Δ(u − H)` = −0,0002 < +0,0014 < +0,0065 < +0,0084 over SVHN + CIFAR-100 (H4 confirmed) | `p5` |

## 4. How to re-verify

```
python experiments/run_tuf.py --arch resnet18 --objective ce \
    --checkpoint cifar10_resnet18.pth --tag resnet18-ce \
    --splits ID SVHN CIFAR-100 Textures --cache data/tuf5t_resnet18-ce.npz \
    --save-scores data/paper2_scores_resnet18-ce.npz --save-feats \
    --out experiments/pilot5_textures_resnet18-ce.json
python experiments/report_paper2.py --json experiments/paper2_tables.json
python experiments/check_paper_claims.py
python -m pytest tests/ -q
```

The other three backbones are rerun the same way with `--arch cnn64
--objective {ce,edl}` and `cifar10_cnn64_{ce,ce_s43,edl}.pth`. `--save-feats` is
used for the ResNet-18 only (512-d features, 32 MB), because the KDE table needs
them and the 4 096-d trunk of `cnn64` would cost ~300 MB.

## 5. Numbers that moved for internal reasons

Two corrections are worth flagging because they are *not* about the article's
claims:

* the bootstrap CI of `u − H` on SVHN/EDL was printed as `[−0.000; +0.001]`
  (three decimals) while the interval is `[−0.0004; +0.0005]`; the rewritten
  article prints four decimals everywhere and the audit compares at that
  precision;
* the previously quoted "10/48 cells where the fusion beats `u`" figure was
  miscounted; the recomputation gives 17/48, and in all 17
  `AUROC(fusion) < AUROC(kNN)` (16 of 17 by more than one point). That is why
  the article speaks about a *boundary*, not about a win over `u` alone.

## 6. Post-hoc mechanism block (§5.9–5.11, hypothesis H8)

These rows are measured *after* H1–H7 were fixed and are marked as post hoc in the
article; they explain why H4 holds and where it stops.

| # | claim | measured | source |
|---|---|---|---|
| 21 | `mean p*` predicts the *magnitude* of the vacuity increment, not only its order | ρ = 0,949 (p = 1,9·10⁻¹⁰) over 20 `(backbone, λ)` points; inside the trajectories ρ = 0,900 / 0,900 / 1,000 for the three CE backbones and −0,900 for the EDL control, whose span is 0,0014 against 0,0074–0,0079 | `sweep`, `law` |
| 22 | the collapse is not arithmetic in `p*` | at matched `mean p*` ≈ 2,41 the increment is +0,0065 (`cnn64-ce-s43`) and +0,0040 (ResNet-18), a remainder of 0,0025 = 25 % of the range 0,0105; two seeds of one architecture at 2,39 differ by 0,0013 | `law` |
| 23 | the relation transfers to a held-out backbone | leave-one-backbone-out linear fit: ResNet-18 held out, r = 0,920, MAE 0,0011; `cnn64-ce-s42` r = 0,986, `s43` r = 0,966; the EDL head is an extrapolation and is treated as a null, not as a prediction | `law` |
| 24 | the vacuity channel is exhausted | AUROC(`u`) equals AUROC of its oracle monotone map in 12 of 12 cells (mean 0,8190, min 0,6862, max 0,8922) | `head` |
| 25 | the price of choosing weights without OOD labels | oracle linear fusion of `D`, `H`, `u`, `p*` gives +0,0138 AUROC, positive in 12 of 12 cells (+0,0045…+0,0304); the deficit to kNN is 0,0037, i.e. 3,7× smaller. An optimistic transductive bound, not a deployable method | `head` |
| 26 | `p*` is not a numerical artefact | narrowed to what is measurable. On the six CE configurations a 10 % multiplicative perturbation of `η` moves the ID mean of `S*` (and hence `u`) by ≤ 0,37 % and on SVHN by ≤ 0,85 %, AUROC(`u`) between the pools by ≤ 0,0022, and drifts the ID mean of `p*` by ≤ 0,6 %; the per-object count flips in 0,5–2,5 % of objects at σ = 1 %, 3,5–11,5 % at σ = 10 % and 8,5–39,5 % at σ = 50 %, because its boundary is the degenerate face `α_i = 1`, so the count is never used as a per-object feature. On the EDL head 12 % of ID objects sit on that face (`p* = 0`, `S* = K`) and the count is not identified at all (17–98 % flips at σ = 1 %, `mean p*` changes 4,6–7,9×), while `S*` moves by 1,6–6,7 % and AUROC(`u`) by 0,0078 — which independently justifies treating that trajectory as a control | `stab` |
| 27 | FPR@95 over the full pool | TUF better than kNN in 3 of 12 cells, mean 0,4713 vs 0,4082; the article reports this next to the ResNet-18/SVHN row of table 11 so the win is not read as a property of the method | `head` |
| 28 | the FPR@95 deficit comes from the weight of `u`, not from the fusion rule | FPR@95 rises monotonically in `w` over `D + H + w·u`: 0,4156 / 0,4257 / 0,4373 / 0,4462 / 0,4713 for `w` = 0 / 0,25 / 0,5 / 0,75 / 1 (mean over the 12 cells), i.e. +0,056 on the whole segment | `fuse` |
| 29 | equal weights are not the optimum on either axis | AUROC peaks in the interior at `w = 0,5` (0,8967) and is flat over 0,25–1,00 (width 0,0022); at `w = 1` AUROC is 0,0017 below the peak and FPR@95 is 0,034 above `w = 0,5`. The equal weight sits at the top of the AUROC plateau and at the wrong end of the tail: the loss in table 11 is the implicit price of that choice | `fuse` |
| 30 | `u` carries mid-distribution, not tail, information | per-split FPR@95 from `w = 0` to 1: SVHN 0,2261 → 0,3147, Textures 0,3105 → 0,4056, but CIFAR-100 0,7101 → 0,6935; `D+u` alone gives 0,8905 / 0,4115 (the best tail of the family), `H+u` 0,8179 / 0,7328 | `fuse` |
| 31 | the signals are complementary to kNN rather than redundant | promoted to §5.11 and table 16: the ID-standardised equal-weight mean of the fusion and kNN gives 0,9106 AUROC against 0,8987 (+0,0119, 95 % CI above zero in 9 of 12 cells and below zero in 2) and FPR@95 0,3892 against 0,4082 (gain 0,0190, interval above zero in 3 cells — up to +0,1110 on `resnet18-ce`/SVHN — and below zero in 2); weights 0,5/0,5 are arbitrary and unfitted, and the hybrid needs the feature bank of kNN, so it is an improvement of Deep kNN rather than a cheaper detector | `fuse` |
| 32 | the deficit to kNN is entirely a matter of weights (refines row 25) | the hybrid beats the oracle four-signal fusion that is allowed to see the OOD labels: 0,9106 against 0,9088. The +0,0138 of row 25 is the price of unlabelled weights *within* the four signals; part of the deficit lies in the kNN features, which no reweighting of `D`, `H`, `u`, `p*` recovers | `fuse`, `head` |
| 33 | the hybrid is better on both axes everywhere | no: the tail gain is conditional. FPR@95 intervals are above zero in 3 of 12 cells (`resnet18-ce`/SVHN +0,1110, `resnet18-ce`/Textures +0,0718, `cnn64-ce-s43`/CIFAR-100 +0,0630) and below zero in 2 (`cnn64-ce-s42`/SVHN −0,0330, `resnet18-ce`/CIFAR-100 −0,0370); AUROC is significantly worse in the same two cells, both of which are ones where kNN is saturated (0,9900 and 0,8833) | `fuse` |

Known residual weaknesses, stated in the article rather than hidden: 20 points are
5 `λ` values on 4 backbones, three of which share the `cnn64` family, so the
p-value is not a power statement; the slope is backbone-dependent; monotonicity is
not strict (plateau at `λ ≥ 0,3` for both `cnn64`, inverted local sign on the EDL
head); the law is corpus-level, since every per-object `p*`-based weighting stayed
at or below 0,8950 AUROC.

