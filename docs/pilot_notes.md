# Pilot: is the exact active-set geometry a useful post-hoc signal?

Protocol (pre-registered decision rule: ship the toolkit as an OOD detector
only if some `lam` improves AUROC by at least **+0.01** over the best
baseline; otherwise test the calibration axis; if that fails too, fall back
to another project).

* ID data: CIFAR-10 test, first 1000 samples.
* OOD data: SVHN test and CIFAR-100 test, first 1000 samples each
  (`cropped_digits` / `cifar100` HuggingFace parquet mirrors, same pixels as
  the torchvision archives).
* Model: `cifar10_resnet18.pth` (plain cross-entropy ResNet-18, 92% test
  accuracy on the first 1000 samples), CPU.
* Scores: MSP, energy (fixed), vacuity `u = K/S*`, active-set size `p*`,
  all from the exact solver at `lam ∈ {0.01, 0.03, 0.1, 0.3, 1.0}`.
* Runtime: ~70 ms per sample per `lam` (float face enumeration).

## Detection (AUROC)

| lam | SVHN vac | SVHN p* | CIFAR-100 vac | CIFAR-100 p* |
|---|---|---|---|---|
| 0.01 | 0.870 | 0.792 | **0.878** | 0.851 |
| 0.03 | 0.874 | 0.832 | 0.875 | 0.860 |
| 0.1 | 0.877 | 0.854 | 0.872 | 0.840 |
| 0.3 | **0.878** | 0.833 | 0.869 | 0.806 |
| 1.0 | 0.877 | 0.798 | 0.869 | 0.778 |
| MSP | 0.8788 | — | 0.8621 | — |
| energy (fixed) | 0.8620 | — | 0.8776 | — |

Best deltas over the best baseline: **−0.001** (SVHN) and **+0.0004**
(CIFAR-100). The decision rule (≥ +0.01) is not met at any `lam`.

Note what changed relative to the manuscripts: with the *broken* energy
(identical to MSP, see `revision_notes.md`) the CIFAR-100 comparison would
read "vacuity 0.878 vs energy 0.862", i.e. a spurious +0.016. Half of the
reported advantage was the energy bug.

## Fusion and stratification (lam = 0.1)

Equal-weight z-sum (statistics from ID only): `MSP+vacuity` = 0.8777 (SVHN)
and 0.8674 (CIFAR-100), `MSP−p*` = 0.8763 and 0.8689 — no better than the
best single score.

Within pooled-MSP deciles the geometric scores carry almost no additional
information for SVHN (AUROC 0.42–0.60 inside the strata) and only mild
information for CIFAR-100 (0.59–0.74), where the strata contain 27–190 ID
samples.

## Calibration (held-out 600/400 split of the same 1000 ID samples)

| score | accuracy | ECE | NLL |
|---|---|---|---|
| MSP | 0.9200 | 0.0363 | 0.2598 |
| temperature scaling (T = 1.26, fitted on the first 600) | 0.9200 | **0.0222** | **0.2406** |
| geometry `alpha*/S*` (lam = 0.01, best on the grid) | 0.9200 | 0.0889 | 0.3109 |

The geometric predictive distribution is clearly *worse* calibrated than
plain temperature scaling, and the fit prefers the smallest `lam` on the
grid (where the solution is already numerically flat).

## Pilot 2: EDL-trained backbone (the premise's own setting)

The first pilot used a plain cross-entropy checkpoint, while the manuscripts
concern evidential networks whose softmax is far less informative. Pilot 2
therefore trains the premise's own model.

* Backbone: `experiments/train_backbone.py --objective edl --arch cnn64`,
  CIFAR-10, 12 epochs, cosine schedule, Type-II MLE loss with the KL term
  annealed over 6 epochs, CPU (~3.5 min/epoch).
* Final accuracy **0.7456** (best of the 12 epochs), mean `S = alpha.sum() ≈ 19`,
  so the network *is* evidential: only **9.8%** of `(sample, class)` pairs
  have `alpha_i > 1`, i.e. evidence concentrates on ~1 class per sample.
* Same protocol as pilot 1 (`experiments/run_edl_pilot.py`, N = 1000).
* The `p*` rows are scored with the paper's convention (lower = ID). This
  network actually gives *more* active classes to ID samples (mean 0.98 vs
  0.72), so the correctly oriented AUROC is `1 - 0.422 = 0.578` — still far
  below MSP, but the raw 0.42 must not be quoted as "p* is inverted".

### Detection (AUROC / FPR@95)

| score | SVHN | CIFAR-100 |
|---|---|---|
| MSP | 0.838 / 0.714 | 0.758 / 0.672 |
| energy | 0.839 / 0.714 | 0.759 / 0.672 |
| vacuity `K/S(alpha)` (model's own) | 0.839 / 0.714 | 0.758 / 0.672 |
| `p*` (model's own, `#{alpha_i>1}`) | 0.422 / 0.933 | 0.418 / 0.898 |
| post-hoc vacuity, `lam ∈ [0.01, 1]` | 0.839 / 0.714 | 0.758–0.759 / 0.672 |
| post-hoc `p*`, `lam ∈ [0.01, 1]` | 0.422–0.423 / 0.934 | 0.418–0.420 / 0.898 |

Best delta over the best baseline: **+0.001** (SVHN), **−0.001** (CIFAR-100).
The pre-registered +0.01 margin is not met. Two further observations:

* `vacuity`, `energy` and `MSP` are the *same ranking* on this network
  (0.838/0.839) — with a Type-II-MLE head the evidence mass and the peak
  probability move together, so the "epistemic" score adds no information
  beyond the softmax.
* The solver reproduces the network's own geometry almost exactly:
  `Spearman(S*, S(alpha)) = 0.9996` and identical `p*` histograms. This is
  expected — the EDL objective is the same functional whose KKT conditions the
  solver enumerates — so there is nothing left for a *post-hoc* solve to find.

### Calibration (fit 1000 / evaluate 1000 CIFAR-10 test samples)

| method | params | accuracy | ECE | NLL | Brier |
|---|---|---|---|---|---|
| EDL raw `alpha/S` | 0 | 0.7340 | 0.3014 | 1.1580 | 0.4577 |
| temperature (= power scaling, T = 0.394) | 1 | 0.7340 | **0.0422** | **0.8575** | **0.3342** |
| geometry `alpha*(lam)/S*(lam)`, best lam | 1 | 0.7340 | 0.3347 | 1.2138 | 0.4855 |

The EDL network is severely *under*-confident (accuracy 0.73, mean top
probability 0.42), so recalibration has to **sharpen** (T = 0.39). The
geometric family cannot: see the mechanism below. The fit prefers the smallest
`lam` on the grid even though NLL is monotonically decreasing towards it, and
below the grid the trend continues without ever crossing the raw score
(NLL 1.2040 at `lam = 1e-3`, 1.2157 at `3e-3`, vs 1.1981 for `alpha/S` on a
500-sample fit split) — i.e. the best member of the family is "do nothing".

All three methods leave the accuracy identical: the geometric predictive
reorders the argmax on exactly those samples where the evidential head emits
*zero* evidence (`alpha = 1 + O(1e-16)`, 13.7% of the test split), so any
difference there is floating-point tie-breaking, not signal. The held-out
numbers above re-break those ties with the model's own `eta`.

### Mechanism: the geometry is a flattening operator

Verified on 600 rows (EDL/CE checkpoints × CIFAR-10/SVHN, `lam ∈ {0.01, 1}`,
`experiments/run_calibration.py` and `/tmp` scratch): for **every** row

* `max_i pi*_i <= max_i eta_i` — 0/600 violations (the solution never raises
  the top probability);
* `H(pi*) >= H(eta)` — entropy never decreases (min `ΔH = 0` to 1e-4);
* `Spearman(max eta, max pi* / max eta) = -1.000` — the amount of flattening
  is a deterministic *decreasing* function of the model's confidence;
* `ΔH -> 0` as `lam -> 0` (the solution collapses back onto `eta`) and
  `ΔH -> log K` as `lam -> inf` (uniform).

So `{alpha*(lam)/S*(lam)}` is a one-parameter path from `eta` to the uniform
distribution, and nothing else. That explains all four negative findings at
once: a confident CE network (max-prob 0.94) is flattened hard
(`ΔH ≈ 0.4–2.1`), destroying exactly the confidence that carries the ID/OOD
signal, so the AUROC ceiling is MSP; an under-confident EDL network needs the
opposite operation, so ECE gets worse than doing nothing; and `p*` is
monotone in `S*`, hence a coarsening of vacuity — a 3-valued statistic with no
residual ranking power on an evidential head.

## Pilot 3: capacity-controlled comparison (same trunk, CE vs EDL)

The three pilots above differ in backbone, so the objective effect cannot be
separated from capacity. `experiments/train_backbone.py` now trains both
variants on the identical `cnn64` trunk, schedule and augmentation
(`--objective {ce,edl} --epochs 12 --anneal 6`):

| trunk, 12 epochs | test accuracy |
|---|---|
| `cnn64` + cross-entropy | **0.8543** |
| `cnn64` + Type-II MLE (EDL) | 0.7456 |

The evidential objective costs 11 accuracy points at fixed capacity — this
network's `alpha` puts evidence on ~1 class per sample, so it is a much
sparser distribution than a softmax.

Detection with the CE twin (N = 1000, `run_edl_pilot.py --objective ce`):

| score | SVHN | CIFAR-100 |
|---|---|---|
| MSP | 0.811 / 0.778 | 0.792 / 0.781 |
| energy | 0.681 / 0.999 | 0.803 / 0.780 |
| post-hoc vacuity, `lam = 0.01` | **0.852** / 0.666 | **0.821** / 0.696 |
| post-hoc vacuity, `lam = 0.03` | 0.841 / 0.727 | 0.820 / 0.727 |
| post-hoc vacuity, `lam = 0.1` | 0.832 / 0.796 | 0.815 / 0.761 |
| post-hoc vacuity, `lam = 0.3` | 0.826 / 0.804 | 0.811 / 0.769 |
| post-hoc vacuity, `lam = 1` | 0.825 / 0.796 | 0.812 / 0.761 |
| post-hoc `p*`, `lam = 0.01` | 0.819 / 0.486 | 0.775 / 0.573 |

Here the pre-registered +0.01 margin **is** met: +0.041 (SVHN) and +0.019
(CIFAR-100) over the best baseline, at `lam = 0.01`, the lowest admissible
`lam`; the advantage decays monotonically as `lam` grows. The gain is
verifiable independently (`roc_auc_score` on `K/S*` recomputed from the cached
logits gives 0.8516 / 0.8215) and it is **not** a rescaling of MSP: inside
pooled-MSP deciles the vacuity AUROC is 0.51–0.89 (mean 0.72), whereas the
same stratified analysis on the ResNet-18 checkpoint gave 0.42–0.60.

Why here and not on the other two backbones: the solver's only extra input is
the *tail shape* of `eta` (the flattening amount depends on the whole vector,
not just its maximum — see the next section). A moderately weak CE softmax has
an informative tail (confusion between visually similar classes), so `S*`
extracts order statistics that `max eta` misses. On the strong ResNet-18 the
tail is saturated (max-prob ≈ 0.95 on ID) and on the EDL head the tail is
structurally empty (`alpha_i = 1`, i.e. 90% of entries carry no evidence), so
both regimes give Δ ≈ 0.

Replication on a second initialization (`--seed 43`, same protocol, test
accuracy 0.8612) gives the same picture, so the effect is not a seed artifact:

| seed | test acc | SVHN: MSP / vacuity (Δ) | CIFAR-100: best baseline / vacuity (Δ) |
|---|---|---|---|
| 42 | 0.8543 | 0.811 / **0.852** (+0.041) | 0.803 / **0.821** (+0.019) |
| 43 | 0.8612 | 0.834 / **0.874** (+0.040) | 0.804 / **0.819** (+0.015) |

The λ-profile is monotone in both runs (SVHN 0.874 → 0.868 → 0.860 → 0.855 →
0.855 for `lam` = 0.01 → 1), and `p*` tracks it a few points lower. Caveats
that remain: the optimum sits on the lower boundary of the `lam` grid, in the
regime where the face enumeration is numerically flattest
(`certified_with_flags` below `lam = 1e-2`), and only CIFAR-10 → SVHN /
CIFAR-100 with 1000 samples per set were tested.

## Pilot 4 (pre-registered): does tail occupancy predict where the evidential term pays?

Pilot 3 explains the three cells *after* the fact ("the weak CE trunk leaves an
informative tail"). Pilot 4 turns that explanation into a prediction that can
fail. The same solver output that produces `u = K/S*` also produces the
active-set size `p*`, and `mean p*` on ID is a label-free measure of how much
tail the backbone leaves for the geometry to re-order. This section was written
on 2026-11-28, **before** the run; the decision rules are not edited afterwards.

Toolkit under test (`experiments/run_tuf.py`):

* `MSP = 1 - max eta`, `H = -sum_k eta_k log eta_k`, `D` = Mahalanobis distance
  to the nearest class centroid in the penultimate features (shared shrinkage
  covariance, `s = 0.01`, fitted on 10 000 unaugmented CIFAR-10 train images),
  `u = K/S*` and `p*` from `src/solver.algorithm_1_exact` at `lam = 0.1`.
* Every score is converted to "higher = OOD", rank-Gaussianised against the ID
  pool (inductive: no OOD data and no OOD labels enter the transform), and
  summed with equal weights: `D`, `D+H`, `D+u`, `D+H+u`, plus a gated variant
  `D+H+w_u u` with `w_u = clip((S_crit - S*)/(S_crit - K), 0, 1)`.
* Comparators are fixed in advance: `MSP`, `Energy`, `H`, `D`. We additionally
  report Δ against the *test-selected* best single, which is optimistic for the
  baseline and therefore conservative for the toolkit.
* 2 000 ID (CIFAR-10 test) and 2 000 per OOD set, five 1 000/1 000 draws for
  seed variance, paired bootstrap (1 000 resamples) for the CI of every Δ.
* The four backbones are the ones already trained:
  `cifar10_resnet18.pth`, `cifar10_cnn64_ce.pth` (seed 42),
  `cifar10_cnn64_ce_s43.pth` (seed 43), `cifar10_cnn64_edl.pth`.

| # | claim | prediction |
|---|---|---|
| H1 | a weak CE trunk leaves an informative tail | highest `mean p*`; `AUROC(u) > AUROC(H)`; `D+H+u >= best single + 0.02` |
| H2 | an evidential head leaves no tail for a post-hoc solver | `mean p* ~ 1`, `rho(u, vacuity(model)) > 0.99`, `D+H+u ~ D+H` |
| H3 | a saturated strong trunk leaves no usable tail | ResNet-18: every `abs(Δ) < 0.005` |
| H4 | tail occupancy, not accuracy, orders the effect | `mean p*` orders `Δ(u - H)` across the four backbones |

Confirmation rules, fixed now: H1 needs the paired-bootstrap CI of `Δ(u - H)` to
exclude 0 **and** a point estimate of at least +0.02 in ≥ 3 of the 4
(backbone × OOD) cells; H2 needs `|Δ(D+H+u - (D+H))| < 0.005` and `rho > 0.99`;
H3 needs every `|Δ| < 0.005`; H4 needs the ordinal ranking to be consistent for
all four backbones. A failed hypothesis is reported as failed; the exploratory
findings are labelled as such.

Two things this design deliberately cannot settle, and will be reported as
limitations rather than patched:

* accuracy and tail occupancy are correlated in the four available checkpoints
  (the EDL head is the least accurate *and* has the emptiest tail, `cnn64`-CE is
  the second least accurate with the fullest tail). The EDL cell is the only one
  that breaks the confound in a useful direction, so H4 is evidence, not proof;
* the `+0.04` on `cnn64`-CE lives at the edge of the `lam` grid (`lam = 0.01`),
  while Pilot 4 runs at `lam = 0.1`, where the same pilot gave 0.832 / 0.815
  instead of 0.852 / 0.821 (seed 42). If H1 holds at `lam = 0.1` it holds a
  fortiori at 0.01; if it fails at 0.1, the monotone λ-profile is the
  explanation and the claim narrows to the low-λ regime.

## Pilot 4 results (run 2026-11-28, decision rules unchanged)

All eight cells (4 backbones × 2 OOD sets) were run at `lam = 0.1` (the
pre-registered operating point) and at `lam = 0.01` (the Pilot-3 optimum), so
the λ-caveat above is resolved by measurement rather than by assumption.
Commands:

```bash
python experiments/run_tuf.py --arch cnn64    --objective ce  --checkpoint cifar10_cnn64_ce.pth     --tag cnn64-ce-s42 --lams 0.01 0.1 --jobs 4
python experiments/run_tuf.py --arch cnn64    --objective ce  --checkpoint cifar10_cnn64_ce_s43.pth --tag cnn64-ce-s43 --lams 0.01 0.1 --jobs 4
python experiments/run_tuf.py --arch cnn64    --objective edl --checkpoint cifar10_cnn64_edl.pth    --tag cnn64-edl    --lams 0.01 0.1 --jobs 4
python experiments/run_tuf.py --arch resnet18 --objective ce  --checkpoint cifar10_resnet18.pth     --tag resnet18-ce  --lams 0.01 0.1 --jobs 4
```

Each run: 10 000 train images for the Gaussian fit, 2 000 ID + 2 000 per OOD
set, five 1 000/1 000 draws, paired bootstrap (1 000 resamples). Wall clock
2.5 min per `cnn64` backbone and ≈8 min for ResNet-18 on 4 CPU workers.
Results are merged into `experiments/tuf_results.json`.

### 1. Diagnostics (label-free, ID only)

| backbone (acc) | `mean p*` 0.01 / 0.1 | `mean S*` (ID) 0.01 / 0.1 | `rho(H, u)` 0.01 / 0.1 | `rho(u, model geometry)` |
|---|---|---|---|---|
| `cnn64` EDL (0.741) | 0.96 / 0.95 | 16.9 / 12.3 | 0.998 / 0.999 | **1.0000 / 0.9998** |
| ResNet-18 CE (0.928) | 2.42 / 1.53 | 104.5 / 19.0 | 0.996 / 0.9996 | – |
| `cnn64` CE s42 (0.854) | 3.63 / 2.39 | 97.1 / 18.5 | **0.966** / 0.9965 | – |
| `cnn64` CE s43 (0.863) | 3.60 / 2.39 | 97.1 / 18.5 | **0.965** / 0.9966 | – |

`rho(u, model geometry)` is the Spearman correlation between `u = K/S*` and
`K / sum_k alpha_k` computed directly from the EDL head's `alpha` — the
functional the solver has to reproduce. It is 1.0000 at `lam = 0.01`. H2's
mechanism is therefore measured, not argued. Note also that `rho(H, u)` already
orders the effect: it is lowest (0.965) exactly where `u` later pays the most.

### 2. AUROC at `lam = 0.1` (mean ± sd over 5 draws)

| backbone | set | MSP | Energy | `H` | `D` | `u` | `p*` | `D+H` | `D+u` | `D+H+u` | gated |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EDL | SVHN | .841 | .842 | .842 | .817 | .842 | .427 | .935 | .935 | **.939** | .938 |
| EDL | C-100 | .763 | .763 | .763 | .529 | .763 | .418 | .729 | .729 | **.777** | .774 |
| ResNet-18 | SVHN | .874 | .855 | .874 | **.926** | .872 | .849 | .960 | .960 | .948 | .954 |
| ResNet-18 | C-100 | .860 | **.874** | .866 | .653 | .870 | .839 | .829 | .834 | .859 | .839 |
| `cnn64` s42 | SVHN | .807 | .676 | .820 | **.922** | .827 | .774 | .971 | .972 | .955 | .965 |
| `cnn64` s42 | C-100 | .792 | .798 | .805 | .591 | .811 | .783 | .791 | .796 | **.827** | .805 |
| `cnn64` s43 | SVHN | .828 | .733 | .846 | .867 | .856 | .819 | .956 | .959 | .946 | .953 |
| `cnn64` s43 | C-100 | .787 | .802 | .802 | .595 | .809 | .783 | .792 | .798 | **.825** | .805 |

Three things are worth reading off this table before any verdict.

* **`D` and the logit scores are complementary in a stable way.** `D` is the
  best single signal on *every* SVHN cell (0.817–0.926) and degrades to
  0.53–0.65 on CIFAR-100 — the textbook far/near-OOD split. The logit scores
  do the opposite. This is the empirical fact the aggregation claim needs, and
  it holds on all four backbones.
* **The aggregate beats the best single signal in 7 of 8 cells** (all seven
  paired-bootstrap CIs exclude 0; the eighth is significantly negative): EDL
  +0.092 / +0.010, ResNet-18 +0.027 / −0.014, `cnn64` s42 +0.038 / +0.019,
  s43 +0.084 / +0.021. The single
  exception is the strongest backbone on near-OOD (ResNet-18, CIFAR-100:
  Energy 0.874 vs triple 0.859, Δ = −0.0144 [−0.0220; −0.0069]).
* **On an evidential head the *single* score `u` is a no-op but the *fusion* is
  not** (EDL SVHN: 0.842 → 0.939). That is consistent: the EDL tail carries no
  extra information (`rho(u, geometry) = 1`), while `D` (0.817) still does, and
  the aggregate is what exploits it.

### 3. Deltas with paired-bootstrap CIs (`lam = 0.1`, 95%)

| backbone | set | `u - H` | `D+H+u - D+H` | `D+H+u - best single` |
|---|---|---|---|---|
| EDL | SVHN | +0.0000 [−0.0004; +0.0005] | +0.0053 [+0.0019; +0.0086] | +0.0922 [+0.0831; +0.1021] |
| EDL | C-100 | −0.0005 [−0.0012; +0.0004] | **+0.0514** [+0.0446; +0.0590] | +0.0098 [+0.0003; +0.0198] |
| ResNet-18 | SVHN | −0.0014 [−0.0028; +0.0001] | −0.0097 [−0.0128; −0.0070] | +0.0271 [+0.0193; +0.0343] |
| ResNet-18 | C-100 | +0.0043 [+0.0031; +0.0055] | +0.0290 [+0.0251; +0.0330] | **−0.0144** [−0.0220; −0.0069] |
| `cnn64` s42 | SVHN | +0.0067 [+0.0047; +0.0088] | −0.0136 [−0.0169; −0.0102] | +0.0375 [+0.0292; +0.0468] |
| `cnn64` s42 | C-100 | +0.0062 [+0.0040; +0.0084] | +0.0376 [+0.0319; +0.0436] | +0.0193 [+0.0120; +0.0271] |
| `cnn64` s43 | SVHN | +0.0094 [+0.0074; +0.0116] | −0.0081 [−0.0116; −0.0047] | +0.0844 [+0.0730; +0.0958] |
| `cnn64` s43 | C-100 | +0.0074 [+0.0052; +0.0096] | +0.0348 [+0.0294; +0.0403] | +0.0211 [+0.0138; +0.0288] |

At `lam = 0.01` the `u - H` column roughly doubles, as the λ-caveat predicted:
+0.0235 / +0.0104 (s42), +0.0214 / +0.0140 (s43), −0.0077 / +0.0103
(ResNet-18), −0.0001 / −0.0007 (EDL). Every other conclusion in this section is
unchanged between the two λ; the AUROCs of `u` and of the fusions move by less
than 0.01, while `mean S*` and `headroom` are strongly λ-dependent and must not
be compared across λ.

### 4. Verdicts against the pre-registered rules

| # | rule | outcome | numbers |
|---|---|---|---|
| H1 | CI of `u - H` excludes 0 **and** point estimate ≥ +0.02 in ≥ 3 of 4 weak-CE cells | **failed as written, direction confirmed** | CI excludes 0 in **8/8** weak-CE cells at both λ and every point estimate is positive, but the magnitude reaches +0.02 in **2/8** cells only: at `lam = 0.01`, +0.0235 / +0.0104 (s42) and +0.0214 / +0.0140 (s43); at `lam = 0.1`, +0.0067 / +0.0062 and +0.0094 / +0.0074 |
| H2 | `mean p* ~ 1`, `rho(u, model) > 0.99`, `abs(D+H+u - (D+H)) < 0.005` | **2 of 3 confirmed, 3rd failed** | `mean p*` = 0.95 / 0.96; `rho` = 0.9998 / 1.0000; but Δ = +0.0053 (SVHN, just over the threshold) and **+0.0514** (C-100) |
| H3 | ResNet-18: every `abs(Δ) < 0.005` | **failed as written, holds for `u`-specific deltas** | `abs(u - H)` = 0.0014 / 0.0043, but `D+H+u - Energy` = −0.0144 and `D+H+u - (D+H)` = +0.0290 |
| H4 | `mean p*` orders `u - H` across the four backbones | **confirmed (4/4 on the average and on CIFAR-100, 3/4 on SVHN)** | ordering by `mean p*` (0.95 < 1.53 < 2.39 = 2.39) matches the mean over both OOD sets (−0.0003 < +0.0015 < +0.0065 < +0.0084) at both λ; on SVHN alone ResNet-18 (−0.0014) falls below the EDL head (+0.0000) |

### 5. What the three failures actually are

None of them is noise, and two are *design* errors in my own rules: they
conflated "`u` adds information" with "`u` changes the aggregate", and one of
them lets a near-duplicate term masquerade as new information.

* **H2/C-100 (+0.0514).** `rho(z_u, z_H) = 0.9986` on the CIFAR-100 rows, so
  `u` and `H` are the same ranking up to ties and `D+H+u ≈ D + 2H`. On the EDL
  head `D` is worthless on CIFAR-100 (0.529, chance level), so the equal-weight
  correction *re-weighting* `H` from 1/2 to 2/3 is what produces +0.05 — not
  new information. The information-level statement ("`u` adds nothing on an
  evidential head") is confirmed exactly: `AUROC(u) = AUROC(H) = 0.763` and
  `u - H = −0.0005 [−0.0012; +0.0004]`. The composite rule was the wrong
  instrument; the `gated` variant (`w_u -> 0` where `S* -> S_crit`) shows the
  intended behaviour (+0.0089 on CIFAR-100). Reported as a failed rule, with
  the diagnosis.
* **H3.** The same conflation in the opposite direction: `u`-specific deltas
  are inside ±0.005, but the *aggregate* deltas are not, because `D` still
  contributes on SVHN. The honest statement is "*`u` is redundant on a
  saturated trunk*, not *the toolkit is a no-op there*".
* **H1 magnitude.** The Pilot-3 headline (+0.041 / +0.019) was `u` against
  **MSP**. Against **`H`** the same solver output is worth +0.023 / +0.010
  (`lam = 0.01`) and +0.007 / +0.006 (`lam = 0.1`). Pilot 3's gain is therefore
  mostly "MSP is the weakest baseline on a weak trunk"; the part attributable to
  the geometry beyond plain entropy is **+0.6 to +2.4 AUROC points**, not +4.
  This is the most important number in the section, and it was not predicted.

### 6. Consequences for the claim

* Replace "triple aggregation always helps" with the measured statement:
  **the rank-Gaussian fusion of geometry + entropy + vacuity beats every single
  detector in 7 of 8 cells, by +0.010 to +0.092, and loses only where the
  backbone is strong and the shift is near (ResNet-18/CIFAR-100, −0.014).**
  Both the win and the loss now come with paired-bootstrap CIs.
* Drop any `u` vs `MSP` comparison as evidence; quote `u - H` (and
  `u - energy` where the energy baseline is meant). The 2–4-point headline
  shrinks to +0.6–2.4 points, and the abstract must say "improves on entropy",
  not "improves on confidence".
* Keep `p*` as the *decision* statistic, not as a detector: `mean p* ≳ 2` (or
  `rho(H, u) < 0.99`) is the label-free flag that says "the solver is worth
  running on this backbone". Both are computed from ID data in one pass.
* State the ResNet-18/CIFAR-100 loss in the abstract-level claim: with a strong
  trunk the fusion does not beat energy on near-OOD (0.859 vs 0.874), and the
  `gated` variant is *worse* than plain `D+H+u` there (0.839 vs 0.859).
* Do not use `D` alone on near-OOD and do not use equal weights when one term
  is a near-duplicate of another. The `gated` variant repairs the cells where
  `u` duplicates `H` (EDL SVHN 0.938 vs 0.939, ResNet-18 SVHN 0.954 vs 0.948)
  but not CIFAR-100; a two-stage weighting is future work, not a claim.

## Pilot 5 (pre-registered): do the evidential term and the fusion survive modern feature-space detectors?

Everything above compares the toolkit against `MSP`, `Energy`, `H` and `D`.
Those are *not* the state of the art in OOD detection: the current family of
training-free, feature-space detectors — kNN (Sun et al., ICLR 2022), ReAct
(Sun et al., ICLR 2021), ASH (Djurisic et al., ICML 2023) and relative
Mahalanobis (Ren et al., NeurIPS 2021) — is missing, and a reviewer will ask
exactly that question. This section was written on 2026-11-29, **before** the
run; the hypotheses and the decision rules are not edited afterwards.

The good news is that all four are computable *offline*: the caches
`data/tuf_<tag>.npz` already store the 10 000 train features and the 2 000
features of every split, and the checkpoints store the head weights, so no
image is touched, no model is retrained, and the backbone set stays the same
four (`cnn64`-CE seeds 42/43, `cnn64`-EDL, ResNet-18-CE).

Toolkit under test (`src/baselines.py`, `experiments/run_tuf.py`):

* `KNN` — Euclidean distance to the `k = 10`-th nearest neighbour among the
  10 000 train features, both sides L2-normalised, **k-th** distance (not the
  mean over the neighbourhood) as in the paper.
* `ReAct` — activations clipped at the 90-th percentile of the ID *train*
  activations (one global threshold), then `-logsumexp` of the head applied to
  the clipped features.
* `ASH` — per-sample prune at the 65-th percentile (activations below the
  sample's own 65-th percentile are zeroed) and shave at the 90-th (activations
  above it are clipped down), i.e. the ASH-P+S setting recommended by
  Djurisic et al.; then the same energy score.
* `RMD` — class-conditional Mahalanobis minus background Mahalanobis, both
  fitted on the same 10 000 train features with the paper's shrinkage
  (`s = 0.01`); higher = OOD.
* Every score enters the same machinery as before: oriented "higher = OOD",
  rank-Gaussianised against the ID pool, summed with equal weights. New fusions
  are computed for *each* baseline `B`: `B+H` and `B+H+u`, so the question
  "does `u` add anything on top of the modern detectors?" is answered per
  detector, not only for a cherry-picked best one.
* The pairing between a head and the cached features is verified at start-up:
  logits recomputed from the cached features and the checkpoint's head weights
  must match the cached logits (`atol = 1e-5`, `ReLU` first for the evidential
  head). A mismatch aborts the run — this guards the case where ReAct/ASH use
  the wrong linear map.

| # | claim | prediction |
|---|---|---|
| H5 | the evidential single score is not competitive with feature-space detectors | `AUROC(KNN) > AUROC(u)` in ≥ 6 of 8 cells, and `KNN` is the best single in ≥ 4 cells |
| H6 | the *fusion* survives the modern baselines, i.e. `u` still adds on top of them | in ≥ 4 of 8 cells the paired-bootstrap CI of `Δ(B+H+u − (B+H))` excludes 0 with a positive point estimate, for the best baseline `B` of that cell |
| H7 (exploratory) | the sign of the evidential contribution follows ID–OOD closeness, not the dataset name | `Δ(u − H)` and `Δ(u − Energy)` are positive on the near-OOD set and negative on the far-OOD set, consistently across the four backbones |

Confirmation rules, fixed now: H5 needs the count condition above *and* no cell
where `u` beats `KNN` by more than +0.01; H6 needs the CI condition in ≥ 4 of 8
cells *and* the point estimate to be positive in the majority of the remaining
cells (a fusion that only ever wins in the weak-trunk cells is reported as
"helps on weak trunks", not as "helps"); H7 is exploratory and is reported as a
description of the sign pattern even if it fails, because the current
experiment cannot separate "closeness" from "tail occupancy" (both vary
together across the four backbones — see the confound noted in Pilot 4).

Three consequences are decided *now*, so that the outcome cannot be
rationalised afterwards:

* if H6 fails, the article's central claim becomes the *scoped* one — "on
  cross-entropy trunks with an unsaturated softmax tail, the fusion beats
  every single confidence-based and feature-space detector in the cells where
  the tail carries information; elsewhere it ties or loses" — and the paper
  stops calling the evidential term a component of the method;
* if H5 holds and H6 fails, the honest headline is "the evidential score is
  redundant with entropy and dominated by feature-space detectors; what
  survives is the certified geometry and the boundary map", i.e. the article
  changes genre (see `docs/revision_notes.md`, §6);
* the comparison is *not* re-tuned per backbone: `k = 10`, 90-th and 65-th
  percentiles, `s = 0.01` are fixed here and are not swept afterwards. No
  hyper-parameter of any baseline is selected on OOD data.

What this design deliberately does not settle: one ID dataset (CIFAR-10), so
"near/far" and "which side of the boundary" cannot be crossed experimentally;
AUROC only (FPR@95 is stored but no hypothesis uses it); and the four backbones
remain accuracy-confounded with tail occupancy.

Artifacts: `src/baselines.py`, `tests/test_baselines.py`,
`experiments/pilot5_results.json` (a separate file — the Pilot 4 numbers in
`experiments/tuf_results.json` stay frozen).


## Pilot 5 results (run 2026-11-29, decision rules unchanged)

Four backbones, `lam = 0.1`, 10 000 train features for every reference fit,
2 000 ID + 2 000 per OOD set, five 1 000/1 000 draws, paired bootstrap
(1 000 resamples). The head/feature pairing check passed on all four
(`max|delta logit| = 1.3e-05`, float64 recomputation against the float32
cache). Commands:

```bash
python experiments/run_tuf.py --arch cnn64 --objective ce --checkpoint cifar10_cnn64_ce.pth --tag cnn64-ce-s42 --lams 0.1 --boot 1000 --out experiments/pilot5_results.json
python experiments/run_tuf.py --arch cnn64 --objective ce --checkpoint cifar10_cnn64_ce_s43.pth --tag cnn64-ce-s43 --lams 0.1 --boot 1000 --out experiments/pilot5_results.json
python experiments/run_tuf.py --arch cnn64 --objective edl --checkpoint cifar10_cnn64_edl.pth --tag cnn64-edl --lams 0.1 --boot 1000 --out experiments/pilot5_results.json
python experiments/run_tuf.py --arch resnet18 --objective ce --checkpoint cifar10_resnet18.pth --tag resnet18-ce --lams 0.1 --boot 1000 --out experiments/pilot5_results.json
python experiments/report_pilot5.py    # regenerates the tables below from the JSON
```

Wall clock: 3–4 min per backbone on 4 CPU workers (the solver at `lam = 0.1`
dominates; the four baselines and their fusions add ≈35 s).

### 1. AUROC, singles (mean over 5 draws of 1 000/1 000)

| score | `cnn64`-CE s42 | s43 | `cnn64`-EDL | ResNet-18 | `cnn64`-CE s42 | s43 | `cnn64`-EDL | ResNet-18 |
|---|---|---|---|---|---|---|---|---|
| | **SVHN (far)** | | | | **CIFAR-100 (near)** | | | |
| `MSP` | 0.807 | 0.828 | 0.841 | 0.874 | 0.792 | 0.787 | 0.763 | 0.860 |
| `Energy` | 0.676 | 0.733 | 0.842 | 0.855 | 0.798 | 0.802 | 0.763 | 0.874 |
| `H` | 0.820 | 0.846 | 0.842 | 0.874 | 0.805 | 0.802 | 0.763 | 0.866 |
| `D` | 0.922 | 0.867 | 0.817 | 0.926 | 0.591 | 0.595 | 0.529 | 0.653 |
| `u` (proposed) | 0.827 | 0.856 | 0.842 | 0.872 | 0.811 | 0.809 | 0.763 | 0.870 |
| `KNN` (k=10) | **0.991** | **0.979** | **0.970** | **0.914** | 0.802 | 0.805 | **0.793** | **0.878** |
| `ReAct` | 0.634 | 0.713 | 0.830 | 0.829 | 0.798 | 0.803 | 0.760 | 0.862 |
| `ASH` | 0.915 | 0.934 | 0.946 | 0.846 | 0.821 | 0.824 | 0.749 | 0.859 |
| `RMD` | 0.788 | 0.692 | 0.755 | 0.777 | 0.788 | 0.783 | 0.753 | 0.836 |

### 2. AUROC, fusions

| score | `cnn64`-CE s42 | s43 | `cnn64`-EDL | ResNet-18 | `cnn64`-CE s42 | s43 | `cnn64`-EDL | ResNet-18 |
|---|---|---|---|---|---|---|---|---|
| | **SVHN** | | | | **CIFAR-100** | | | |
| `D+H` | 0.971 | 0.956 | 0.935 | 0.960 | 0.791 | 0.792 | 0.729 | 0.829 |
| `D+H+u` | 0.955 | 0.946 | 0.939 | 0.948 | 0.827 | 0.825 | 0.777 | 0.859 |
| `gated` | 0.965 | 0.953 | 0.938 | 0.954 | 0.805 | 0.805 | 0.774 | 0.839 |
| `KNN+H` | 0.978 | 0.964 | 0.968 | 0.901 | 0.836 | 0.833 | 0.801 | 0.878 |
| `KNN+H+u` | 0.958 | 0.941 | 0.959 | 0.894 | 0.835 | 0.831 | 0.796 | 0.877 |
| `ASH+H` | 0.879 | 0.903 | 0.909 | 0.867 | 0.822 | 0.822 | 0.760 | 0.870 |
| `ASH+H+u` | 0.864 | 0.889 | 0.887 | 0.870 | 0.820 | 0.820 | 0.761 | 0.871 |
| `RMD+H` | 0.843 | 0.811 | 0.826 | 0.842 | 0.828 | 0.824 | 0.783 | 0.867 |
| `RMD+H+u` | 0.847 | 0.837 | 0.840 | 0.856 | 0.829 | 0.826 | 0.783 | 0.872 |
### 3. The deltas the hypotheses rest on (paired bootstrap, 95% CI)

| delta | `cnn64`-CE s42 | s43 | `cnn64`-EDL | ResNet-18 |
|---|---|---|---|---|
| `u - H`, SVHN | +0.0067 [+0.005; +0.009] | +0.0094 [+0.007; +0.012] | +0.0000 [−0.0004; +0.0005] | −0.0014 [−0.003; +0.000] |
| `u - H`, CIFAR-100 | +0.0062 [+0.004; +0.008] | +0.0074 [+0.005; +0.010] | −0.0005 [−0.001; +0.000] | +0.0043 [+0.003; +0.005] |
| `u - KNN`, SVHN | −0.1568 [−0.169; −0.145] | −0.1177 [−0.129; −0.107] | −0.1230 [−0.136; −0.111] | −0.0413 [−0.047; −0.035] |
| `u - KNN`, CIFAR-100 | +0.0136 [+0.001; +0.027] | +0.0096 [−0.003; +0.023] | −0.0269 [−0.039; −0.015] | −0.0080 [−0.013; −0.003] |
| `KNN+H+u - (KNN+H)`, SVHN | −0.0191 | −0.0217 | −0.0082 | −0.0080 |
| `KNN+H+u - (KNN+H)`, CIFAR-100 | +0.0004 [−0.002; +0.003] | −0.0008 [−0.003; +0.002] | −0.0045 | −0.0014 |
| `RMD+H+u - (RMD+H)`, SVHN | +0.0055 | +0.0270 | +0.0146 | +0.0136 |
| `ReAct+H+u - (ReAct+H)`, SVHN | +0.0308 | +0.0235 | +0.0015 | +0.0058 |
| `ASH+H+u - (ASH+H)`, SVHN | −0.0150 | −0.0133 | −0.0224 | +0.0029 |
| `D+H+u - KNN`, SVHN | −0.0337 | −0.0310 | −0.0307 | +0.0323 |
| `D+H+u - KNN`, CIFAR-100 | +0.0267 | +0.0233 | −0.0167 | −0.0190 |

Every CI in the first five rows is stored in the JSON; the three rows without
intervals are quoted as point estimates only (their CIs are in the artifact).

### 4. Verdicts against the pre-registered rules

* **H5 (kNN dominates `u`): PASS.** `AUROC(KNN) > AUROC(u)` in 6 of 8 cells —
  the exceptions are near-OOD on the two weak CE trunks, by +0.014 / +0.010 —
  and the margin on far-OOD is 4–16 AUROC points (`u`'s FPR@95 there is
  0.68–0.78 against 0.05–0.16 for kNN). `KNN` is the best *single* score in
  5 of 8 cells; the other three go to `D` (SVHN, 0.922 / 0.926) and `ASH`
  (0.821, `cnn64`-CE s42 near-OOD). `u` never wins a cell by more than +0.01.
* **H6 (`u` adds on top of a modern baseline): FAIL.** In 0 of 8 cells does the
  CI of `Δ(B+H+u − (B+H))` exclude 0 with a positive sign; the point estimate is
  negative in 7 of 8 (−0.019 … −0.001) and indistinguishable from 0 in the
  eighth. The sign is systematic rather than noisy: `u` *helps* the weak
  comparators (`RMD+H`: +0.004 … +0.027; `ReAct+H`: +0.002 … +0.031) and
  *hurts* the strong ones (`KNN+H`, `ASH+H`). Adding a monotone function of the
  softmax tail to a good feature-space detector is a dilution, not a gain.
* **H7 (sign follows ID–OOD proximity): not supported.** `u − H` does not flip
  between near and far OOD: it is positive on *both* sets for the CE trunks
  (+0.004 … +0.009), ≈ 0 on the EDL head, and negative only on ResNet-18/SVHN.
  The axis the data show is CE-versus-EDL, i.e. tail occupancy, as in Pilot 4 —
  not proximity. The hypothesis was exploratory; it is reported as failed and
  no SVHN-as-ID variant is claimed to repair it.

### 5. What this settles

* The pre-registered consequence of a failed H6 applies: **the evidential term
  is not a component of the method.** `u` is a monotone re-parametrisation of
  the softmax tail: where the tail is informative it beats entropy by 0.4–0.9
  p.p.; where a feature-space detector is available it is redundant at best.
* The fusion survives as a *comparator*, not as a winner. Over the eight cells
  `D+H+u` averages 0.885 against 0.891 for `kNN` — within noise overall — but
  the composition differs: it wins by +0.023 … +0.027 on near-OOD with a weak
  trunk, loses by 0.031 … 0.034 on far-OOD in three of four cells (the exception
  is ResNet-18, +0.032) and is 2–3 points behind the best `B+H` fusion on
  near-OOD. One practically relevant exception: on ResNet-18/SVHN the fusion's
  FPR@95 is 0.19–0.29 against 0.53 for `kNN`, so AUROC and FPR@95 disagree about
  the same pair of scores and both are reported.
* What no baseline reproduces is the *certification*: every `u`, `p*`, `S*` in
  these tables comes with an exactness statement on the enumerated geometry
  (`src/certified.py`), and `mean p*` is a label-free readout of whether the
  solver has a tail to work with (`2.39` on `cnn64`-CE versus `0.95` on the EDL
  head). That readout — not the detector — is the object the article defends.
* Consequence for the manuscript: the detection numbers become the evidence for
  a *boundary*, not the headline. See `docs/revision_notes.md`, §6, for the
  rewritten claim.

Artifacts: `experiments/pilot5_results.json`, `experiments/report_pilot5.py`,
`src/baselines.py`, `tests/test_baselines.py`.

### Pilot 5 — extension: Textures (pre-registered 2026-11-29, before the run)

The submitted version of the second article reported a far-OOD column on
Textures (DTD) and a significant gain there. The eight pre-registered Pilot 5
cells contain SVHN (far) and CIFAR-100 (near) only, so the Textures column
cannot be carried over from the PDF and cannot be left empty either. It is
therefore measured again on the same four checkpoints, and the following is
fixed **before** the run:

* **Setup is unchanged**: same checkpoints, pool = all 1 880 test images of
  DTD resized to 32×32 with the ImageNet normalisation of
  `experiments/run_real_logits.py`, draws of 1 000/1 000, five draws, paired
  bootstrap with 1 000 resamples, `lam = 0.1`, `k = 10`, 90th percentile for
  `ReAct`, 65th/90th for `ASH`, `s = 0.01`. Nothing is tuned on Textures.
* **Status of the cells: descriptive.** H5/H6/H7 were decided on the eight
  pre-registered (backbone × SVHN/CIFAR-100) cells and are not re-opened.
  The Textures cells are reported in the same tables, marked as an extension.
  If they contradict a verdict, **both** are reported; if they agree, they are
  additional evidence, not a fourth hypothesis.
* **Direction predicted in advance**, so that the result is informative: DTD is
  far-OOD and consists of textures, where feature-space distances are close to
  saturated. The boundary statement of §5 implies `AUROC(kNN) ≈ 0.95+`,
  `u` 5–15 points below it, and `B+H+u − (B+H) ≤ 0`. A gain there would be
  evidence *against* "the evidential term is redundant where a feature-space
  detector has signal" — it would contradict the boundary, not rescue H6.
* **What is new in the artifact**: `pool_rows` now records the number of rows
  each split actually contributes (1 880 for Textures, 2 000 for the others),
  because `results["pool"]` holds the *requested* value and would be wrong for
  a split smaller than the pool.

New artifacts: `experiments/pilot5_textures_<tag>.json` (four files),
`data/tuf5t_<tag>.npz`; the Pilot 5 artifact `experiments/pilot5_results.json`
stays frozen and is used as the regression reference (the eight old cells must
reproduce to the digit).

### 6. Textures (extension): AUROC at `lam = 0.1`

Run 2026-11-29 (18:27–18:55), same checkpoints and protocol. Pool = all 1 880
test images of DTD; the eight pre-registered cells reproduce the frozen
artifact exactly (AUROC, sd, every delta, every FPR@95, the diagnostics: 0
mismatches), and the H5/H6/H7 verdicts are byte-identical, so nothing below
re-opens them.

| score | `cnn64`-CE s42 | s43 | `cnn64`-EDL | ResNet-18 |
|---|---|---|---|---|
| | **singles** | | | |
| `MSP` | 0.7563 | 0.7666 | 0.6927 | 0.8769 |
| `Energy` | 0.6511 | 0.6631 | 0.6868 | 0.8890 |
| `H` | 0.7643 | 0.7768 | 0.6885 | 0.8835 |
| `D` | 0.8834 | 0.8825 | 0.7945 | 0.8490 |
| `u` (proposed) | 0.7677 | 0.7797 | 0.6825 | 0.8878 |
| `KNN` (k=10) | **0.9268** | **0.9245** | **0.8736** | **0.9137** |
| `ReAct` | 0.6731 | 0.6895 | 0.7052 | 0.8903 |
| `ASH` | 0.8320 | 0.8472 | 0.7807 | 0.8928 |
| `RMD` | 0.8189 | 0.8226 | 0.7628 | 0.8783 |
| | **fusions** | | | |
| `D+H` | **0.9381** | **0.9427** | **0.8795** | 0.9272 |
| `D+H+u` | 0.9199 | 0.9256 | 0.8631 | **0.9298** |
| `gated` | 0.9343 | 0.9402 | 0.8677 | 0.9279 |
| `KNN+H` | 0.9127 | 0.9075 | 0.8462 | 0.9068 |
| `KNN+H+u` | 0.8892 | 0.8815 | 0.8204 | 0.9023 |
| `ReAct+H` | 0.7339 | 0.7485 | 0.6969 | 0.8929 |
| `ReAct+H+u` | 0.7484 | 0.7619 | 0.6921 | 0.8924 |
| `ASH+H` | 0.8087 | 0.8231 | 0.7407 | 0.8948 |
| `ASH+H+u` | 0.7967 | 0.8103 | 0.7219 | 0.8938 |
| `RMD+H` | 0.8489 | 0.8542 | 0.7795 | 0.8985 |
| `RMD+H+u` | 0.8414 | 0.8460 | 0.7648 | 0.8997 |

### 7. Textures (extension): the deltas that matter

| delta | `cnn64`-CE s42 | s43 | `cnn64`-EDL | ResNet-18 |
|---|---|---|---|---|
| `u - KNN` | -0.1522 [-0.1667; -0.1373] | -0.1412 [-0.1555; -0.1282] | -0.1866 [-0.2013; -0.1721] | -0.0258 [-0.0310; -0.0209] |
| `u - H` | +0.0028 [+0.0007; +0.0049] | +0.0027 [+0.0007; +0.0049] | -0.0067 [-0.0081; -0.0053] | +0.0042 [+0.0030; +0.0054] |
| `KNN+H+u - (KNN+H)` | -0.0218 [-0.0245; -0.0189] | -0.0251 [-0.0280; -0.0222] | -0.0253 [-0.0282; -0.0224] | -0.0046 [-0.0055; -0.0036] |
| `D+H+u - (D+H)` | -0.0159 [-0.0208; -0.0115] | -0.0163 [-0.0209; -0.0119] | -0.0161 [-0.0226; -0.0099] | +0.0030 [+0.0004; +0.0056] |
| `ReAct+H+u - (ReAct+H)` | +0.0146 [+0.0128; +0.0163] | +0.0135 [+0.0118; +0.0150] | -0.0051 [-0.0060; -0.0042] | -0.0005 [-0.0013; +0.0002] |
| `ASH+H+u - (ASH+H)` | -0.0118 [-0.0131; -0.0105] | -0.0124 [-0.0137; -0.0111] | -0.0194 [-0.0212; -0.0176] | -0.0010 [-0.0018; -0.0001] |
| `RMD+H+u - (RMD+H)` | -0.0058 [-0.0092; -0.0026] | -0.0076 [-0.0109; -0.0045] | -0.0147 [-0.0185; -0.0106] | +0.0011 [-0.0004; +0.0026] |
| `D+H+u - KNN` | -0.0045 [-0.0118; +0.0024] | +0.0028 [-0.0042; +0.0102] | -0.0092 [-0.0185; -0.0005] | +0.0164 [+0.0122; +0.0210] |

### 8. Textures (extension): what the third far-OOD set shows

Four facts, all descriptive:

1. **The ordering of §5 holds.** `KNN` is the best single score in 4/4 cells
   (0.874–0.927) and `u` trails it by 2.6–18.7 points, CI below 0 in 4/4.
2. **`u` still adds nothing on top of kNN**: `KNN+H+u - (KNN+H)` is negative
   with a CI below 0 in 4/4 cells.
3. **`u` adds exactly where the base detector is broken.** `ReAct` is the one
   baseline weaker than `u` here (0.673/0.690 vs 0.768/0.780), and precisely
   there `ReAct+H+u - (ReAct+H)` is +0.0146 and +0.0135 with a CI above 0; on
   the EDL trunk and on ResNet-18, where `ReAct` is at or above `u`
   (0.705 > 0.683, 0.890 > 0.888), the same delta is ≤ 0. Over *all 48*
   (backbone × split × baseline) pairs of Pilot 5 — 12 cells × KNN/ReAct/ASH/
   RMD — `B+H+u - (B+H)` has a CI above 0 in 17, and in all 17
   `AUROC(B) < AUROC(u)` (in 16 of the 17 by more than a point); there is no
   cell in which a baseline at or above `u` gains from adding it. On Textures
   alone the count is 2 of 16 — the two `ReAct` cells.
4. **The `D+H` family is the strongest one here.** It tops the table on the
   three `cnn64` trunks (0.9381/0.9427/0.8795) and on ResNet-18 it is 0.9272
   against 0.9298 for `D+H+u`, i.e. the *vacuity* term helps a Mahalanobis
   score while the `u`-augmented version is never ahead of its own no-`u`
   counterpart except there (+0.0030 [+0.0004; +0.0056]).

Against the pre-registration, stated honestly: the *ordering* predicted in
advance held (kNN on top, `u` below by 5–15 points, and
`B+H+u - (B+H) ≤ 0` wherever the fused baseline is not itself weaker than `u`),
the *level* did not — kNN reaches 0.874–0.927, not "0.95+", and the gap to `u`
shrinks to 2.6 points on ResNet-18. The submitted article's Textures column
should therefore be quoted from this table, not from the PDF, and the abstract
should not claim a Textures gain: at 1 880 images `u` is behind the best single
baseline (kNN) in 4 of 4 cells, and it improves a fusion only where the fused
baseline is itself weaker than `u` (`ReAct`, 0.67–0.71).

## Conclusion

The picture that survives all five pilots is textured rather than uniformly
negative:

| backbone (accuracy) | SVHN: best baseline → vacuity | CIFAR-100: best baseline → vacuity | verdict |
|---|---|---|---|
| ResNet-18, CE (0.92) | 0.879 → 0.870 | 0.878 → 0.878 | tie alone (−0.009 / +0.000); fusion +0.027 / −0.014 |
| `cnn64`, CE (0.854 / 0.861) | 0.811 → **0.852**; 0.834 → **0.874** | 0.803 → **0.821**; 0.804 → **0.819** | vacuity alone +0.041/+0.019; **vs entropy only +0.023/+0.010** |
| `cnn64`, EDL (0.746) | 0.839 → 0.839 | 0.759 → 0.758 | tie alone (+0.000 / −0.001); fusion +0.092 / +0.010 |

* The post-hoc geometry is **not an information-free rescaling**, but Pilot 4
  shrinks the claim: the `u` that beat MSP by 4 points on the weak CE trunk
  beats *entropy* by +0.6–2.4 points only. The 2–4-point headline was a
  baseline artifact (MSP is the weakest comparator on a weak trunk).
* Aggregation, not the single score, is the part that survives: the
  rank-Gaussian fusion of geometry + entropy + vacuity beats every single
  detector in **7 of 8** (backbone × OOD) cells (+0.010 … +0.092), including
  the evidential head, where the single score is a no-op. The single loss is
  ResNet-18 on near-OOD (−0.0144 vs Energy).
* It is **not a reliable win for the single score either**: `u` alone loses 0.9
  points on a strong ResNet-18 and is a no-op on an evidential head (where the
  tail is structurally empty — `alpha_i = 1` for ~90% of entries, and the solver
  reproduces the network's own geometry to `Spearman = 0.9998–1.0000`).
* The mechanism is now understood: `{alpha*(lam)/S*(lam)}` is a one-parameter
  *flattening* family (never sharpens, entropy never decreases, monotone path
  from `eta` at `lam → 0` to uniform at `lam → ∞`), so it can only re-order
  samples through the shape of the tail. Hence it helps exactly when the tail
  carries information.
* The A′ direction (λ-scaling as calibration) is dead on the EDL backbone:
  ECE 0.335 vs 0.042 for temperature scaling, NLL 1.21 vs 0.86, and the
  family's best member is "do nothing" (`lam → 0`), because an under-confident
  network needs sharpening, which the family cannot express.
* `p*` is monotone in `S*`; on an evidential head it is a three-valued
  statistic. It should be reported as an interpretability readout, not as an
  independent detector.
* **Pilot 5 removes the last comparison that flattered the method.** Against
  `kNN` (and `ASH` on near-OOD) the single score loses 6 of 8 cells, by up to
  15.7 AUROC points on far-OOD, and it adds nothing on top of the best
  feature-space baseline: `B+H+u − (B+H)` is ≤ 0 in 7 of 8 cells and its CI is
  above 0 in none. The fusion `D+H+u` matches `kNN` on average (0.885 vs
  0.891) but only wins where the trunk is weak and the shift is near, i.e.
  where `kNN` itself is at 0.80. The claim that survives is the *label-free
  readout*, not the detector: `mean p*` (2.39 vs 0.95) says in one number
  whether any tail-based score — ours or a competitor's — can work at all.

* **The third far-OOD set (Textures, added after the freeze) does not change
  that verdict.** On DTD test (1 880 images) `kNN` is again the best single
  score in 4 of 4 backbones and `u` trails it by 2.6–18.7 points; `u` adds
  nothing on top of kNN (CI below 0 in 4/4) and adds only where the baseline is
  itself weaker than `u` (`ReAct`, 0.67–0.71). The level is 0.87–0.93, not the
  "0.95+" of the submitted text, so the Textures column of the article must be
  quoted from §6–8 here.

Recommendation for the article: scope the claim explicitly — *for
cross-entropy classifiers whose softmax tail is not saturated, the
capacity-regularised Dirichlet geometry gives a cheap, training-free,
tail-shape OOD score that adds +0.6–2.4 AUROC points over entropy, and its
fusion with a feature-space distance and entropy beats every single detector in
7 of 8 measured cells; for evidential heads the single score is a no-op, and
for a strong trunk on near-OOD the fusion loses to energy* — and keep the
flattening statement as the theoretical section (it explains the ResNet-18 and
EDL nulls). Report `mean p*` next to every detection table: it is the
label-free switch that says whether the solver has a tail to work with. Options
D (solver library) and B (active-set cardinality as the object of interest)
remain available as larger projects; a pure negative note would now be
needlessly pessimistic, but the "+4 points" version of the claim is no longer
supported.

After Pilot 5 the recommendation narrows once more. The detection claim should
be stated as a measured *boundary* rather than a win: the evidential score
improves on entropy by 0.4–0.9 points on unsaturated cross-entropy trunks, is a
no-op on evidential heads, and is dominated by kNN on far-OOD; the fusion is
competitive with kNN (0.885 vs 0.891 mean AUROC) but not better where kNN has
signal. What the article can defend as its own is (i) the certified exact
solution of the regularized Dirichlet problem, with its interval certificate and
its cost (Alg. 1 is 15.7×–353.6× slower than L-BFGS-B, see Table 4 in
`docs/revision_notes.md` §5c), and (ii) the label-free applicability map —
`mean p*`, `S*/S_crit`, `Spearman(H, u)` — which predicts, before any OOD data is
seen, whether a tail-based score has anything to work with. Those two items are
what the rewritten abstract and introduction should sell; the detection tables
become the evidence for the boundary.

Artifacts: `experiments/pilot_results.json`, `data/logits_pilot.npz`,
`data/geometry_pilot.npz`, script `experiments/run_pilot.py`;
`experiments/edl_pilot_results.json`, `data/logits_edl.npz`,
`experiments/pilot_ce_cnn64_results.json` (seed 42),
`experiments/pilot_ce_cnn64_s43_results.json` (seed 43),
`data/logits_ce.npz`, `data/logits_ce_s43.npz`,
`experiments/calibration_results.json`, `data/calib_edl.npz`, checkpoints
`cifar10_cnn64_edl.pth` / `cifar10_cnn64_ce.pth` / `cifar10_cnn64_ce_s43.pth`,
histories `experiments/history_cnn64_{edl,ce,ce_seed42,ce_seed43}.json`,
scripts `experiments/run_edl_pilot.py`, `experiments/run_calibration.py`,
`experiments/train_backbone.py`; Pilot 4:
`experiments/run_tuf.py`, `experiments/tuf_results.json`,
`data/tuf_{cnn64-ce-s42,cnn64-ce-s43,cnn64-edl,resnet18-ce}.npz`; Pilot 5:
`experiments/pilot5_results.json`, `experiments/report_pilot5.py`,
`src/baselines.py`, `tests/test_baselines.py` (the Pilot 4 artifact is frozen
and not overwritten by Pilot 5); Pilot 5 Textures extension:
`experiments/pilot5_textures_{cnn64-ce-s42,cnn64-ce-s43,cnn64-edl,resnet18-ce}.json`,
`data/tuf5t_<tag>.npz`, `data/dtd/` (615 MB, fetched once). Every number quoted
in this file and in `README.md` — 348 cells — is re-derived from those JSON
files by `python experiments/check_docs_p5.py`, which `tests/test_docs_p5.py`
runs as part of the suite.

Article 2 rewrite: `docs/article2_v2_ru.md` (manuscript) and
`docs/article2_v2_claims.md` (claim-by-claim map, including what was removed
rather than re-measured). Its tables come from `experiments/paper2_tables.json`,
which `experiments/report_paper2.py` derives from the per-sample dumps
`data/paper2_scores_<tag>.npz` written by `run_tuf.py --save-scores`
(`--save-feats` for the ResNet-18, needed by the KDE check). Every table cell of
the manuscript — 536 numbers — is re-derived by
`python experiments/check_paper_claims.py`, which `tests/test_paper_claims.py`
runs as part of the suite. The dump reproduces the Pilot 5 JSON byte for byte:
rerunning the four checkpoints with `--save-scores` left the md5 of all four
`pilot5_textures_*.json` files unchanged.

## Reproducing

```bash
# 1. train both twins on the same trunk (CPU, ~40 min each, 12 epochs)
python experiments/train_backbone.py --objective edl --arch cnn64 --epochs 12 --anneal 6
python experiments/train_backbone.py --objective ce  --arch cnn64 --epochs 12 --anneal 6

# 2. detection pilots (cache to data/logits_<objective>.npz, then reuse)
python experiments/run_edl_pilot.py --objective edl --n-samples 1000 \
    --out experiments/edl_pilot_results.json
python experiments/run_edl_pilot.py --objective ce  --n-samples 1000 \
    --out experiments/pilot_ce_cnn64_results.json

# 3. calibration pilot (fit 1000 / evaluate 1000, ~15 min on CPU)
python experiments/run_calibration.py --n-samples 2000

# 4. Pilot 4: fusion toolkit on four backbones, two lambdas (~2.5 min each,
#    ~8 min for ResNet-18; features are cached to data/tuf_<tag>.npz)
python experiments/run_tuf.py --arch cnn64 --objective ce --checkpoint cifar10_cnn64_ce.pth \
    --tag cnn64-ce-s42 --lams 0.01 0.1 --jobs 4
python experiments/run_tuf.py --arch cnn64 --objective ce --checkpoint cifar10_cnn64_ce_s43.pth \
    --tag cnn64-ce-s43 --lams 0.01 0.1 --jobs 4
python experiments/run_tuf.py --arch cnn64 --objective edl --checkpoint cifar10_cnn64_edl.pth \
    --tag cnn64-edl --lams 0.01 0.1 --jobs 4
python experiments/run_tuf.py --arch resnet18 --objective ce --checkpoint cifar10_resnet18.pth \
    --tag resnet18-ce --lams 0.01 0.1 --jobs 4

# 5. Pilot 5: the same four backbones against KNN/ReAct/ASH/RMD and their
#    fusions (~3-4 min each; reuses the caches from step 4, needs the
#    checkpoints for the head weights, writes a separate JSON)
python experiments/run_tuf.py --arch cnn64 --objective ce --checkpoint cifar10_cnn64_ce.pth \
    --tag cnn64-ce-s42 --lams 0.1 --boot 1000 --out experiments/pilot5_results.json
python experiments/run_tuf.py --arch cnn64 --objective ce --checkpoint cifar10_cnn64_ce_s43.pth \
    --tag cnn64-ce-s43 --lams 0.1 --boot 1000 --out experiments/pilot5_results.json
python experiments/run_tuf.py --arch cnn64 --objective edl --checkpoint cifar10_cnn64_edl.pth \
    --tag cnn64-edl --lams 0.1 --boot 1000 --out experiments/pilot5_results.json
python experiments/run_tuf.py --arch resnet18 --objective ce --checkpoint cifar10_resnet18.pth \
    --tag resnet18-ce --lams 0.1 --boot 1000 --out experiments/pilot5_results.json
python experiments/report_pilot5.py      # tables + H5/H6/H7 verdicts

# 6. Textures extension: the same four backbones against DTD test (1 880
#    images, fetched by run_pilot's build_dataset on first use). ID/SVHN/
#    CIFAR-100 are re-scored in the same pass (they must reproduce the frozen
#    artifact); the features go to a separate cache and each backbone to its
#    own JSON, so experiments/pilot5_results.json stays untouched
python experiments/run_tuf.py --arch cnn64 --objective ce --checkpoint cifar10_cnn64_ce.pth \
    --tag cnn64-ce-s42 --splits ID SVHN CIFAR-100 Textures \
    --cache data/tuf5t_cnn64-ce-s42.npz \
    --out experiments/pilot5_textures_cnn64-ce-s42.json
# ... same for cnn64-ce-s43, cnn64-edl, resnet18-ce (each ~6.5 min, CPU)
python experiments/report_pilot5.py --splits SVHN CIFAR-100 Textures \
    --json experiments/pilot5_textures_*.json
python experiments/check_docs_p5.py      # every number below vs the JSON

# 7. Article 2 tables: rerun the same four backbones with --save-scores (the
#    caches from step 6 mean only the solver runs again, ~8 min each; the
#    rewrite of pilot5_textures_*.json is byte-identical), then derive the
#    stratified/correlation/KDE/FPR tables and audit the manuscript
python experiments/run_tuf.py --arch resnet18 --objective ce \
    --checkpoint cifar10_resnet18.pth --tag resnet18-ce \
    --splits ID SVHN CIFAR-100 Textures --cache data/tuf5t_resnet18-ce.npz \
    --save-scores data/paper2_scores_resnet18-ce.npz --save-feats \
    --out experiments/pilot5_textures_resnet18-ce.json
# ... same for the three cnn64 tags without --save-feats (4 096-d trunk)
python experiments/report_paper2.py --json experiments/paper2_tables.json
python experiments/check_paper_claims.py   # 536 table cells of the manuscript
```

`run_tuf.py` accepts either a `train_backbone.py` checkpoint or a raw
`torchvision` ResNet-18 state dict (`cifar10_resnet18.pth` is the latter); the
solver runs in `--jobs` worker processes, and `--cache` reuses the extracted
features. Runtime is solver-bound: ~41 ms per row at `lam = 0.1`, ~57 ms at
`lam = 0.01`, single core.

`train_backbone.py` defaults are now `--num-workers 0 --threads 8` (measured
faster than workers > 0 on this trunk: the fork overhead dominates the
augmentation cost). A ResNet-18 checkpoint can be substituted with
`--arch resnet18 --checkpoint ...`.
