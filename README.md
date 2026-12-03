# EDL Optimizer: Certified Face-Enumeration for Regularized Dirichlet Likelihood

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22075826.svg)](https://doi.org/10.5281/zenodo.22075826)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation of the paper:

> **"Geometry of Regularized Dirichlet Likelihood: Structural Theorem, SOSC Characterization, and Certified Face-Enumeration Algorithm"**
> Danila Ozerov, Alexey Bogomolov, Vadim  Kushnikov
> (submitted to *Machine Learning*, 2026)

## What is this?

A certified solver for the box-constrained optimization problem arising in Evidential Deep Learning (EDL):

$$
\min_{\alpha} \; L(\alpha) \;=\; \underbrace{\ln S - \sum_{k=1}^{K} \eta_k \ln \alpha_k}_{\text{NLL}(\alpha;\,\eta)} \;+\; \lambda \cdot \mathrm{KL}\big(\mathrm{Dir}(\alpha) \,\|\, \mathrm{Dir}(\mathbf{1})\big)
$$

subject to the box constraints

$$
\alpha_k \ge 1, \qquad S = \sum_{k=1}^{K} \alpha_k,
$$

where $\eta$ is the probability vector (soft labels from the backbone classifier) and $\lambda > 0$ is the regularization coefficient.

Our **Hybrid Compact-Core Newton** algorithm returns a *certified* global optimum by exhaustive face enumeration (KKT, second-order sufficiency, and a check that no further root exists on any face) — something none of the standard solvers provides. The certificate is expensive: on one CPU core the exact enumeration takes 41 ms at $K=10$ and 61 s at $K=500$ (empirically $\approx K^{1.9}$), i.e. 16–354$\times$ the wall-clock time of compiled L-BFGS-B, which nevertheless reaches the same active set in 19–30 of 30 random problems and the same objective to at most $3\cdot10^{-9}$ relative. The advantage of Algorithm 1 is therefore *certification*, not speed; see Table 4 and `docs/revision_notes.md` for the recomputed numbers and for the pre-fix figures they replace.

## Installation

Requires Python ≥ 3.9. Install dependencies:

```bash
pip install -r requirements.txt
```

On macOS with a python.org build, dataset downloads may fail with
`CERTIFICATE_VERIFY_FAILED`. Either run
`/Applications/Python\ 3.x/Install\ Certificates.command` once, or point
`urllib` at the CA bundle shipped with `certifi`:

```bash
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
```

The experiments run on CPU by default; `cuda` is used only when
`torch.cuda.is_available()`.

## Quick Start

```python
from src.solver import algorithm_1_exact
import numpy as np

# Example: η = [0.7, 0.2, 0.05, 0.03, 0.02]
eta = np.array([0.7, 0.2, 0.05, 0.03, 0.02])
S, p, alpha = algorithm_1_exact(eta, lam=0.1, K=5)

print(f"Optimal S* = {S:.2f}")
print(f"Active set size p* = {p}")
print(f"Alpha = {alpha}")
print(f"Vacuity = {5 / S:.4f}")
```

The solver returns the optimal total evidence $S^*$, the active-set size $p^*$, and the Dirichlet parameters $\alpha^*$ that minimize $L(\alpha)$.

## Certified Mode (Interval Arithmetic)

`src/certified.py` re-implements the face enumeration with **guaranteed error bounds** on top of the rigorous polygamma enclosures of `src/rigorous.py`. Instead of trusting a single bracket, it isolates *all* roots of every $g_p$ on $[K, S_\text{hi}]$ (interval sign tests + interval Newton) and certifies the activity pattern, stationarity and the second-order condition.

```python
from src.certified import solve, verify_certificate
import numpy as np

eta = np.array([0.7, 0.2, 0.05, 0.03, 0.02])
S, p, alpha, cert = solve(eta, lam=0.1, K=5)

print(cert.status)                       # 'certified' | 'certified_with_flags' | 'failed'
print(cert.theta, cert.theta_enclosure)  # threshold and its rigorous enclosure
print(cert.S_enclosure)                  # certified bracket around S*
print(cert.roots_per_face)               # certified roots of g_p on every face

report = verify_certificate(cert, eta)   # independent re-check, no cached values
print(report["ok"], report["errors"])

open("certificate.json", "w").write(cert.to_json())   # JSON round-trip
```

Statuses are honest by construction:

| `cert.status` | Meaning |
|---|---|
| `certified` | exactly one simple root per face, absence of further roots proven on the whole scan domain, activity pattern and SOSC certified |
| `certified_with_flags` | a certified KKT point with $g_p' > 0$, but some auxiliary statement stayed unresolved (`flags`, `unverified_cells`) |
| `failed` | no admissible face found; the conservative fallback $(S, \alpha) = (K, \mathbf{1})$ is returned |

Known limitation: for very small `lam` (roughly `lam < 1e-2`) $g_p$ is numerically flat in the tail ($g_p' \sim 10^{-2}$), so the *absence* of extra roots cannot be proven and the status is `certified_with_flags` — the returned point is still a certified KKT point with a positive SOSC margin. Tests: `pytest tests/ -q` (reference values come from `scipy.optimize.brentq`/SLSQP, never from the interval code under test).

Fixed defect in `src/solver.py` (release ≤ 1.0): its brackets used `src.core.compute_g_p`, which returned the sentinel `1e9` when an active class had $\alpha \le 1$. That sentinel is positive at both ends of a bracket, so such faces were silently skipped — for the fixture in `tests/test_certified.py` only $p=1$ was reported although $p=3$ attains a strictly smaller loss, and at $K=500$ the sentinel ate 473 of 500 faces. `src.core` now uses the continuous extension $\sum_i \alpha_i = S - (K-p)$ (no sentinel), `tests/test_solver.py` pins the agreement between the float and the certified solvers, and the tables below are recomputed with the fixed code. The interval module remains the independent cross-check: `verify_certificate` re-derives every quantity from `src.core` alone.

## Post-hoc toolkit (training-free)

`src/posthoc.py` turns the exact solution into uncertainty scores for an
*already trained* classifier — the only input is the softmax vector
$\eta$. Nothing is retrained and no validation split is used.

```python
from src.posthoc import solve_geometry, vacuity_score, target_lambda
import numpy as np

eta_id = np.load("eta_cifar10_test.npy")          # (N, K) softmax outputs
eta_ood = np.load("eta_svhn_test.npy")

lam = target_lambda(eta_id, target_vacuity=0.30)   # calibrate the evidence level
S_id, p_id = solve_geometry(eta_id, lam)           # exact S*, p* (no training)
S_ood, p_ood = solve_geometry(eta_ood, lam)

u_id, u_ood = vacuity_score(S_id, 10), vacuity_score(S_ood, 10)
```

* `vacuity` ($u = K/S^*$) is the classical EDL uncertainty — a *continuous*
  function of the evidence, so it is bounded by the evidence ceiling.
* `p*` is the cardinality of the active set: how many classes the evidence
  actually supports. It is an integer, hence blind to the *scale* of the
  evidence and unaffected by the ceiling.
* `target_lambda` inverts $\lambda \mapsto \overline{u}$, which is
  monotone for $\lambda \ge 10^{-2}$ (below that the solution degenerates
  and the enumeration is numerically flat).

**Structural limitation (measured, see `docs/pilot_notes.md`).** For every
$\lambda > 0$ the solution satisfies
$\max_i \alpha_i^*/S^* \le \max_i \eta_i$ and
$H(\alpha^*/S^*) \ge H(\eta)$: the family $\{\alpha^*(\lambda)/S^*(\lambda)\}$
is a one-parameter path from $\eta$ (as $\lambda \to 0$) to the uniform
distribution (as $\lambda \to \infty$), i.e. it can only *flatten* the
classifier's own softmax, never sharpen it. Verified on 600 rows from two
backbones with zero violations. Consequence: the toolkit cannot invent
information — everything it reports is a function of $\eta$ — but it is not a
monotone function of the maximum either, so $S^*$ does use the *tail* of
$\eta$. That is where its (modest, backbone-dependent) gains come from: +0.041
and +0.040 AUROC over MSP on a `cnn64` cross-entropy trunk (two seeds), −0.009
on ResNet-18, +0.000 on an evidential head. And because `p*` is monotone in
`S*`, it is a discretised vacuity rather than an independent score.

**Note on energy.** `compute_energy` returns $-T\log\sum_k e^{z_k/T}$ and is
therefore a *lower*-is-ID score (`higher_is_id=False`). Release ≤ 1.0
subtracted the per-sample maximum and did not add it back, which made the
"energy" score a rescaled MSP (identical AUROC on CIFAR-10 vs SVHN).

## Pilot: does the toolkit actually work? (`docs/pilot_notes.md`)

```bash
python experiments/run_pilot.py --datasets ID SVHN CIFAR-100 --n-samples 1000
```

Caches logits to `data/logits_pilot.npz` (HuggingFace parquet mirrors of the
SVHN / CIFAR-100 test splits, 24–47 MB, instead of the 169 MB tarballs) and
sweeps `lam ∈ {0.01, 0.03, 0.1, 0.3, 1.0}` over `vacuity = K/S*` and `p*`.

Headline result on the bundled ResNet-18 checkpoint (CIFAR-10 vs SVHN /
CIFAR-100, 1000 samples each):

```text
lam      SVHN vac  SVHN p*   CIFAR-100 vac  CIFAR-100 p*
0.01     0.870     0.792     0.878          0.851
0.03     0.874     0.832     0.875          0.860
0.10     0.877     0.854     0.872          0.840
0.30     0.878     0.833     0.869          0.806
1.00     0.877     0.798     0.869          0.778
MSP      0.879     -         0.862          -
energy   0.862     -         0.878          -
```

`vacuity` ties the best baseline (Δ ≤ 0.005, never the +0.01 required by
the pilot's decision rule), `p*` is consistently 0.02–0.05 below it, and
fusion adds nothing.

Because a cross-entropy checkpoint is not the manuscripts' setting, the pilot
was repeated on a **trained evidential backbone** (`experiments/train_backbone.py`,
`cnn64`, 0.75 test accuracy, Type-II MLE):

```bash
python experiments/train_backbone.py --objective edl --arch cnn64 --epochs 12 --anneal 6
python experiments/run_edl_pilot.py --n-samples 1000
python experiments/run_calibration.py --n-samples 2000      # ECE / NLL / Brier
```

```text
score                    SVHN            CIFAR-100
MSP                      0.838 / 0.714   0.758 / 0.672
energy                   0.839 / 0.714   0.759 / 0.672
vacuity K/S(alpha)       0.839 / 0.714   0.758 / 0.672
post-hoc vacuity         0.839 / 0.714   0.759 / 0.672     (all lam in [0.01, 1])
p* (model's own)         0.422 / 0.933   0.418 / 0.898     (lower-is-ID; 0.578 oriented)
```

Detection is a tie on this backbone (Δ ≤ +0.001), and the solver reproduces the
network's own geometry to `Spearman(S*, S(alpha)) = 0.9996`, because the
evidential objective is the functional the solver enumerates. Calibration is
worse than doing nothing (ECE 0.30 raw → **0.04** with temperature scaling, 0.33
with the geometric predictive), for the structural reason in the toolkit section
above: the geometry only flattens, while this network (mean top probability 0.42
at 73% accuracy) needs sharpening.

The controlled comparison is the cross-entropy twin on the *same* trunk
(`--objective ce`, 0.854 test accuracy vs 0.746 for EDL — the evidential
objective costs 11 points at fixed capacity). There the toolkit **does** win:

```text
score                 SVHN            CIFAR-100
MSP                   0.811           0.792
energy                0.681           0.803
post-hoc vacuity      0.852           0.821     (lam = 0.01, decays with lam)
post-hoc p*           0.819           0.775
```

+0.041 / +0.019 over the best baseline, reproducible from the cached logits,
and inside pooled-MSP deciles the vacuity AUROC is 0.51–0.89 (mean 0.72), i.e.
the score uses the *tail* of the softmax rather than rescaling the maximum.
A second initialization (seed 43, 0.861 test accuracy) repeats it:
+0.040 / +0.015. So the honest scope of the claim is "CE classifiers with an
unsaturated softmax tail", not "evidential classifiers".

**Pilot 4** then asked whether the effect is predictable from `mean p*` (tail
occupancy, label-free) and whether it survives a stronger comparator than MSP.
It does not, in the form advertised: against **entropy** the solver's gain on the
weak CE trunk is +0.023 / +0.010 (seed 42, `lam = 0.01`), not +0.041 / +0.019 —
MSP was simply the weakest baseline. What does survive is **aggregation**: the
rank-Gaussian sum of Mahalanobis + entropy + vacuity beats every single detector
in 7 of 8 (backbone × OOD) cells (+0.010 … +0.092, paired bootstrap), including
the evidential head, and loses only on ResNet-18 / CIFAR-100 (−0.014 vs energy).
Pre-registration, all four backbones, both λ and the verdicts (H1 failed on
magnitude, H2 2/3, H3 failed as written, H4 confirmed): `docs/pilot_notes.md`,
`experiments/run_tuf.py`, `experiments/tuf_results.json`.

**Pilot 5** closes the last gap, the one a reviewer would open first: the
comparison against modern *feature-space* detectors — kNN (Sun et al., 2022),
ReAct (2021), ASH (2023) and relative Mahalanobis (2021). They need no extra
training: `src/baselines.py` computes them from the cached features plus the
checkpoint's head weights, and `run_tuf.py --baselines` refuses to score
anything unless the head applied to the cached features reproduces the cached
logits (`max|Δ| = 1.3e-05`).

```text
AUROC, lam = 0.1        SVHN                          CIFAR-100
                 s42    s43    EDL    ResNet-18   s42    s43    EDL    ResNet-18
u               0.827  0.856  0.842    0.872      0.811  0.809  0.763    0.870
kNN(k=10)       0.991  0.979  0.970    0.914      0.802  0.805  0.793    0.878
D+H+u           0.955  0.946  0.939    0.948      0.827  0.825  0.777    0.859
kNN+H           0.978  0.964  0.968    0.901      0.836  0.833  0.801    0.878
```

`kNN` beats `u` in 6 of 8 cells (by up to 15.7 points on far-OOD) and `u` adds
nothing on top of the best baseline: `Δ(B+H+u − (B+H)) ≤ 0` in 7 of 8 cells,
with a CI above 0 in none. The fusion `D+H+u` averages 0.885 against 0.891 for
`kNN` — a tie overall that hides a real pattern (it wins by +0.023 … +0.027
near-OOD on weak trunks, loses by 0.031–0.034 on far-OOD in three of four cells,
wins on ResNet-18/SVHN by +0.032, and has a better FPR@95 there: 0.19 vs 0.53).
So the evidential term is a *diagnostic*, not a detector: `mean p*` (2.39 on
`cnn64`-CE vs 0.95 on the EDL head) is the label-free switch that says whether
any tail-based score can work.
Details: `docs/pilot_notes.md` (Pilot 5), `experiments/pilot5_results.json`,
`experiments/report_pilot5.py`.

A third far-OOD set was added after the freeze, to replace the Textures column
the submitted article carries from the PDF (`1 880` DTD test images, same four
checkpoints, same protocol; `docs/pilot_notes.md` §6–8):

```text
AUROC on Textures (extension), lam = 0.1
                 s42      s43      EDL      ResNet-18
u               0.7677   0.7797   0.6825   0.8878
kNN(k=10)       0.9268   0.9245   0.8736   0.9137
D+H+u           0.9199   0.9256   0.8631   0.9298
kNN+H           0.9127   0.9075   0.8462   0.9068
```

The ordering is the same as on SVHN and CIFAR-100 — kNN is the best single
score in 4 of 4 cells and `u` trails it by 2.6–18.7 points — and `u` adds
nothing on top of kNN (`Δ(kNN+H+u − (kNN+H)) ≤ 0` with a CI below 0 in 4 of 4).
The one place where `u` does add is where the baseline is itself weak: `ReAct`
(0.67–0.69) sits below `u` (0.77–0.78) and there `ReAct+H+u − (ReAct+H)` is
`+0.015`/`+0.014`. The *level* is lower than the submitted text implies (kNN
0.87–0.93, not 0.95+), so the rewritten article quotes these numbers. Both
fenced blocks and the tables behind them are re-derived from the JSON by
`python experiments/check_docs_p5.py` (348 cells, run by the test suite).

## Article 2 rewrite (`docs/article2_v2_ru.md`)

The submitted Article 2 is rewritten from measured numbers, not from the PDF:
`docs/article2_v2_ru.md` is the new manuscript and `docs/article2_v2_claims.md`
maps each submitted claim to its measured value or to the reason it was removed
(no PGD generator, no WRN-40-2 checkpoint, no weight sweep).

The tables the PDF reports without a reproducible pipeline are computed from
per-sample scores, which `run_tuf.py --save-scores` dumps (`data/paper2_scores_<tag>.npz`;
`--save-feats` adds the float32 features needed by the KDE check):

* `experiments/report_paper2.py` → `experiments/paper2_tables.json`:
  AUROC inside confidence bins with bootstrap CIs, Spearman on full pools and
  inside bins, the KDE rank correlation over a bandwidth sweep (plus the
  manuscript's PCA-50 + Silverman protocol), FPR@95 and mean signal values;
* `experiments/check_paper_claims.py` re-derives every table of the manuscript
  from that JSON and the four Pilot 5 files, cell by cell (536 numbers,
  0 problems), and runs in the test suite.

Measured headline: the fusion beats every single score in 2 of 12 cells (both
ResNet-18: SVHN +0.0271 [+0.0193; +0.0343], Textures +0.0164 [+0.0122;
+0.0210]), loses to kNN in 6 (7 of 12 overall), and the KDE claim of the PDF
(0.903 on SVHN) turns into −0.087 under the protocol the PDF itself states.

### Section 5.9–5.11: the mechanism behind `mean p*`, its price, and the hybrid with kNN

The diagnostic of the paper is tested as a mechanism, the cost of choosing
fusion weights without OOD labels is measured, the weight of `u` is swept to
explain the FPR@95 deficit, and the equal-weight mean of the fusion and kNN is
measured against kNN with a paired bootstrap (all of it post hoc, hypothesis H8,
as the text says):

```bash
python experiments/run_lambda_sweep.py                   # λ = 0.01…1.0, 4 backbones, ~70 min
python experiments/report_lambda_law.py --check           # ρ, monotonicity, LOO, matched p*
python experiments/report_headroom.py                     # oracle fusion, AUROC(u) certificate, FPR@95
python experiments/run_stability.py                       # table 14: p*, S*, AUROC(u) under noise, ~25 min
python experiments/run_stability.py --check               # fails if the detector or the corpus mean moves
python experiments/run_fusion_probe.py                    # tables 15-16: D + H + w·u and the hybrid, ~25 s
python experiments/run_fusion_probe.py --check            # headroom at w = 0, w = 1 and the hybrid bootstrap
python experiments/plot_lambda_collapse.py --check        # Figure 4
```

The stability matrix is the second most expensive step, and its cost grows with
the size of the active set, so it can be split by backbone and merged
(`run_stability.py --tags <tag> --out /tmp/stab_<tag>.json`, four processes, then
`run_stability.py --merge /tmp/stab_*.json`); the merged artifact is what the
single sequential run would have written, and `docs/article2_v2_verification.md`
records the wall times of the run that produced the committed file.

Artifacts: `experiments/lambda_sweep_results.json`, `law_results.json`,
`headroom_results.json`, `stability_results.json`, `fusion_probe_results.json`
and `docs/figures/article2_fig4_lambda.png`.  The sweep caches `S*` and `p*` per
backbone in `data/lambda_sweep_<tag>.npz`, so reruns are instant.  `--check`
fails when the manuscript's wording outlives the data: pooled ρ below 0.9, a
trajectory that stops being monotone while its span exceeds 0.002 AUROC, a
leave-one-backbone-out prediction below r = 0.8, a stability artifact where
`mean p*` on the ID pool drifts by more than 10 % or AUROC(`u`) by more than
0.01 at σ ≤ 10 %, or a weight sweep that no longer reproduces
`headroom_results.json` at `w = 0` and `w = 1`, or a hybrid block whose mean gain
(+0.0119 AUROC, +0.0190 FPR@95), count of cells with an interval clear of zero
(9 above on AUROC and 3 on the tail, 2 below on each) or per-cell deltas no longer
re-derive from the scores.

### Manuscript, figures and the .docx

`docs/article2_v2_ru.md` and `docs/article2_v2_en.md` (the English metadata
block: title, affiliations, abstract, keywords, references, author bios) are the
single source of the typeset manuscript.  Four commands rebuild the artefacts:

```bash
python experiments/extract_article2_figures.py            # Figures 1-2
python experiments/plot_signal_distributions.py --check   # Figure 3
python experiments/plot_lambda_collapse.py --check        # Figure 4
python experiments/build_article2_docx.py --audit         # docs/article2_v2_ru.docx
```

`plot_signal_distributions.py` draws the 3x3 panel of `D`, `H` and `u` on the ID
and OOD pools and prints in every panel the AUROC of tables 3a--3c, computed by
the paper's own protocol (mean over five 1 000/1 000 draws, seeds 42--46);
`--check` compares the result with `experiments/pilot5_textures_<tag>.json`.

`build_article2_docx.py` uses the submission file as the package template
(styles, numbering, settings, fonts and page geometry are transplanted
untouched), moves the OMML objects of the old equations (1)--(5) and (8) into
the new text as (1)--(6), embeds the four figures and writes a deterministic
zip: a rebuild from unchanged inputs is byte-identical.  `--audit` re-reads the
result and fails if a table cell of the markdown is missing, any of the removed
meta-commentary survived, or the number of equations, figures or references
changed; `tests/test_article2_docx.py` runs the same checks.

## Reproducing the Paper's Tables

### Table 1: Algorithm Validation (Synthetic Data)

```bash
python experiments/run_synthetic.py
```

Compares Algorithm 1 vs L-BFGS-B, multi-start SLSQP and PGD on 1000 random configurations ($K=10$, $\lambda=0.1$). The reference is the **best point found by any method** (Algorithm 1 included), and the first 20 problems are additionally cross-checked against the interval certified solver.

**Expected output:**

```text
Method          Active-set mismatch %  Rel. gap %     Mean ||a - a_ref||
------------------------------------------------------------------------------
Alg. 1 (ours)   0.00                   2.039e-16      1.752e-09
L-BFGS-B        0.00                   1.631e-08      8.736e-05
SLSQP           0.00                   1.426e-12      9.831e-07
PGD             4.98                   4.800e-01      7.442e-01
------------------------------------------------------------------------------
Certified cross-check: 20/20 subsample problems reach the reference objective (interval solver).
```

Honest reading of this table: at $K=10$, $\lambda=0.1$ the active set is recovered by every solver that handles the box constraint properly — SLSQP is essentially exact ($10^{-12}$ relative gap) and L-BFGS-B converges to a point at most $10^{-8}$ away. Only PGD (fixed step size, no line search) misses $\approx 5\%$ of the activity decisions. The $63.8\%$ / $67.4\%$ mismatches reported in release ≤ 1.0 were an artifact of comparing the baselines against the *buggy* exact solver (sentinel `1e9`, see the note above), not a property of the baselines.

Scaling of that statement is checked by

```bash
python experiments/run_active_set_sweep.py
```

which repeats the comparison for $K \in \{10, 50, 100\}$ and $\lambda \in \{0.01, 0.1\}$: SLSQP keeps the exact active set, L-BFGS-B fails to reach the optimum (up to $25/25$ problems) with a relative gap below $10^{-6}\%$.

### Tables 2 & 3: Real-World Logits (Evidence Ceiling)

```bash
python experiments/run_real_logits.py
```

Downloads CIFAR-10 (ID), SVHN, CIFAR-100, Describable Textures (OOD); loads a pretrained ResNet-18 checkpoint; generates adversarial examples via a PGD attack.

**Requirements:** The pretrained checkpoint `cifar10_resnet18.pth` must be present in the repository root. If missing, download it from the Zenodo archive (DOI in the paper).

**This will:**

1. Download OOD datasets (~1 GB total) on first run
2. Load the fixed pretrained ResNet-18 weights
3. Extract logits and run Algorithm 1 on 2000 samples per dataset
4. Generate Table 2 (Evidence Ceiling statistics) and Table 3 (OOD AUROC)

**Expected output (Table 2):**

```text
Type  Bin max(eta)  Fraction  Mean S*   Mean p*   Frac S*>S_crit
-----------------------------------------------------------------
ID    [0.0, 0.6)    4%        16.29     2.08      0.0%
ID    [0.6, 0.9)    9%        17.19     1.55      0.0%
ID    [0.9, 1.0]    87%       19.14     1.00      0.0%
SVHN  [0.0, 0.6)    18%       16.57     2.15      0.0%
SVHN  [0.6, 0.9)    41%       17.10     1.59      0.0%
SVHN  [0.9, 1.0]    42%       18.48     1.00      0.0%
```

Across all bins, $S^*$ never crosses the theoretical threshold $S_{\text{crit}} \approx 19.75$ (0% violation rate), while the active-set size sparsifies as $p^* \to 1$.

**Expected output (Table 3):**

```text
OOD Dataset          MSP       Energy    Vacuity   Delta vs Best
------------------------------------------------------------
SVHN                 0.880     0.880     0.878     -0.001
CIFAR-100            0.865     0.865     0.871     +0.006
Textures             0.882     0.882     0.888     +0.007
Adversarial (PGD)    0.710     0.710     0.713     +0.000
```

### Table 4: Scalability Benchmark

```bash
python experiments/run_scalability.py
```

Wall-clock time comparison (median of 30 random `eta` draws per $K$, $K \in \{10, 50, 100, 500\}$, $\lambda = 0.1$, seed 42, one CPU core, Python 3.11.5, `macOS-14.0-arm64`). `Ratio > 1` means Algorithm 1 is *slower*.
Use `--n-trials`, `--k-values`, `--lam` and `--out` to change the protocol; the JSON artifact is `experiments/scalability_results.json`.

**Measured (replaces the pre-fix numbers 183 ms / "2.0× speedup" / 86%):**

```text
K      Alg.1 (ms)     L-BFGS-B (ms)    Ratio     Acc. (%)   |dS*|      rel. loss gap   p*
----------------------------------------------------------------------------------------------
10        41.10            2.62        15.7x      100.0    9.47e-05      5.93e-11      4.5
50       737.72            9.85        74.9x      100.0    1.41e-04      5.54e-11     16.0
100     2634.16           20.22       130.3x      100.0    2.33e-04      5.72e-11     31.1
500    61146.70          172.90       353.6x       99.9    1.11e-03      4.53e-10    146.7
```

Reading of the columns:

- **Acc.** — share of classes whose active/inactive status matches the exact reference; L-BFGS-B reproduces it exactly in 30/30, 30/30, 29/30 and 19/30 draws, so the claim that baselines mis-identify the active set in 14–35 % of cases does **not** survive the solver fix.
- **|dS\*|** — median $|\sum_i \alpha_i^{\text{L-BFGS-B}} - S^\*|$, i.e. how far the evidence is from the exact one (1.1e-3 at $K=500$ on $S^\* \approx 500$, i.e. $\sim 2\cdot10^{-6}$ relative — invisible to vacuity $u = K/S^\*$, but a real gap for certification).
- **rel. loss gap** — relative objective difference; median below $5\cdot10^{-10}$ in every cell (max $3.1\cdot10^{-9}$ at $K=500$).
- **p\*** — mean active-set size of the exact solution, which is why the cost grows faster than $K$: the per-face root-finding gets more iterations as $p^\*$ grows.

Two consequences for the paper: (i) the exact path is a *reference/certifier*, not a faster solver; (ii) the interval-certified path (`src.certified.solve`) costs 1.13–1.42 s per sample at $K=10$ versus 41 ms for the float enumeration, and returned identical $S^\*$, $p^\*$ and $\alpha$ (max $|\Delta\alpha| \le 1.2\cdot10^{-13}$, no certificate flags) on the three cross-checked samples.

### Statistical Verification (Bootstrap + Sensitivity)

```bash
python experiments/verify_table_3.py
```

Multi-level verification of Table 3 results:

- **Level 1:** Metric correctness on synthetic data with known ground truth
- **Level 2:** Validation on real data (CIFAR-10 ID vs SVHN OOD)
- **Level 3:** Bootstrap confidence intervals (1000 iterations, 95% CI)
- **Level 4:** Hyperparameter sensitivity ($\lambda \in \{0.01, 0.05, 0.1, 0.5, 1.0\}$)

**Expected output:**

```text
level_1: [PASS]
level_2: [PASS]
level_3: [PASS]
level_4: [PASS]

ALL CHECKS PASSED!
Table 3 is correct and statistically significant.
```

### Symbolic Verification of $E \equiv 0$

```bash
python experiments/verify_E_zero.py
```

Symbolically verifies the algebraic cancellation of the coefficient $E$ at $1/S$ in the asymptotic expansion of $g_p'(S)$ (Lemma: Asymptotic Strict Monotonicity), confirming the $O(1/S^2)$ convergence rate.

## Repository Structure

```text
edl-optimizer/
├── README.md                    # This file
├── LICENSE                      # MIT License
├── CITATION.cff                 # Citation metadata
├── requirements.txt             # Pinned Python dependencies
├── cifar10_resnet18.pth         # Pretrained ResNet-18 checkpoint
├── src/
│   ├── __init__.py
│   ├── core.py                  # Mathematical core (theta, h, g_p, KL)
│   ├── solver.py                # Algorithm 1: Hybrid Compact-Core Newton
│   ├── rigorous.py              # Interval arithmetic + polygamma enclosures
│   ├── certified.py             # Certified face enumeration (solve/verify)
│   ├── metrics.py               # OOD + calibration metrics (MSP, Energy, AUROC, ECE/NLL/Brier)
│   ├── posthoc.py               # Training-free toolkit (S*, p*, lambda scaling)
│   ├── baselines.py             # Feature-space comparators (kNN, ReAct, ASH, RMD)
│   └── utils.py                 # Reproducibility utilities (seed fixing)
├── tests/                       # pytest suite (certified solver, float solver, rigorous intervals)
├── experiments/
│   ├── run_synthetic.py         # Table 1: Algorithm validation
│   ├── run_real_logits.py       # Tables 2 & 3: Evidence Ceiling + OOD
│   ├── run_pilot.py             # Pilot: p*/lambda toolkit on real logits
│   ├── train_backbone.py        # Trains the cnn64/resnet18 backbone (EDL or CE)
│   ├── run_edl_pilot.py         # Pilot on an evidential backbone (detection)
│   ├── run_calibration.py       # Pilot on the calibration axis (ECE/NLL/Brier)
│   ├── run_tuf.py               # Pilot 4: pre-registered fusion / tail-occupancy test
│   ├── report_pilot5.py         # Pilot 5: tables + H5/H6/H7 verdicts from the JSON
│   ├── check_docs_p5.py         # Audits every Pilot 5 number quoted in docs/README
│   ├── report_paper2.py         # Article 2: stratified AUROC, Spearman, KDE, FPR@95
│   ├── check_paper_claims.py    # Audits every Article 2 table against the artefacts
│   ├── run_scalability.py       # Table 4: Scalability benchmark
│   ├── verify_table_3.py        # Multi-level statistical verification
│   └── verify_E_zero.py         # SymPy symbolic check (E = 0)
└── data/                        # Created automatically (datasets, cached logits)
```

## Key Mathematical Functions

All functions below use the **exact polygamma formulation** (no logarithmic surrogates). Here $\psi(x)$ denotes the digamma function and $\psi^{(n)}(x)$ the polygamma functions.

### Threshold Function $\theta(S)$

$$
\theta(S) = \frac{1}{S} - \lambda\,(S-K)\,\psi'(S)
$$

Strictly decreasing for $S > K$; satisfies $\theta(S) \to -\lambda$ as $S \to \infty$. The critical threshold $S_{\text{crit}}$ is the unique root of $\theta(S) = 0$.

```python
from src.core import theta_exact
theta = theta_exact(S=15.0, lam=0.1, K=10)
```

### KKT Function $h(\alpha;\,\eta)$

$$
h(\alpha;\,\eta) = \frac{\eta}{\alpha} - \lambda\,(\alpha-1)\,\psi'(\alpha)
$$

Strictly decreasing in $\alpha$ for any $\eta > 0$, with boundary value $h(1;\,\eta) = \eta$. The KKT conditions read $h(\alpha_j;\eta_j) = \theta(S)$ for active classes ($\alpha_j > 1$) and $\eta_j \le \theta(S)$ for inactive ones.

```python
from src.core import h_exact
h_val = h_exact(alpha=2.5, eta=0.7, lam=0.1)
```

### Self-Consistency Function $g_p(S)$

$$
g_p(S) = S - (K-p) - \sum_{i \in \mathcal{A}} \alpha_{(i)}\big(\theta(S)\big),
$$

where $\alpha_{(i)}(\theta)$ is the unique root of $h(\alpha;\eta_{(i)}) = \theta$ on $[1,\infty)$ and $\mathcal{A}$ is the active set of size $p$. The optimal $S^*$ on a given face satisfies $g_p(S^*) = 0$.

```python
from src.core import compute_g_p
import numpy as np
eta_sorted = np.array([0.7, 0.2, 0.05, 0.03, 0.02])
g_val = compute_g_p(S=10.0, eta_sorted=eta_sorted, p=3, lam=0.1, K=5)
```

### Derivatives $\theta'(S)$ and $h'_\alpha$

$$
\theta'(S) = -\frac{1}{S^2} - \lambda\big[\psi'(S) + (S-K)\,\psi''(S)\big]
$$

$$
h'_\alpha(\alpha;\,\eta) = -\frac{\eta}{\alpha^2} - \lambda\big[\psi'(\alpha) + (\alpha-1)\,\psi''(\alpha)\big] < 0
$$

These drive the reduced Hessian $H_{\text{act}} = D + \theta'(S)\,\mathbf{1}\mathbf{1}^T$ and the SOSC check $g_p'(S^*) > 0$.

```python
from src.core import theta_prime, h_prime
dtheta = theta_prime(S=15.0, lam=0.1, K=10)
dh = h_prime(alpha=2.5, eta=0.7, lam=0.1)
```

### KL Divergence $\mathrm{KL}(\mathrm{Dir}(\alpha) \| \mathrm{Dir}(\mathbf{1}))$

$$
\mathrm{KL}\big(\mathrm{Dir}(\alpha) \,\|\, \mathrm{Dir}(\mathbf{1})\big) = \ln\Gamma(S) - \sum_{k=1}^{K} \ln\Gamma(\alpha_k) - \ln\Gamma(K) + \sum_{k=1}^{K} (\alpha_k - 1)\big(\psi(\alpha_k) - \psi(S)\big)
$$

```python
from src.core import kl_dirichlet
kl = kl_dirichlet(alpha)
```

### Vacuity (Epistemic Uncertainty)

$$
u(\eta) = \frac{K}{S^*(\eta)}
$$

Higher vacuity indicates greater epistemic uncertainty (more likely OOD).

```python
from src.metrics import compute_vacuity
vac = compute_vacuity(S, K)
```

## Reproducibility

All experiments are fully reproducible with a fixed random seed (`seed=42`) across Python, NumPy, and PyTorch, with deterministic cuDNN operations enabled (`torch.backends.cudnn.deterministic=True`). The ResNet-18 backbone weights are fixed and provided as a checkpoint; no on-the-fly training is performed during evaluation. Adversarial examples are generated with a deterministic PGD start. All data loaders use deterministic ordering (`shuffle=False`).

Wall-clock timings are hardware-dependent; the Table 4 *ratio* (compiled L-BFGS-B faster than exact enumeration in every cell, by 16× at $K=10$ and 354× at $K=500$) is far outside the run-to-run spread reported there, so it is stable across machines. Timings published before the solver fix (`183 ms` at $K=500$, "2.0× speedup", "86% L-BFGS-B accuracy") were produced by the buggy sentinel implementation and are superseded by `experiments/scalability_results.json`. Generating `figures/Fig3` re-runs the same benchmark with $K$ up to 500 and therefore needs half an hour of CPU time on the fixed solver.

### Reproducing the Paper's Figures

```bash
python experiments/generate_figures.py
```
Generates publication-quality vector graphics (PDF) for Figures 1, 2, and 3.

- Fig. 1: Self-consistency functions $g_p(S)$ illustrating the thresholding structure.
- Fig. 2: Evidence Ceiling effect on 5000 synthetic logits.
- Fig. 3: Wall-clock time scalability benchmark.

```bash
python experiments/analyze_figures.py
```

Prints detailed numerical data, KKT admissibility checks for Fig. 1 roots, and exact median timings used in Table 4.




## Citation

If you use this code, please cite:

```bibtex
@article{Ozerov2026EDLGeometry,
  title   = {Geometry of Regularized Dirichlet Likelihood:
             Structural Theorem, {SOSC} Characterization,
             and Certified Face-Enumeration Algorithm},
  author  = {Ozerov, Danila and Bogomolov, Alexey and Kushnikov, Vadim },
  journal = {Machine Learning},
  year    = {2026},
  note    = {to appear}
}

@dataset{Ozerov2026EDLData,
  author       = {Ozerov, Danila and Bogomolov, Aleksey and Kushnikov, Vadim},
  title        = {{Supporting Data and Code for: Geometry of Regularized Dirichlet Likelihood}},
  month        = sep,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.22075826},
  url          = {https://doi.org/10.5281/zenodo.22075826}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.

## Contact

Questions? Open an issue or email ozerov-danil@yandex.ru.

## Troubleshooting

### Pretrained weights not found

If you see `Reproducibility Error: Pretrained weights 'cifar10_resnet18.pth' not found`, download the checkpoint from the Zenodo archive linked in the paper and place it in the repository root.

### CUDA out of memory

Reduce batch size in `run_real_logits.py`:

```python
BATCH_SIZE = 64  # instead of 128
```

### Import errors

Make sure you run scripts from the repository root:

```bash
cd edl-optimizer
python experiments/run_synthetic.py
```
