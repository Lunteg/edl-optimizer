# Revision notes — release 1.1

This file records what was wrong in release ≤ 1.0, how it was fixed, and
which numbers have to be replaced in the manuscripts. Mathematical
statements (Theorems 1–3, propositions, the $E \equiv 0$ identity) are not
affected: the defect lives in the implementation of the solver, not in the
analysis. Every numerical table is affected.

## 1. The defect

`src/core.compute_g_p` returned the sentinel `1e9` as soon as one class on
a face satisfied `alpha <= 1`:

```python
alpha_i = solve_alpha_for_theta(eta_sorted[i], theta_S, lam)
if alpha_i <= 1.0 + 1e-9:
    return 1e9          # <-- sentinel, not a value of g_p
```

`solve_alpha_for_theta` already enforces the box constraint and returns
exactly `1.0` for an inactive class, so this branch fired precisely on the
faces where the box constraint becomes active — the region that carries
the active-set information. Because the sentinel is **positive**, `g_p`
had the same sign at both ends of the bracket and the face was skipped
silently: no exception, no flag, just a missing candidate.

Two consequences:

1. **Wrong optimum on partially active faces.** For the fixture in
   `tests/test_certified.py` only `p = 1` was reported although `p = 3`
   attains a strictly smaller loss. At `K = 500` the sentinel destroyed
   473 of 500 faces.
2. **Inflated `p*` even after the sentinel is removed.** On a degenerate
   face (some "active" classes clamped back to `alpha = 1`) `g_p = 0` has
   the same root as on the true face, so the reported index was too
   large: for one $K=10$ input the objective matched the certified
   optimum exactly ($L = 2.1013968394$) while `p*` was reported as 10
   instead of 5.

## 2. The fix

* `src/core.compute_g_p` and `src/core.compute_g_p_prime` use the
  continuous extension: inactive classes contribute `max(1, alpha_i) = 1`
  to the sum and nothing to the derivative. No sentinel.
* `src/solver.algorithm_1_exact` reports `p* = #{i : alpha_i > 1}` (the
  effective active-set size) instead of the face index.

## 3b. Second defect: the energy score was a rescaled MSP

`src/metrics.compute_energy` subtracted the per-sample maximum before the
log-sum-exp and did **not** add it back:

```python
logits_shifted = logits - logits.max(axis=1, keepdims=True)
log_sum_exp = np.log(np.sum(np.exp(logits_shifted / T), axis=1))
return -T * log_sum_exp          # = E(x) + max_k z_k(x), not E(x)
```

Because the offset depends on the sample, the result is not the energy of
Liu et al. but a monotone function of the maximum logit. Measured on the
CIFAR-10 vs SVHN logits (1000 samples each, `cifar10_resnet18.pth`):

| score | AUROC |
|---|---|
| MSP | 0.8788 |
| energy, old implementation (higher = ID) | 0.8788 (identical ranking, `corr = 0.993`) |
| energy, fixed (lower = ID) | 0.8620 (`corr = -0.649` with MSP) |

The fixed version uses `scipy.special.logsumexp`, which is stable and
returns the exact value; call sites now pass `higher_is_id=False`.
Consequence for the manuscripts: every "Energy" column must be rerun, and
the energy column of the old Table 3 was effectively a duplicate of MSP.

## 3c. Verification

| Check | Result |
|---|---|
| `pytest tests/ -q` | 120 passed, 4 skipped |
| float vs interval solver, `K ∈ {5, 10}`, `conc ∈ {0.1, 0.5, 2}`, `lam ∈ {0.01, 0.1, 0.5, 2}` | 48/48 problems agree on `p*`, `S*` and `L` (rel. 1e-7) |
| Table 1 subsample certified with `src.certified.solve` | 20/20 reach the reference objective |
| Regression tests for the defect | `tests/test_solver.py` (`g_p` negative at the face lower bound, every face bracketable, no jump larger than 1) |

Reference values in the tests come from `scipy.optimize.brentq`/SLSQP and
from the interval solver, never from the float code under test.

## 4. Table 1 (synthetic, $K=10$, $\lambda=0.1$, 1000 configurations)

Reference = best point found by any method; `Alg. 1` is one of the
candidates, so its gap is 0 by construction when it is the best.

```text
Method          Active-set mismatch %  Rel. gap %     Mean ||a - a_ref||
Alg. 1 (ours)   0.00                   2.039e-16      1.752e-09
L-BFGS-B        0.00                   1.631e-08      8.736e-05
SLSQP           0.00                   1.426e-12      9.831e-07
PGD             4.98                   4.800e-01      7.442e-01
Certified cross-check: 20/20
```

**The old numbers (63.8% / 67.4% active-set mismatch) were artifacts.**
They were computed against the buggy solver, which returned a wrong
activity pattern on exactly the faces the baselines resolve correctly.
With the fixed reference, both L-BFGS-B and SLSQP recover the active set
at this operating point; only PGD fails. Sweep
`experiments/run_active_set_sweep.py`:

```text
K=10   lam=0.01  mean p*=7.2  | L-BFGS-B: worse 23/25, gap 1.06e-06%, mismatch 0.00%
                                SLSQP:    worse  1/25, gap 1.27e-08%, mismatch 0.00%
K=10   lam=0.1   mean p*=5.7  | L-BFGS-B: worse  3/25, gap 2.18e-08%, mismatch 0.00%
                                SLSQP:    worse  0/25, gap 9.12e-13%, mismatch 0.00%
K=50   lam=0.01  mean p*=29.7 | L-BFGS-B: worse 25/25, gap 4.18e-07%, mismatch 0.00%
                                SLSQP:    worse  0/25, gap 7.38e-10%, mismatch 0.00%
K=50   lam=0.1   mean p*=23.4 | L-BFGS-B: worse  5/25, gap 1.67e-08%, mismatch 0.00%
                                SLSQP:    worse  0/25, gap 3.70e-11%, mismatch 0.00%
K=100  lam=0.01  mean p*=55.3 | L-BFGS-B: worse 25/25, gap 3.95e-07%, mismatch 0.04%
                                SLSQP:    worse  0/25, gap 7.14e-10%, mismatch 0.00%
```

Defensible claims that survive:

* the returned point is *certified* (KKT + SOSC + absence of further
  roots), which none of the baselines provides;
* L-BFGS-B systematically stops before the optimum for small $\lambda$
  (25/25 problems at $\lambda = 0.01$), although the objective gap is
  below $10^{-6}\%$;
* PGD without line search does lose activity decisions (≈5% at
  $K=10$);
* the exact enumeration is the only method that yields a *certificate*.
  Its cost is the price: 41 ms → 61 s for $K=10 \to 500$ (≈$K^{1.9}$, see
  5c), so it is a reference/certifier, not a drop-in replacement for
  L-BFGS-B; the λ-dependence of its runtime has not been measured.

Claims that do **not** survive and must be reworded:

* "standard solvers fail to identify the active set" — false for SLSQP on
  these inputs at $K \le 100$;
* anything derived from comparing against the buggy solver, i.e. the
  63.8%/67.4% figures, the "100% accuracy" row (it was a
  self-comparison) and the boundary-deviation column (no independent
  reference).

## 5. Pending recomputation

| Table | Content | Status |
|---|---|---|
| 1 | synthetic validation | **recomputed** (above) |
| 2 | evidence ceiling on real logits | **recomputed** (λ = 0.1, 1000 samples, CIFAR-10 / SVHN / CIFAR-100, plus DTD test as a descriptive extension; adversarial still pending) |
| 3 | OOD AUROC / FPR@95 | **recomputed** (same sets, full λ sweep in `docs/pilot_notes.md`; Textures extension in §6–8) |
| 4 | scalability | **recomputed** (`experiments/run_scalability.py` → `experiments/scalability_results.json`): exact enumeration is 16×–354× *slower* than L-BFGS-B and the active set matches in 99.6–100 % of classes; see 5c |

### 5b. What the recomputed evidence-ceiling statistics look like

λ = 0.1, K = 10, 1000 samples per set, fixed solver. `S_crit = 19.749`.

| quantity | ID | SVHN | CIFAR-100 | manuscript (ID / SVHN / C-100) |
|---|---|---|---|---|
| mean `S*` | 19.02 | 18.27 | 17.90 | — |
| mean vacuity `K/S*` | 0.526 | 0.547 | 0.559 | 0.532 / 0.570 / 0.589 |
| mean `p*` | 1.53 | 2.78 | 3.12 | (was inflated by the face index) |
| share of `S* > S_crit` | 0% | 0% | 0% | — |

The *levels* move by 2–5% (the sentinel mattered less for the mean than for
the tails); the discriminative ordering moves materially, mostly because
the energy baseline was broken (see 3b) and because `p*` was inflated.

AUROC at λ = 0.1: vacuity 0.877 (SVHN) / 0.872 (CIFAR-100), `p*` 0.854 /
0.840, MSP 0.879 / 0.862, fixed energy 0.862 / 0.878.

Numbers in the second article (Russian version, `docs/Статья_2_*.pdf`)
that depend on `p*`, `S*` or `vacuity` must be taken from the rerun, not
from the submitted PDF.

### 5c. Table 4 (scalability) after the fix

`experiments/run_scalability.py`, λ = 0.1, seed 42, 30 random `eta` draws per
`K`, one CPU core, Python 3.11.5, `macOS-14.0-arm64`. Full artifact:
`experiments/scalability_results.json`. All cells were measured on the same
machine in one uninterrupted run; the only overlap was a 6-second
certificate cross-check during the `K = 500` phase, whose IQR (58.6–64.8 s)
shows no inflated draws.

| K | Alg. 1 median (IQR), ms | L-BFGS-B median (IQR), ms | ratio | active-set acc. | exact active set | median dS* (max) | median rel. loss gap (max) | mean p* (max) |
|---|---|---|---|---|---|---|---|---|
| 10 | 41.1 (38.7–43.5) | 2.6 (2.5–2.8) | 15.7× | 100.0 % | 30/30 | 9.5e-5 (1.1e-3) | 5.9e-11 (2.3e-9) | 4.5 (6) |
| 50 | 737.7 (686.6–820.7) | 9.8 (9.8–11.4) | 74.9× | 100.0 % | 30/30 | 1.4e-4 (5.1e-4) | 5.5e-11 (9.6e-10) | 16.0 (22) |
| 100 | 2634.2 (2497.4–2727.2) | 20.2 (18.6–20.3) | 130.3× | 100.0 % (min 99.0) | 29/30 | 2.3e-4 (1.0e-3) | 5.7e-11 (1.1e-9) | 31.1 (42) |
| 500 | 61146.7 (58640.2–64812.7) | 172.9 (151.7–187.7) | 353.6× | 99.9 % (min 99.6) | 19/30 | 1.1e-3 (6.4e-3) | 4.5e-10 (3.1e-9) | 146.7 (188) |

`dS* = |sum(alpha_L-BFGS-B) − S*|`; the "exact active set" column counts draws
in which L-BFGS-B reproduced the activity pattern class-by-class.

Observed scaling is `t(K) ∝ K^1.87` between `K = 10` and `K = 500`; the
per-face cost rises from 4.1 ms to 122 ms because the root search on each face
needs more Newton iterations as `p*` grows (mean 4.5 → 146.7). The pre-fix code
was fast precisely because it skipped part of that search.

Reference cross-check: `src.certified.solve` on three `K = 10` draws reproduces
`S*`, `p*` and `alpha` to machine precision (`max|Δalpha| ≤ 1.2e-13`, no
certificate flags) and costs 1.13–1.42 s per sample against 40 ms for the
float enumeration. `algorithm_1_exact` is therefore a valid *reference* for
the accuracy column, and the interval path is ≈30× its cost already at
`K = 10`.

Reproducibility spot-check: re-running `K = 10` with `--n-trials 3` (the first
three draws of the same stream) gives 40.5 ms instead of 41.1 ms, ratio 14.4×
instead of 15.7×, accuracy 100 %, i.e. run-to-run noise is a few per cent while
the ratio stays two orders of magnitude away from 1.

What the recomputed table supports and what it kills:

* **Supported** — the exact enumeration is certified; L-BFGS-B is not.
* **Refuted** — "Alg. 1 is faster than compiled L-BFGS-B" (the pre-fix
  `2.0×`/`2.1×` speedup at `K = 500`, 183 ms): with the fixed solver it is
  354× *slower* (61 s).
* **Refuted** — "baselines identify the active set in only 64–86 % of cases":
  with a correct reference the per-class accuracy is 99.6–100 % and the
  activity pattern is reproduced exactly in 19–30 of 30 draws. The old
  figures were a self-comparison against the buggy solver.
* **Refined** — the L-BFGS-B evidence differs from `S*` by at most 6.4e-3
  (median 1.1e-3 at `K = 500`, ≈2e-6 relative), which is invisible in
  `u = K/S*` but real for certification; the objective gap never exceeds
  3.1e-9 relative.
* **Not tested here** — the claim that the runtime "does not depend on the
  conditioning of the box constraint": only `K` was varied, λ was fixed at
  0.1, so λ-dependence of the runtime is unmeasured.

## 6. Consequences for the second article (unsubmitted version)

The submitted text contains statements that this defect invalidates; they
must be reworded, not just re-numbered:

| Location | Current text | Problem |
|---|---|---|
| §«Верификация комплекса», item (2) | «активное множество определяется с точностью 100 %, базовыми методами — в 64–86 % случаев» | both figures come from the buggy reference; with the fixed solver SLSQP matches the active set on 25/25 problems at `K ≤ 100` and Table 4 gives 99.6–100 % per-class agreement for L-BFGS-B up to `K = 500` (exact activity pattern in 19–30 of 30 draws), so the honest statement is about L-BFGS-B stopping early for small λ and about PGD losing ≈5 % of decisions — not about the solvers failing to find the set |
| §«Вычислительная сложность» + Table 4 | «алгоритм быстрее скомпилированного L-BFGS-B, до 2,1× при `K = 500`» (183 ms против 372 ms) | measured after the fix: 61.1 s against 0.17 s at `K = 500` (354× *slower*), 16× at `K = 10`, cost growing ≈`K^1.9`; reword to "certified, but 10²–10³× more expensive than L-BFGS-B", note that the interval certificate costs another ≈30× already at `K = 10`, and regenerate `figures/Fig3` (now ≈30 min of CPU) |
| §«Вычислительная сложность» / method section | «`S*` — суммарное свидетельство, вычисленное сертифицированным алгоритмом» | the pipeline called `algorithm_1_exact` (float, buggy), never `src.certified.solve`; either run the certified path (≈1–2 s per sample) or say "exact face enumeration" |
| Table 2, «Пустотность» column | `u = K/S*` values 0.532 / 0.570 / 0.589 / 0.593 / 0.569 and the derived band «[0,53; 0,59], размах 0,061» | `S*` is the quantity the sentinel corrupted; the band has to be recomputed before the Evidence-Ceiling corollary is quoted |
| Tables 3a/3b, 4–9 | AUROC/FPR/correlations where `u` enters the aggregation | shift with `u`; the ranking conclusions may survive, the absolute values will not |

Recommended implementation note for the resubmission is drafted in
`src/certified.py` (module docstring) and in the README: state the defect,
the fix, the affected quantities, and that theorem statements are
unchanged.

### 6b. The detection claim itself (Pilot 5, 2026-11-29)

The revision above repairs *what the article says about its own solver*. Pilot 5
(`docs/pilot_notes.md`, `experiments/pilot5_results.json`) repairs *what it says
about detection*: the pre-registered comparison against KNN / ReAct / ASH /
relative Mahalanobis on the same four backbones.

| claim in the submitted text | after Pilot 5 |
|---|---|
| "the post-hoc vacuity improves OOD detection by 2–4 AUROC points" | against entropy the gain is **+0.4–0.9 points** on the two CE trunks, ≈ 0 on the EDL head, and **−0.1 points** on ResNet-18/SVHN (all with bootstrap CIs) |
| "the triple aggregation beats every single detector in 7 of 8 cells" | true against `MSP`/`Energy`/`H`/`D`, **false against kNN**: `D+H+u` averages 0.885 vs 0.891 for kNN over the eight cells, winning only where kNN itself is at 0.80 (near-OOD, weak trunk, +0.023…+0.027) and losing by 0.031–0.034 on far-OOD in three of four cells (+0.032 on ResNet-18) |
| "the evidential term is a component of the detector" | **withdrawn.** `B+H+u − (B+H)` is ≤ 0 in 7 of 8 cells (CI above 0 in none); `u` is a monotone function of the tail and adds nothing a feature-space detector lacks |
| "the method is competitive with the state of the art" | replaced by a *boundary*: within ±3 points of kNN, better FPR@95 on ResNet-18/SVHN (0.19 vs 0.53), worse AUROC almost everywhere else |
| "it also improves detection on Textures" | **not reproduced at the reported level.** On DTD test (1 880 images) kNN reaches 0.874–0.927 and `u` 0.683–0.888, i.e. `u` is 2.6–18.7 points *behind* kNN; `u` adds nothing on top of kNN (Δ ≤ 0, CI below 0 in 4/4) and adds only where the baseline is broken (`ReAct` at 0.67–0.69, i.e. below `u`: +0.015/+0.014 with a CI above 0). Extension cells are descriptive and do not re-open the 8-cell rule |

Extension, registered after the freeze (`docs/pilot_notes.md` §6–8, run
2026-11-29): Textures is scored for all four backbones in a separate artifact,
the eight frozen cells reproduce to the digit, and the source of every number
quoted here is auditable with `python experiments/check_docs_p5.py`.

The rewritten manuscript is `docs/article2_v2_ru.md`, with the claim-by-claim
map in `docs/article2_v2_claims.md`. Its tables are produced by
`experiments/report_paper2.py` from the per-sample dumps
(`run_tuf.py --save-scores`) and audited cell by cell by
`experiments/check_paper_claims.py` (536 numbers). Three findings of the rewrite
are new relative to the paragraphs above: the stratified table reproduces the
*shape* of the submitted claim (`u` collapsing in the low-confidence bin) but
not its levels, the Spearman table contradicts the submitted 0.4–0.7 range
(`D` is uncorrelated with the output scores: −0.401…+0.266), and the KDE rank
correlation of 0.903 on SVHN becomes −0.087 under the protocol the submitted
text itself states (PCA→50, Silverman bandwidth).

What remains the article's own contribution, and should carry the abstract:
the certified exact solution (with the honest cost from §5c: 15.7×–353.6×
slower than L-BFGS-B) and the label-free applicability readout `mean p*`
(2.39 on `cnn64`-CE vs 0.95 on the EDL head) that predicts — before seeing any
OOD data — whether *any* tail-based score can work. The rewritten claim is
therefore a **certified tool plus a measured map**, not a detector that wins.

## 7. Third finding: the post-hoc family only flattens (affects both articles)

The pilots (`docs/pilot_notes.md`) give a *scoped* verdict, and the trained
`cnn64` twin (identical trunk, 12 epochs, only the objective differs) is what
makes it interpretable:

| backbone (accuracy) | SVHN: best baseline → vacuity | CIFAR-100 |
|---|---|---|
| ResNet-18, CE (0.92) | 0.879 → 0.870 | 0.878 → 0.878 |
| `cnn64`, CE, seed 42 (0.854) | 0.811 → **0.852** | 0.803 → **0.821** |
| `cnn64`, CE, seed 43 (0.861) | 0.834 → **0.874** | 0.804 → **0.819** |
| `cnn64`, EDL (0.746) | 0.839 → 0.839 | 0.759 → 0.758 |

So the score is *not* information-free — it beats MSP/energy by 2–4 points on
the moderately weak CE trunk, in two independent runs, verified independently
and surviving stratification by MSP (within-decile AUROC 0.51–0.89, mean 0.72)
— but it is also *not* a general detector: it loses 0.9 points on a strong
ResNet-18 and is a no-op on an evidential head.

The mechanism behind that pattern is a hard structural property of the solver.
For every row tested (600 rows over two checkpoints × CIFAR-10/SVHN,
`lam ∈ {0.01, 1}`):

```text
max_i alpha*_i / S*  <=  max_i eta_i          (0 / 600 violations)
H(alpha*/S*)         >=  H(eta)               (min ΔH = 0 up to 1e-4)
spearman(max eta, (max pi*)/(max eta)) = -1.000
```

with `ΔH -> 0` as `lam -> 0` (the solution returns to `eta`) and
`ΔH -> log K` as `lam -> inf` (uniform). In other words
`{alpha*(lam)/S*(lam)}` is a one-parameter path from the classifier's own
softmax to the uniform distribution: **the geometry can only remove
confidence, never add it**, and the amount removed is a deterministic function
of the model's confidence. It can therefore re-order samples only through the
*shape of the tail* of `eta` — which is informative precisely for an
unsaturated CE softmax, empty for an EDL head (`alpha_i = 1` on ~90% of
entries) and saturated for a strong ResNet-18.

Consequences that the resubmission must absorb:

* Do **not** claim a detector for evidential models. On an evidential backbone
  the solver reproduces the network's own geometry
  (`spearman(S*, S(alpha)) = 0.9996`, identical `p*` histograms), because the
  EDL/Type-II objective is the functional the solver enumerates: a post-hoc
  solve adds no information to an EDL model by construction.
* The Evidence-Ceiling corollary should be stated as a property of the
  parametrisation, not as an oversight of baselines: with the fixed energy
  baseline, `vacuity` lands on MSP (0.878 vs 0.879 on ResNet-18).
* `p*` is monotone in `S*` and, on an evidential head with one active class per
  sample, a **three-valued** statistic (`0/1/2`); any table that reports `p*`
  AUROC as an independent signal (Table 3b, Tables 4–9) should either include
  the `p*` histogram or drop the row.
* Calibration (`α*/S*` as a recalibration, the A′ direction) is dominated on the
  EDL backbone: ECE 0.335 vs 0.042 for temperature scaling, NLL 1.21 vs 0.86,
  and the family's best member is "do nothing" (`lam -> 0`), because an
  under-confident network needs sharpening, which the family cannot express.
* If the second article wants to keep a detection claim, it has to be scoped:
  "for cross-entropy classifiers with an unsaturated softmax tail", with the
  `cnn64` CE numbers and the ResNet-18/EDL nulls reported side by side.

Wording for the resubmission: the toolkit is an exact, certified solver for the
capacity-regularised Dirichlet problem plus an interpretability statistic
(`p*`, `vacuity`), whose predictive distribution is a *contraction* of the
model's softmax — a tail-shape statistic, not an information-adding
post-processor.


