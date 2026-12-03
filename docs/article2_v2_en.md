# Applicability Diagnostics of Uncertainty Fusion for Out-of-Distribution Detection in Evidential Learning

D.N. Ozerov¹, A.S. Bogomolov¹,², V.A. Kushnikov²

¹ Saratov State University, Saratov, Russia
² Federal Research Center "Saratov Scientific Center of the Russian Academy of
Sciences", Saratov, Russia

Corresponding author: Danila N. Ozerov. E-mail: ozerov-danil@yandex.ru

**Abstract.** In evidential deep learning the vacuity `u = K/S*` is the standard
measure of epistemic uncertainty, yet its dynamic range is bounded from above by
the theorem on the total evidence: on CIFAR-10 the mean value of `u` stays within
the band 0.526–0.563 regardless of the OOD set. The paper proposes (i) a
certified exact solver of the regularized Dirichlet likelihood that returns not
only `S*` but also the size of the active set `p*`, and (ii) a fusion of three
signals — the Mahalanobis distance `D`, the entropy `H` and the vacuity `u` —
after rank normalization on ID data. We show that the ID mean of `p*` separates
the regimes in advance, without any OOD labels: 2.39 for a cross-entropy CNN,
1.53 for ResNet-18 and 0.95 for an evidential head. Measurements on four
checkpoints and three OOD sets (1 880 DTD, 2 000 SVHN and 2 000 CIFAR-100
images) delimit where the fusion applies: it beats every single signal only
where `u` degrades and the feature space remains informative — on ResNet-18
ΔAUROC = +0.0271 [+0.0193; +0.0343] on SVHN and +0.0164 [+0.0122; +0.0210] on
Textures (95 % CI) — and it loses significantly to the k-nearest-neighbour
detector in 6 of 12 cells, including the near-OOD CIFAR-100. The evidential term
adds nothing on top of feature-based detectors: the interval of `B+H+u − (B+H)`
lies above zero in none of the eight pre-registered cells.

Three further measurements pin down the mechanism. First, `λ` is used as an
intervention: with the softmax vectors held fixed, changing `λ` from 0.01 to 1.0
moves `mean p*` and the vacuity increment `Δ(u − H)` together (ρ = 0.949,
n = 20; within trajectories ρ = 0.90 and 1.00), while on the evidential head,
where the contraction is inactive, the effect is absent as predicted. Second,
the vacuity channel is exhausted: the AUROC of `u` equals that of its oracle
monotone map in all 12 cells (0.8190), so no reparametrisation of `u` can add
anything. Third, the price of choosing fusion weights without OOD labels is
measured: the oracle linear fusion of the same four signals gives +0.0138 AUROC
(positive in 12 of 12 cells), so the deficit to the k-nearest-neighbour detector
(0.0037) is 3.7 times smaller than the price of supervision.

A weight sweep then explains the FPR@95 deficit of the paper. Re-weighting the
fusion as `D + H + w·u` degrades the tail monotonically in `w` (0.4156 → 0.4257
→ 0.4373 → 0.4462 → 0.4713 for `w` = 0, 0.25, 0.5, 0.75, 1; mean over the 12
cells) while AUROC peaks in the interior at `w` = 0.5 (0.8967) and is flat over
0.25–1.00, so equal weights sit at the top of the AUROC plateau and at the wrong
end of the tail; the damage is confined to the far-OOD sets (SVHN 0.2261 →
0.3147, Textures 0.3105 → 0.4056) and reverses on CIFAR-100 (0.7101 → 0.6935). A
perturbation test separates what is numerically stable from what is not: on the
six CE configurations the mean of `S*`, and hence `u`, moves by less than 1 %
under a 10 % multiplicative perturbation of the softmax and AUROC(`u`) by at
most 0.0022 over σ ≤ 10 % (0.0015 at σ = 10 %), whereas the per-object count `p*`
flips in 3.5–11.5 % of objects,
because its boundary is the degenerate face `α_i = 1`. On the evidential head,
where 12 % of the ID pool sits exactly on that face, the count is not identified
at all and `mean p*` changes several-fold, while `S*` and `u` stay bounded —
which is why that trajectory serves as a control rather than as a point of the
law. An equal-weight mean of the fusion and Deep kNN, both standardised by the
ID spread, is then the only unlabelled composite that beats kNN: 0.9106 AUROC
against 0.8987 (+0.0119, interval above zero in 9 of 12 cells) and FPR@95 0.3892
against 0.4082, with a tail gain of up to 0.1110; since it exceeds the oracle
fusion of the four signals (0.9088), the residual deficit lies in the kNN
features rather than in the weights, and the price is the feature bank that kNN
already requires. The paper thus delivers a certified tool, a measured
applicability map, and a quantitative bound on what abstaining from OOD labels
costs.

**Keywords:** evidential deep learning; out-of-distribution detection;
uncertainty quantification; certified optimization; Mahalanobis distance;
safety of decision support systems.


## References

1. Sensoy M., Kaplan L., Kandemir M. Evidential deep learning to quantify classification uncertainty // Advances in Neural Information Processing Systems (NeurIPS). 2018. Vol. 31. P. 3179–3190.
2. Malinin A., Gales M. Predictive uncertainty estimation via prior networks // Advances in Neural Information Processing Systems (NeurIPS). 2018.
3. Ozerov D.N., Bogomolov A.S., Kushnikov V.A. Geometry of regularized Dirichlet likelihood: structural theorem, second-order conditions and a certified face-enumeration algorithm // Research Square. 2026. Preprint. DOI: 10.21203/rs.3.rs-10968703/v1.
4. Wu Y., Liu Y., Li X. The evidence contraction issue in deep evidential regression // Proceedings of the AAAI Conference on Artificial Intelligence. 2024. Vol. 38. P. 1–9.
5. Bengs V., Hüllermeier E., Waegeman W. Pitfalls of epistemic uncertainty quantification through loss minimisation // Advances in Neural Information Processing Systems (NeurIPS). 2022. Vol. 35. P. 2887–2900.
6. Hendrycks D., Gimpel K. A baseline for detecting misclassified and out-of-distribution examples in neural networks // International Conference on Learning Representations (ICLR). 2017. P. 1–12.
7. Liu W., Wang X., Owens J., Li Y. Energy-based out-of-distribution detection // Advances in Neural Information Processing Systems (NeurIPS). 2020. Vol. 33. P. 21464–21475.
8. Rakotoarivony L. Multi-method ensemble for out-of-distribution detection // arXiv preprint arXiv:2508.21463. 2025.
9. Lee K., Lee K., Lee H., Shin J. A simple unified framework for detecting out-of-distribution samples and adversarial attacks // Advances in Neural Information Processing Systems (NeurIPS). 2018. Vol. 31. P. 7167–7177.
10. Smirnov A.V., Ponomarev A.V., Shilov N.G., Levashova T.V. Neuro-symbolic artificial intelligence in collaborative decision support systems // Artificial Intelligence and Decision Making. 2022. No. 3. P. 36–50. (In Russ.) DOI: 10.14357/20718594220303
11. Kobrinsky B.A. Trust in artificial intelligence technologies // Artificial Intelligence and Decision Making. 2024. No. 3. P. 3–17. (In Russ.) DOI: 10.14357/20718594240301.
12. Qu J., Li Y., Chen M. Hyper-opinion evidential deep learning for out-of-distribution detection // Advances in Neural Information Processing Systems (NeurIPS). 2024. Vol. 37. P. 1–15.
13. Sun Y., Ming G., Zhu X., Li Y. Out-of-distribution detection with deep nearest neighbors // International Conference on Machine Learning (ICML). 2022. P. 20580–20613.
14. Wang H., Li Z., Feng H., et al. ViM: out-of-distribution with virtual-logit matching // Computer Vision and Pattern Recognition (CVPR). 2022. P. 8921–8930.
15. Hendrycks D., Mazeika M., Dietterich T. Deep anomaly detection with outlier exposure // International Conference on Learning Representations (ICLR). 2019. P. 1–18.
16. Sun Y., Guo C., Li Y. ReAct: out-of-distribution detection with rectified activations // International Conference on Learning Representations (ICLR). 2021.
17. Djurisic N., Bozanic N., Ashok A., et al. Extremely simple activation shaping for out-of-distribution detection // International Conference on Learning Representations (ICLR). 2023.
18. Ren J., Fort S., Liu J., et al. A simple fix to Mahalanobis distance for improving out-of-distribution detection // International Conference on Machine Learning (ICML). 2021.

## About authors

**Ozerov Danila N.** — postgraduate student, Department of Mathematical Cybernetics and Computer Science, Saratov State University named after N.G. Chernyshevsky, Saratov. E-mail: ozerov-danil@yandex.ru. Research areas: artificial intelligence, verification of scientific claims, language models.

**Bogomolov Aleksey S.** — Doctor of Technical Sciences, docent. Primary affiliation: Leading Researcher, Head of the Laboratory for System Analysis and Control, Institute of Precision Mechanics and Control, Saratov Scientific Center of the Russian Academy of Sciences. Secondary affiliation: Professor, Department of Mathematical Cybernetics and Computer Science, Saratov State University named after N.G. Chernyshevsky, Saratov. E-mail: AlexBogomolov@ya.ru. Research areas: critical combinations of events, finite automata, synchronization, probabilistic safety analysis, stress testing, optimization-simulation approach, system dynamics.

**Kushnikov Vadim A.** — Doctor of Technical Sciences, professor. Primary affiliation: Chief Researcher, Head of the Laboratory for Comprehensive Scientific Research, Institute of Precision Mechanics and Control, Saratov Scientific Center of the Russian Academy of Sciences. Secondary affiliation: Professor, Department of Mathematical Cybernetics and Computer Science, Saratov State University named after N.G. Chernyshevsky, Saratov. Research areas: game theory, conflict-controlled systems, safety of complex technical systems, decision support.
