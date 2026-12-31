# Analysis plan (pre-registered)

Study: *When does a quantum branch help a hybrid brain-MRI classifier? Mechanistic
diagnosis and controlled attribution with gated quantum–classical fusion.*

Plan frozen: 13 December 2026, before any Stage 2 run. Changes after this date are
listed at the bottom with a reason and date. The plan document with the literature
review is kept separately; this file is the operational version.

Related work by the same author: Muralidharan, Y., *Do variational quantum layers
and Kolmogorov–Arnold heads help brain-tumour MRI classification? A controlled
data-efficiency study on BRISC 2025*, under review at Quantum Machine Intelligence.
Its per-image predictions motivate H1 and are not re-analysed as results here.

## 1. Data

| Set | Role | Rule |
| --- | --- | --- |
| BRISC 2025 train (5,000) | train + validation | 80/20 stratified, near-duplicate clusters kept whole (pHash, Hamming ≤ 6); one split per seed |
| BRISC 2025 test, clean subset (888) | internal test, **primary** | Official test minus the 112 images that are exact duplicates of a training image (pHash distance 0 or EfficientNet-B0 cosine ≥ 0.99); loaded only in Stage 6 |
| BRISC 2025 test, same-scan excluded (674) | internal test, sensitivity analysis | Clean subset minus test images within pHash distance 4 of a training image (adjacent slices of the same scan) |
| BRISC 2025 test, official (1,000) | internal test, secondary | Reported for comparability with published work |
| BDNeuro-MRI v9 (1,823 of 5,941) | external test, **exploratory** | Only images with no pHash match (≤ 6) to BRISC or the Nickparvar pool and no feature match (cos ≥ 0.99); one per internal cluster |
| PMRAM raw (657 of 1,505) | external test, exploratory | Same rule; no pituitary images survive, so 3-class metrics only |

Training fractions 10/25/50/100% are nested per seed. No patient identifiers exist
in any set; resampling is at image level.

## 2. Models

Numbering as in the plan document: 1 linear, 2 MLP, 3 original VQC, 4 matched
bottleneck, 5 sinusoidal surrogate, 6 classical fusion (AQFN with the circuit
replaced by model 5's branch), 7 AQFN without adaptive scaling/output scaling,
8 AQFN without residual path, 9 AQFN. Ablations: no re-uploading, no entanglement,
fixed 0.5 gate, no output scaling. Models 4–6 are matched to AQFN's trainable
parameter count within 2% (checked by `tests/test_heads.py`; achieved error saved
in each run's `config.json`).

## 3. Selection (Stages 2–3)

- Stage 2a: 48 circuits (width 4/6/8 × depth 1/2/4/6 × 4 encodings), model
  `vqc_plain`, frozen features, fractions 10% and 100%, seeds 0–1.
- Ranking score: mean validation macro-F1 over the four (fraction, seed) cells;
  ties (< 0.002) broken by lower validation NLL, then fewer circuit parameters.
- Stage 2b: top 3 circuits; one-factor sweeps of entanglement, bottleneck d,
  quantum learning rate (same / 1e-2) × initialisation (uniform / near-zero).
- Stage 3: the single best Stage 2b configuration becomes the AQFN circuit; the
  best configuration with `pi_sigmoid` angles and no output scaling becomes the
  "plain VQC" used for H1/H2. Both are written to `configs/selected.json` and
  committed before Stage 4 starts.
- Screening results are never reported as evidence for any hypothesis.

## 4. Hypotheses, comparisons and families

Primary metric: accuracy on the clean BRISC test subset (Section 1), compared with exact McNemar tests
on the 5-seed soft-vote predictions. Holm correction within each family.
α = 0.05 after correction.

| Family | Hypothesis | Stage | Comparisons (each at 10/25/50/100%) | Tests |
| --- | --- | --- | --- | --- |
| F1 | H1 bounded readout | 4 (frozen) | plain VQC + output scale vs plain VQC | 4 |
| F2 | H2 angle saturation | 4 (frozen) | plain VQC adaptive angles vs `pi_sigmoid` | 4 |
| F3 | H3 quantum attribution | 5 (end-to-end) | AQFN vs classical fusion; AQFN vs matched bottleneck; AQFN vs MLP | 12 |
| (F4) | H5 external transfer | 6 | AQFN vs classical fusion on BDNeuro (100% models) — exploratory, not in the primary family | 1 |

Co-primary for F1 and F2: test NLL difference with 95% paired bootstrap CI.

Refutation criteria (fixed):

- H1 refuted if output scaling closes < 25% of the accuracy gap between plain VQC
  and MLP at 10% data **and** its NLL CI includes 0.
- H2 refuted if the saturated-angle fraction (|z| > 3 before sigmoid) is < 5% at
  the best validation epoch, or the F2 tests and NLL CIs show no difference.
- H3 (quantum contribution) supported only if AQFN beats classical fusion in F3
  **and** Q-shuffle lowers AQFN accuracy by ≥ 0.5 pp (bootstrap CI excluding 0).
  A non-significant F3 result is reported as a CI on the difference; the 1 pp
  margin is used only to state whether a practically relevant effect is excluded.
- H4 descriptive: gradient variance of circuit parameters vs width and depth,
  from Stage 2a histories. No test.
- H5: Spearman rank correlation of model accuracies between BRISC test and
  BDNeuro; reported with bootstrap CI. Plus the single F4 test.

## 5. Secondary and descriptive outputs

Balanced accuracy, macro-F1, MCC, macro AUROC, per-class sensitivity/specificity,
ECE (15 bins), Brier, reliability curves, robustness drop under 4 corruptions × 3
severities, gate statistics, linear CKA (q′, c, u), Meyer–Wallach entanglement and
Sim et al. expressibility of the selected circuits, trainable parameters, training
time, inference latency, peak memory, circuit evaluations, gate count and depth.
Simulated circuit cost is never presented as quantum-hardware cost.

## 6. Training protocol

AdamW, cosine schedule to 1e-6, weight decay 1e-3 (0 on circuit parameters),
class-weighted cross-entropy, model selection by validation macro-F1.
Frozen: 40 epochs, batch 64, lr 1e-3. End-to-end: 20 epochs, batch 16, lr 1e-3
for all parameters (backbone included), as for the EfficientNet-B0 models in Study 1. Same budget for every model.

## 7. Changes after freezing

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-13 | Primary internal test = BRISC test minus 112 exact train duplicates; official 1,000 reported as secondary | Stage 1 audit found 106 test images with pHash distance 0 and 109 with feature cosine ≥ 0.99 to a training image (union 112, 101 of them meningioma), despite the dataset's stated deduplication |
| 2026-12-13 | Near-duplicate bins (pHash 1–6, cosine 0.95–0.99) inspected visually (24 random pairs per bin) before any test evaluation; a bin is added to the exclusion only if ≥ 90% of inspected pairs show the same slice | Nearest-neighbour label agreement alone cannot separate duplicates from same-class look-alikes |
| 2026-12-13 | Visual check done (24 random pairs per bin, before any test evaluation). pHash 0: 24/24 identical images, exclusion confirmed. pHash 1–2: 24/24 the same scan but neighbouring slices, not the same slice; pHash 3–4: most pairs the same scan; 5–6: about half; 7–10: a minority. By the rule above no further bin is excluded from the primary subset. A pre-specified sensitivity subset excluding pHash ≤ 4 (674 images) is added | Same-patient overlap between BRISC train and test is widespread and cannot be removed without patient IDs; it is reported as a limitation. Contact sheets are saved in the repo |
| 2026-12-14 | Stage 3 selection (configs/selected.json): 8 qubits × 2 layers, re-uploading, d = 8, **no entanglement**. Because the selected circuit has no entanglement, the "no entanglement" ablation is replaced by "add linear entanglement" (aqfn_entangle) | Pre-registered rule applied unchanged (score 0.915 vs 0.912). A circuit without entanglement is a product of single-qubit circuits and can be simulated classically in linear time; this is reported and makes the classical-surrogate control (H3) especially important |
| 2026-12-14 | (After Stage 4 validation results, before any test evaluation.) Output scaling is followed by the linear map W_q, so it is a reparametrisation, not a new capability: AQFN and AQFN without output scaling gave identical validation scores in 9 of 20 runs. H1 is therefore tested as pre-registered, but the paper states that this intervention changes optimisation only. The Q-swap test is dropped: W_q was trained on circuit outputs, so swapping in another branch without retraining is not interpretable; the trained classical_fusion model is the substitute comparison | Design issue found while checking Stage 4 runs; reported, not hidden |
| 2026-12-14 | Q-shuffle re-run with dataset-wide random batches | First Stage 6a run permuted the branch output only within sequential batches of a class-sorted test set, so shuffled features came from same-class images (accuracy rose under "shuffle" for every model, including the classical control). Results of that run are discarded |
| 2026-12-13 | External sets filtered against BRISC + Nickparvar pool; H5/F4 downgraded to exploratory | 3,235 of 5,941 BDNeuro and 532 of 1,505 PMRAM images are exact pHash matches to BRISC images, so neither set can be described as independent hospital data |
| 2026-12-22 | Two additions after an editor's comments on the earlier controlled study (added after all Stage 5/6 test results were known; reported as post hoc, not pre-registered). (1) **Stage 4b / bounded classical control:** `vqc_plain_bounded` replaces the plain VQC's circuit by a classical layer with the same angle map (π·sigmoid) and the same output range (−1 to 1): per qubit, tanh of a degree-L Fourier series in its angle (10,500 head parameters vs 10,508). 20 frozen runs; plain-VQC runs reused from Stage 4. (2) **Stage 5b / longer schedule:** all Stage 5 models plus `vqc_plain_bounded`, end-to-end, up to 40 epochs with early stopping (patience 8 on validation macro-F1), 140 runs. Test comparisons use the same families, tests and corrections as Stage 5/6 | In Stage 5 the best validation epoch was the final (20th) epoch in 0 % of AQFN runs, 10 % classical fusion, 15 % matched bottleneck, 30 % MLP, 20 % plain VQC and 20 % reference VQC; mean macro-F1 per model changed by at most about 1 pp over the last five epochs. The editor's point that removing a circuit also removes its input rescaling and bounded output is addressed by the bounded control |
| 2026-12-31 | Stage 5b results (post hoc): 140 end-to-end runs, up to 40 epochs with early stopping (patience 8). Best validation epoch was epoch 40 in 3 of 140 runs. All 12 F3 comparisons non-significant (smallest raw p = 0.18, Holm p = 1); AQFN Q-shuffle drop ≤ 0.05 pp; bounded control vs plain VQC Holm p = 1 at all fractions. The Stage 5 (20-epoch) analysis remains the pre-registered primary; Stage 5b is reported as a robustness check | Confirms that the 20-epoch schedule did not drive the conclusions |
