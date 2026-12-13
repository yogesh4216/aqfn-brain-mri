# AQFN: mechanistic diagnosis and controlled attribution of quantum branches in hybrid brain-MRI classifiers

Code for Study 2: *When does a quantum branch help a hybrid brain-MRI classifier?*
The study asks **why** a variational quantum layer hurts a pretrained-CNN
classifier, and whether a gated quantum–classical fusion model (AQFN) uses
sample-specific quantum information once a trained, parameter-matched classical
substitute sits in the same slot. The hypotheses, comparisons and decision rules
are fixed in [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md) before any confirmatory run.

Status: **Stage 1** (code, tests, data preparation, circuit timing). No results yet.

Related manuscript (motivation, not reused): Yogesh Muralidharan, *Do variational
quantum layers and Kolmogorov–Arnold heads help brain-tumour MRI classification?
A controlled data-efficiency study on BRISC 2025*, under review at Quantum Machine
Intelligence. Code: <https://github.com/yogesh4216/vqc-kan-brain-mri-ablation>.

## Layout

```
aqfn/
  models/quantum.py   configurable circuit: width, depth, encoding, angle map,
                      entanglement, output scaling, initialisation, feature-to-qubit mapping
  models/heads.py     linear, MLP, sinusoidal surrogate, FusionHead (AQFN and controls),
                      original Study 1 VQC; test-time interventions (zero/shuffle/swap)
  models/factory.py   build any model by name, parameter matching, separate quantum LR
  data/               ImageFolder loading, pHash dedup and clustering, grouped splits
  train.py            training loop, per-epoch diagnostics, checkpoint/resume, CSV/JSON export
  evaluate.py         Stage 6 evaluation (the only code that reads test sets)
  metrics.py          accuracy ... MCC, AUROC, per-class sens/spec, ECE, Brier, NLL
  stats.py            exact McNemar, Holm, paired bootstrap CIs, seed soft-vote
  diagnostics.py      gradient stats, sigmoid saturation, gate stats, linear CKA,
                      Meyer–Wallach entanglement, Sim et al. expressibility
  robustness.py       Gaussian noise, blur, contrast, intensity shift (3 severities)
scripts/              prepare_data, cache_features, benchmark_circuits, make_grid, run_grid
notebooks/            Kaggle entry points (stage1_prepare, stage2a_screen)
tests/                38 unit and smoke tests
configs/              generated run lists (JSON lines)
```

## Feature-to-qubit mapping

With input dimension d and c features per upload (c = n qubits for RY encodings,
3n for multi-axis), k = ⌈d / c⌉ chunks are needed. With re-uploading, chunk j is
uploaded at layers j, j+k, j+2k, …, so the circuit needs at least k layers.
Single-upload encodings need d ≤ c. Infeasible combinations raise
`InfeasibleConfig` and are never silently truncated.

## Running

Local tests (CPU):

```bash
pip install -r requirements.txt
python -m pytest -q
```

Kaggle:

1. `notebooks/stage1_prepare.ipynb` (GPU T4): dedup report, splits, feature cache,
   circuit timing, Stage 2a run list.
2. `notebooks/stage2a_screen.ipynb` (CPU, 4 parallel shards): circuit screen on
   cached features. Finished runs are skipped if a run directory is re-used.

Every run writes `config.json`, `history.csv` (loss, validation metrics, gradient
norms/variances per parameter group, saturation, gate statistics, CKA),
`best.pt`, `val_preds.csv` and `result.json` under its own directory.

## Data

| Dataset | Use | Licence |
| --- | --- | --- |
| [BRISC 2025](https://doi.org/10.1038/s41597-026-06753-y) | train / validation / internal test | see dataset page |
| [BDNeuro-MRI v9](https://doi.org/10.17632/zwr4ntf94j.9) | external test | CC BY 4.0 |
| [PMRAM](https://doi.org/10.17632/m7w55sw88b.1) | optional external test | CC BY 4.0 |

Datasets are not redistributed. Figshare (Cheng), SARTAJ, Br35H and the Nickparvar
Kaggle set are **not** used as external tests because BRISC was built from them.

## Measured circuit cost (development container, CPU, batch 64)

Forward + backward per image ranges from 0.08 ms (4 qubits, 1 layer) to 1.23 ms
(8 qubits, 6 layers, re-uploading); see `results/stage1_timing_container_cpu.csv`.
Kaggle timings are produced by the Stage 1 notebook.

## Licence

MIT (code). Each dataset keeps its own licence.
