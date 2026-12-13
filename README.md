# Privacy Defences Against Adaptive Membership Inference Attacks in Recommender Systems

MSc Data Science and Society thesis, Tilburg University, 2026.
Author: Charlotte Quist · Supervisor: Niloy Purkait · Second reader: Grzegorz Chrupała

## Overview

This project measures how much a black-box attacker can learn about which user–item interactions were used to train a
recommender (membership inference), and how well three privacy defences protect against that attack. Two models,
BPR-MF and LightGCN (own PyTorch implementation), are trained on MovieLens-1M (implicit feedback). They are attacked with a
shadow-model attack, by a **non-adaptive** attacker (undefended shadow model) and by an **adaptive** attacker (shadow model
with the same defence and strength). The defences are L2 regularisation, output perturbation (Gaussian noise on the scores)
and popularity smoothing. Utility is measured with Recall@10 and NDCG@10. An error analysis looks at which user and item
groups are most exposed and which groups pay for each defence.

All design decisions, with reasons, are in [`DECISIONS.md`](DECISIONS.md). The use of generative AI is logged in
[`AI_USE_LOG.md`](AI_USE_LOG.md).

## Repository structure

```
configs/            YAML configuration (data, models, defences, experiment, seeds)
src/mia_recsys/     package: data splits, member sampling, models, training, metrics, attack, experiment runner
scripts/            numbered scripts that run the experiments and produce tables and figures
tests/              unit tests (pytest)
colab_runner.ipynb  notebook used to run the LightGCN experiments on Google Colab (T4 GPU)
results/tables/     aggregated result tables (CSV)
results/figures/    figures used in the thesis
DECISIONS.md        design decisions and results log
AI_USE_LOG.md       log of generative-AI use (basis for the DSECT statement)
```

Not included (see `.gitignore`): the MovieLens data, all derived splits, per-pair attack files and the virtual environment.

## Data

MovieLens-1M is **not** included, because the GroupLens licence does not allow redistribution.
Download `ml-1m.zip` from https://grouplens.org/datasets/movielens/1m/ and unzip it so that the ratings file is at
`data/raw/ml-1m/ratings.dat` (the path set in `configs/data.yaml`).

Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context.
*ACM Transactions on Interactive Intelligent Systems, 5*(4), 1–19. https://doi.org/10.1145/2827872

## Installation

Python 3.10 or higher; the experiments were run with Python 3.13.9.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest                           # unit tests: splits do not overlap, members/non-members balanced, models, attack
```

## How to reproduce the results

The experiment scripts (02, 03, 05, 08, 09, 11) take `--model bpr_mf` (default) or `--model lightgcn` and run one base
seed per call with `--seed` (default 0); run them with `--seed 0`, `--seed 1` and `--seed 2`. Scripts 01 and 10 loop over
all seeds in `configs/experiment.yaml`; the aggregation and plotting scripts combine the seeds they find in
`results/raw/`. Each random component has its own seed (base seed + offset; see `DECISIONS.md` 1.6). Deterministic torch
operations are switched on.

| Step | Script | Output |
|---|---|---|
| 1 | `scripts/01_prepare_data.py` | target/shadow partition (`within_user`), train/val/test splits, members and non-members |
| 2 | `scripts/02_experiment1.py` | undefended baseline: training, attack, utility |
| 3 | `scripts/03_overfitting.py` | overfitting analysis (BPR-MF, 200 epochs, no early stopping) |
| 4 | `scripts/04_aggregate.py` | baseline mean ± sd over seeds |
| 5 | `scripts/05_defence_l2.py` | L2 grid λ ∈ {1e-4, 1e-3, 1e-2, 3e-2, 1e-1} (resumable) |
| 6 | `scripts/08_defence_output_perturbation.py` | output perturbation σ ∈ {0.25, 0.5, 1.0} |
| 7 | `scripts/09_defence_popularity_smoothing.py` | popularity smoothing γ ∈ {0.25, 0.5, 1.0} |
| 8 | `scripts/06_aggregate_defences.py` | aggregated defence tables |
| 9 | `scripts/07_plot_tradeoff.py` | privacy–utility figures |
| 10 | `scripts/10_popularity_diagnostic.py` | model-free popularity attack (control) |
| 11 | `scripts/11_error_analysis_data.py`, `scripts/12_error_analysis_report.py` | error analysis by user activity and item popularity |
| 12 | `scripts/13_compare_models.py` | BPR-MF vs LightGCN, paired changes |
| 13 | `scripts/14_confusion_matrix.py` | confusion matrices of the attack (α = 1%) |
| 14 | `scripts/15_auc_per_seed.py` | AUC per seed (robustness) |

Error-analysis settings: BPR-MF `--l2 0.03 --sigma 0.25 --gamma 0.25`; LightGCN `--l2 0.001 --sigma 0.25 --gamma 0.5`
(chosen on validation utility only, see `DECISIONS.md` 6.9 and 8.7).

`scripts/bench_epoch.py` measures time per epoch.

### Hardware and runtime

- BPR-MF: laptop CPU, about 0.7 s per epoch, 40–100 epochs per model.
- LightGCN: Google Colab T4 GPU, about 5.5 s per epoch, 100–170 epochs per model; about 20–27 min per seed for the
  baseline and each inference-time defence, about 115 min per seed for the L2 grid. On a CPU one LightGCN epoch takes
  about 2 minutes, so a GPU is recommended. `colab_runner.ipynb` contains the Colab set-up.

## Results

Aggregated tables are in `results/tables/`, figures in `results/figures/`. The per-pair attack files are not shared
(they contain user and item IDs from MovieLens) and are regenerated by the scripts above.

## Technology and AI use

Libraries and versions: `requirements.txt` and Table A2 in the thesis appendix. Generative AI (Claude, Anthropic) assisted with
code, debugging and documentation. See `AI_USE_LOG.md` and the DSECT statement in the thesis.

## Licence and citation

Code: MIT licence (see `LICENSE`). Data: GroupLens MovieLens licence.

If you use this code, please cite: Quist, C. (2026). *Privacy defences against adaptive membership inference attacks in
recommender systems* [Master's thesis, Tilburg University].
