# DECISIONS.md

Log of design decisions for the thesis *Privacy defences against (adaptive) membership inference attacks on
recommender systems* (BPR-MF and LightGCN on MovieLens-1M). Each entry says **what** was decided, **why**,
and what was considered instead. This file is the source for the Methodology chapter, the Discussion
(limitations) and the DSECT statement. Keep it up to date after every change; do not rewrite history, add a line.

Status labels: **fixed** (settled), **to confirm** (agree with supervisor), **open** (not decided yet). Since 26 November 2026 all design decisions are taken by the author; the former "to confirm" items are fixed, with their disclosures kept.

---

## 1. Scope and set-up

| # | Decision | Why | Status |
|---|---|---|---|
| 1.1 | Two recommenders: BPR-MF and LightGCN, own PyTorch implementation (no RecBole). | Full control over the training loop, the L2 penalty, the scoring function and the seeds; identical protocol for both models; no hidden library defaults that would have to be explained. | fixed |
| 1.2 | Dataset: MovieLens-1M, all ratings binarised to "interaction" (implicit feedback). | BPR needs implicit feedback; standard benchmark; known licence. | fixed |
| 1.3 | The attacker is **black-box**: he only sees the relevance score s(u, i) of pairs he queries. | Realistic deployment setting; matches the research question. | fixed |
| 1.4 | MovieLens data and every derived split stay private (not in a public repository, not shared). | Dataset licence forbids redistribution. | fixed |
| 1.5 | Three base seeds (0, 1, 2); every reported number is mean and sample standard deviation over these seeds. | Minimum to give an idea of spread. With n = 3 the standard deviation is a rough indication only. | fixed |
| 1.6 | Each random component gets its own seed = base seed + offset (partition 0, member sampling 1, target model 100, shadow model 200, noise 300, attack negatives 400). | Target and shadow model must not share an initialisation; components stay independent; every run is reproducible. | fixed |

## 2. Data partition and splits

| # | Decision | Why | Status |
|---|---|---|---|
| 2.1 | **Partition mode `within_user`** (main setting): every user's interactions are split 50/50 into a target world and a shadow world, so the same users appear in both worlds with disjoint interactions. | The attacker is assumed to have data of the same population and users as the target (explicit attacker assumption). Gives a shadow model that resembles the target. | fixed (decided by the author) |
| 2.2 | Mode `by_user` (different users in the two worlds) is implemented as a **sensitivity check** but **not run**; reported as a limitation. | Would show whether the results depend on the within-user assumption. Not run because of time (decision 24 November 2026). All results therefore apply to an attacker whose auxiliary data come from the same users as the target. | fixed (not run; limitation) |
| 2.3 | Per user and per world: 80 / 10 / 10 split into train / validation / test, at least 1 validation and 1 test interaction per user. | Standard split; every user can be evaluated. | fixed |
| 2.4 | **Members** = training pairs, **non-members** = test pairs. Per user and world, n_u = min(|train_u|, |test_u|) pairs of each are sampled. | Balanced classes per user, so that a user with many interactions does not dominate the attack set. | fixed |
| 2.5 | About 49,931 non-members in the target world; warning threshold 5,000. | At 0.1% FPR this gives about 50 false positives, enough for a usable estimate. | fixed |

## 3. Training protocol (the same for every model, also the undefended baseline)

| # | Decision | Why | Status |
|---|---|---|---|
| 3.1 | Adam, learning rate 0.001, batch size 2048, BPR loss, one uniformly sampled negative per positive (never a training positive). Maximum 300 epochs. | Standard BPR set-up. In practice training stops after 40 to 100 epochs. | fixed |
| 3.2 | **Early stopping on validation Recall@20** (patience 10, best epoch restored) is part of the **standard protocol for all models, including the undefended baseline**. It is **not** a defence. | An earlier design treated early stopping as a defence. That made the undefended baseline artificially overfitted and mixed up "no defence" with "badly trained model". Overfitting is analysed separately (section 7). | fixed (changed during the project) |
| 3.3 | Embedding dimension 64, initialisation N(0, 0.1²). LightGCN: 3 layers, symmetric normalised adjacency, final embedding = mean over layers 0 to 3. | Common settings from the literature. | fixed |
| 3.4 | Deterministic torch operations switched on. | Reproducibility. | fixed |
| 3.5 | Hyper-parameters (learning rate, batch size, dimension) are **not** tuned per model. | Keeps the comparison between defences clean; tuning would add a second source of variation. | fixed |

## 4. The attack

| # | Decision | Why | Status |
|---|---|---|---|
| 4.1 | Shadow-model attack: train a shadow model on the shadow world, calibrate thresholds there, apply them to the target model. | Standard black-box MIA; the threshold never uses target labels. | fixed |
| 4.2 | Two statistics: **`score`** = s(u, i) (the simplest attack) and **`bpr_loss`** = mean over K = 10 random items j of log σ(s(u, i) − s(u, j)). | `score` is the minimal attacker; `bpr_loss` is a second, slightly stronger attack that is relative to the user's other scores. | fixed |
| 4.3 | Decision rule: predict "member" if statistic ≥ τ. | Members get higher scores. | fixed |
| 4.4 | Thresholds from the **shadow non-members**: the 99.9% and 99% quantiles (α = 0.1% and 1% FPR, `method="higher"`) and the **Youden** threshold (maximises TPR − FPR on the shadow model). | Operating points that matter for privacy (low FPR) plus the balanced one. | fixed |
| 4.5 | Reported: ROC AUC, balanced accuracy, TPR at the α thresholds, and always the **realised FPR** on the target. | Shadow thresholds do not transfer exactly to the target (the score scales differ), so the realised FPR deviates from α, per seed in either direction. | fixed |
| 4.6 | **Non-adaptive attacker**: the shadow model is undefended, one threshold set. **Adaptive attacker**: the shadow model receives the same defence at the same strength, and thresholds are calibrated per condition. | An adaptive attacker knows the defence and its strength (worst case). With no defence both coincide. | fixed |
| 4.7 | The **AUC is identical for both attackers** (it is threshold-free and measured on the same target statistics). Only TPR, FPR and balanced accuracy differ. | Follows from how the attack is evaluated. Must be explained in the text so nobody expects a difference in AUC. | fixed |
| 4.8 | A non-adaptive attacker with TPR = FPR = 0 is **not** evidence that a defence works. | His threshold simply does not fit the defended model (too high after L2 and popularity smoothing, too low after output perturbation). Conclusions about privacy rest on the AUC and the adaptive attacker. | fixed |

## 5. Utility

| # | Decision | Why | Status |
|---|---|---|---|
| 5.1 | Utility = **Recall@10 and NDCG@10** on the target test set, full ranking over all items, excluding only the user's training items. | Standard top-N metrics. | fixed |
| 5.2 | Non-personalised **popularity baseline** reported next to every utility number. | Sanity check: a defended model that falls below popularity has lost its purpose. | fixed |
| 5.3 | For inference-time defences (output perturbation, popularity smoothing) utility is measured on the **defended (noisy / smoothed) rankings**, because that is what a user receives. | Otherwise those defences would appear free. | fixed |
| 5.4 | Validation Recall@20 is used for early stopping and to judge whether a defence strength keeps the model useful. | The test set is never used for choices. | fixed |

## 6. The defences

All strengths are judged on **validation utility only**, never on attack results. All strengths of a grid are
reported as a curve; no single "chosen" strength is needed. If one is needed for a comparison, it is chosen by
validation Recall@20 (for L2: λ = 0.01 (0.1557) and 0.03 (0.1553) are a tie).

| # | Defence | Decision | Why | Status |
|---|---|---|---|---|
| 6.1 | **L2 regularisation** (training time) | Penalty λ/(2B) · Σ over the batch of (‖e_u‖² + ‖e_i‖² + ‖e_j‖²) on the layer-0 embeddings, added to the BPR loss; no optimiser weight decay. | Identical for BPR-MF and LightGCN. | fixed |
| 6.2 | | Grid **λ ∈ {1e-4, 1e-3, 1e-2, 3e-2, 1e-1}**. The original grid stopped at 1e-2. | After the first run (seed 0) validation Recall@20 was still rising at 1e-2, so the point where utility drops had not been reached. Extending to 0.03 and 0.1 showed it. **Disclosure:** the decision was taken after seeing a first run that also contained attack results; the stated reason is the validation utility. All three seeds were rerun with the final grid. | fixed (decided by the author; disclosure kept) |
| 6.3 | **Output perturbation** (inference) | Gaussian noise N(0, (σ · ref_std)²), one fresh draw per queried (user, item) pair; model not retrained (the undefended models are reused). Grid σ ∈ {0.25, 0.5, 1.0}. | Standard output-perturbation defence. | fixed |
| 6.4 | | Grid not extended. | At σ = 0.5 utility is already below the popularity baseline; below 0.25 there is no visible effect. | fixed |
| 6.5 | **Popularity smoothing** (inference) | Returned score = s(u, i) − γ · ref_std · z_i, with z_i the z-score over all items of log(1 + n_i) and n_i the training count of item i **in the model that is queried** (shadow counts for the shadow model). Grid γ ∈ {0.25, 0.5, 1.0}. Model not retrained. | Removes the popularity component of the score. | fixed |
| 6.6 | **Reference scale** ref_std | Mean over validation users of the standard deviation of that user's scores over all items, computed per model. Noise and penalty strengths are multiples of this number. | Makes strengths comparable between models and seeds. | fixed |
| 6.7 | The models for the inference defences are **retrained deterministically** (same seeds as the baseline) instead of loading saved models. | Models are not saved (large, reproducible from the seed). The baseline numbers are reproduced exactly. | fixed |
| 6.8 | **LightGCN uses the same grids as BPR-MF** (L2 five values, σ and γ three values each), run on a Google Colab T4 GPU with `--model lightgcn`. About 5.5 s per epoch; 100 to 170 epochs per model; roughly 20 to 27 minutes per seed for the baseline and for each inference defence, and about 115 minutes per seed for L2. | Same protocol for both models keeps the comparison clean. A shorter grid for LightGCN (dropping 1e-4 and 1e-3) was considered to save compute and rejected: for LightGCN λ = 1e-3 gives the best validation utility. The undefended models are retrained in every script (not saved), which costs compute but not correctness; saving them was considered and not implemented. | fixed |
| 6.9 | **Selection rule for the strengths used in the error analysis, made precise** (it was first stated as "about 80%"): per defence, take the strongest strength whose **mean validation Recall@20 over the three seeds** is at least **80%** of the mean validation Recall@20 of the undefended model (the strength-0 row of the same grid). Never use attack results. | The first wording did not say whether "80%" is per seed or on the mean. It was made precise after seeing the LightGCN grids, where one case is borderline (popularity smoothing γ = 0.5: 80.4% on the mean, 76.7% in seed 1). The mean reading is the one used on the aggregated tables for BPR-MF. **Disclosure:** the clarification was made after the LightGCN output perturbation and popularity smoothing results were known. Checked with `13_compare_models.py` (column `val_recall20_pct_of_baseline`): the mean reading gives the same BPR-MF choices as before: λ = 0.03 (115.3%; λ = 0.1: 76.7%), σ = 0.25 (**80.01%, borderline**), γ = 0.25 (90.1%; γ = 0.5: 72.4%). | fixed (decided by the author; disclosure kept) |

## 7. Overfitting analysis (separate from the main grid)

| # | Decision | Why | Status |
|---|---|---|---|
| 7.1 | BPR-MF trained for 200 epochs **without** early stopping; train and validation BPR loss on **fixed** (user, positive, negative) triples (50,000 train pairs); attack at a checkpoint every 5 epochs. | Shows how attack success grows with overfitting. The only place where models are trained beyond the optimum on purpose. | fixed |
| 7.2 | The correlation between generalisation gap and attack success (Spearman) is reported **descriptively, without p-values**. | The checkpoints of one run are strongly dependent and both quantities rise monotonically, so a correlation near 1 is nearly trivial and p-values are not meaningful. | fixed |
| 7.3 | The overfitting analysis is run for **BPR-MF only**, not for LightGCN. | Its purpose is to illustrate the mechanism (overfitting raises leakage), not to compare models. BPR-MF is fast and overfits within 200 epochs (best epoch 32–46). LightGCN reaches its best epoch only at 93–120, so a run that clearly overfits would need many more epochs plus an attack every 5 epochs on the limited Colab GPU quota. Whether LightGCN shows the same pattern is therefore not tested (limitation). Rationale written down on 26 November 2026, after the runs. | fixed |

## 8. Error analysis (disparate impact): design

Required by the guidelines. Question: **who is exposed to the attack, and who pays for the defence?** Design fixed on BPR-MF first
(fast model, pipeline validated); the same two scripts are run for LightGCN after its main grid (`--model lightgcn`).

| # | Decision | Why | Status |
|---|---|---|---|
| 8.1 | Two group schemes, three groups each (low / mid / high): **user activity** (number of training interactions of the user in the target world; tertiles by rank, so equal numbers of users) and **item popularity** (number of training interactions of the item in the target world; cut points at the 1/3 and 2/3 quantiles over the attack pairs, so the groups hold about equally many pairs). | Directly tied to the research question (unequal exposure and unequal cost of a defence). Activity and popularity are the two natural, data-driven properties of a recommender data set; no demographic attributes are used. | fixed |
| 8.2 | **One setting per defence**, chosen on **validation utility only** (the strongest strength of each grid whose validation Recall@20 is still at least about 80% of the undefended model, never on attack results): **L2 λ = 0.03, output perturbation σ = 0.25, popularity smoothing γ = 0.25**. Plus the undefended baseline. | A grid per group would be unreadable; one comparable setting per defence keeps the analysis interpretable. Choosing on validation utility avoids picking the setting that looks best on the attack. | fixed (for LightGCN the rule is made precise in 6.9 and gives other values, see 9b) |
| 8.3 | Attacker: the **adaptive** attacker (shadow gets the same defence; thresholds from the shadow). Attack statistic: `score`. | Worst case; the non-adaptive attacker is uninformative for privacy (4.8). | fixed |
| 8.4 | Per group and condition: **AUC** (threshold-free), **TPR and FPR at the global α = 1% threshold** (one threshold for everybody, as a real attacker would use), and **Recall@10**. Disparity = largest minus smallest group value; mean and sd over the 3 seeds. | AUC shows whether a group is more separable; TPR/FPR at one global threshold shows who is actually flagged (and wrongly flagged); Recall@10 per group shows who pays for the defence. | fixed |
| 8.5 | Utility per group uses a **hit table** (is the test item in the user's top-10?): per-user recall averaged over users (user groups), hit rate of the test interactions of the items in a group (item groups). Checked against `evaluate_ranking` for every condition and seed. | Allows any grouping afterwards without retraining. | fixed |
| 8.6 | For output perturbation the hit table and `evaluate_ranking` use **different noise draws**, so Recall@10 differs slightly (seed 0: 0.0655 vs 0.0606; seed 1: 0.0603 vs 0.0610; seed 2: 0.0614 vs 0.0594). For the three other conditions they are identical to four decimals. | The noise is random by design; a second draw gives a slightly different ranking. | fixed (limitation) |
| 8.7 | **LightGCN settings for the error analysis**, by rule 6.9 on the complete 3-seed grids, written down before the LightGCN error analysis was run: **λ = 1e-3** (mean val Recall@20 100.4% of baseline; λ = 0.01 gives 74.9%, below 80% in every seed), **σ = 0.25** (81.9%), **γ = 0.5** (80.4%, borderline). Run: `scripts/11_error_analysis_data.py --model lightgcn --l2 0.001 --sigma 0.25 --gamma 0.5`. | The rule is applied mechanically; the settings differ from BPR-MF (λ = 0.03, γ = 0.25) because the two models lose utility at different strengths. Consequence for interpretation: for LightGCN the L2 setting barely changes the overall AUC (−0.012, not consistent across seeds), so the L2 condition there shows the disparity effects of a mild regularisation, not of a strong privacy defence. | fixed |

## 9. Results log (BPR-MF, `within_user`, 3 seeds, mean ± sd)

Files: `results/raw/` (per run), `results/tables/` (aggregated), `results/figures/`.

**Baseline (no defence).** AUC `score` 0.625 ± 0.009, `bpr_loss` 0.615 ± 0.009. Balanced accuracy (Youden) 0.590 ± 0.006
and 0.583 ± 0.007. Recall@10 0.077 ± 0.001, NDCG@10 0.062 ± 0.001 (popularity: 0.053 and 0.046). Best epoch 32 to 46.
Realised FPR at α = 1%: mean 1.2%; at α = 0.1%: mean 0.16%, large spread between seeds.
Validation Recall@20 of the undefended models: BPR-MF 0.135 ± 0.003, LightGCN 0.162 ± 0.004. BPR-MF: TPR at α = 0.1%: 0.0033 ± 0.0025 (realised FPR 0.16% ± 0.12%; per seed TPR / FPR 0.06% / 0.03%, 0.56% / 0.25%, 0.36% / 0.21%). Checked 26 November 2026.

**Overfitting analysis (seed 0).** AUC rises from about 0.53 (epoch 5) to 0.63 at the best epoch (38) and about 0.72 at
epoch 200, while validation loss rises from 0.28 to 0.42 and validation Recall@20 falls from 0.138 to 0.119.

**L2 (`score` attack).**

| λ | Recall@10 | AUC | Adaptive TPR / FPR at α = 1% |
|---|---|---|---|
| 0 | 0.0768 | 0.625 ± 0.009 | 0.023 / 0.012 |
| 1e-4 | 0.0761 | 0.633 ± 0.007 | 0.039 / 0.020 |
| 1e-3 | 0.0774 | 0.635 ± 0.015 | 0.047 / 0.024 |
| 1e-2 | 0.0892 | 0.607 ± 0.019 | 0.018 / 0.010 |
| 3e-2 | 0.0907 | 0.532 ± 0.002 | 0.012 / 0.010 |
| 1e-1 | 0.0579 | 0.507 ± 0.002 | 0.014 / 0.013 |

**Output perturbation (`score` attack).**

| σ | Recall@10 | AUC | Adaptive TPR / FPR at α = 1% | Non-adaptive TPR / FPR |
|---|---|---|---|---|
| 0 | 0.0768 | 0.625 ± 0.009 | 0.023 / 0.012 | same |
| 0.25 | 0.0624 | 0.616 ± 0.009 | 0.022 / 0.012 | 0.037 / 0.021 |
| 0.5 | 0.0436 | 0.598 ± 0.009 | 0.021 / 0.012 | 0.077 / 0.050 |
| 1.0 | 0.0245 | 0.567 ± 0.007 | 0.018 / 0.012 | 0.182 / 0.136 |

**Popularity smoothing (`score` attack).**

| γ | Recall@10 | AUC | Adaptive TPR / FPR at α = 1% | Non-adaptive TPR / FPR |
|---|---|---|---|---|
| 0 | 0.0768 | 0.625 ± 0.009 | 0.023 / 0.012 | same |
| 0.25 | 0.0691 | 0.646 ± 0.010 | 0.026 / 0.012 | 0.002 / 0.001 |
| 0.5 | 0.0531 | 0.658 ± 0.009 | 0.033 / 0.012 | 0.001 / 0.000 |
| 1.0 | 0.0140 | 0.636 ± 0.006 | 0.046 / 0.011 | 0.002 / 0.000 |

**Main findings so far.**
1. L2 at λ = 0.03 lowers the AUC from 0.625 to 0.532 while improving utility by 18%; λ = 0.1 is too strong (utility 0.058).
2. Output perturbation lowers the AUC only slowly (0.567 at σ = 1) at a large utility cost (−68%); from σ = 0.5 utility is below the popularity baseline.
3. Popularity smoothing makes the attack **stronger** (AUC +0.02 to +0.03 in every seed) and reduces utility.
4. Effects of L2 at λ ≤ 1e-3 are within noise; differences are partly driven by where early stopping happens to stop.
5. Popularity diagnostic (model-free attack on item popularity, statistic log(1 + n_i)): AUC 0.504 ± 0.002 (raw) and 0.502 ± 0.002 (leave-one-out), i.e. chance level; TPR/FPR at 1% are 0.0096/0.0089. Popularity alone says nothing about membership, and the pair's own contribution to its item's count is not a leak (difference 0.002). The popularity-smoothing penalty is therefore not a leak channel of its own. The remaining explanation is that popularity acts as nuisance variance in the model score for a global threshold, which the penalty removes; this is consistent with, but not proven by, the diagnostic.

**Error analysis (adaptive attacker, `score`; settings of 8.2; mean over 3 seeds).** Files: `results/tables/bpr_mf_error_analysis_*.csv`, figure `results/figures/error_analysis_bpr_mf_score.png`.

Attack AUC per group:

| Condition | Activity low | mid | high | Popularity low | mid | high |
|---|---|---|---|---|---|---|
| Baseline | 0.691 | 0.630 | 0.625 | 0.718 | 0.632 | 0.593 |
| L2 (λ = 0.03) | 0.574 | 0.539 | 0.526 | 0.568 | 0.535 | 0.526 |
| Output perturbation (σ = 0.25) | 0.678 | 0.619 | 0.615 | 0.699 | 0.617 | 0.582 |
| Popularity smoothing (γ = 0.25) | 0.722 | 0.650 | 0.647 | 0.733 | 0.633 | 0.595 |

Recall@10 per group:

| Condition | Activity low | mid | high | Popularity low | mid | high |
|---|---|---|---|---|---|---|
| Baseline | 0.1076 | 0.0833 | 0.0395 | 0.0066 | 0.0266 | 0.1091 |
| L2 | 0.1298 | 0.0979 | 0.0443 | 0.0041 | 0.0223 | 0.1378 |
| Output perturbation | 0.0832 | 0.0690 | 0.0350 | 0.0076 | 0.0257 | 0.0885 |
| Popularity smoothing | 0.0975 | 0.0742 | 0.0355 | 0.0143 | 0.0334 | 0.0803 |

Disparity (largest minus smallest group), AUC gap / Recall@10 gap:

| Condition | Activity | Popularity |
|---|---|---|
| Baseline | 0.066 / 0.068 | 0.125 / 0.103 |
| L2 | 0.048 / 0.085 | 0.042 / 0.134 |
| Output perturbation | 0.063 / 0.048 | 0.117 / 0.081 |
| Popularity smoothing | 0.076 / 0.062 | 0.138 / 0.066 |

TPR / FPR at the global α = 1% threshold, baseline: by activity low 0.079 / 0.033, mid 0.056 / 0.033, high 0.009 / 0.005; by popularity low 0.004 / 0.001, mid 0.010 / 0.004, high 0.055 / 0.032.

**Findings (descriptive; explanations are hypotheses).**
1. Vulnerability is unequal in the baseline: the attack is more successful against **low-activity users** (AUC 0.69 vs 0.63) and for **rarely interacted items** (AUC 0.72 vs 0.59).
2. The ordering by **global threshold** is different: because a global threshold is applied to everybody, it flags mostly interactions with popular items and with low-activity users (the realised FPR is 0.032 for popular items against 0.001 for rare ones, and 0.033 vs 0.005 for low vs high activity users). Hence "who is flagged" and "who is separable" differ.
3. L2 reduces the AUC gap between groups (popularity: 0.125 to 0.042) but **increases the utility gap** (popularity: 0.103 to 0.134): Recall@10 rises for popular items (0.109 to 0.138) and **falls for rare items** (0.0066 to 0.0041). L2 improves the average at the expense of the long tail.
4. Popularity smoothing does the reverse for utility: it raises Recall@10 of rare items (0.0066 to 0.0143) and lowers it for popular items, so the utility gap shrinks (0.103 to 0.066), but it widens the AUC gap (0.138) and makes the attack stronger in every group.
5. Output perturbation changes the picture least: all groups lose utility and the AUC falls by about 0.01 to 0.02 in every group.
6. Possible explanation for 1 (**not tested**): few training interactions per user, or rarely seen items, mean the model fits those pairs more specifically.

## 9b. Results log (LightGCN, `within_user`, mean ± sd over seeds; status 2026-11-13)

Files: `results/raw/*lightgcn*`, `results/tables/lightgcn_*`, `results/figures/tradeoff_lightgcn_*`. Colab T4. **Main grid complete for seeds 0 to 2** (baseline, L2, output perturbation, popularity smoothing). Aggregated tables checked against the per-seed outputs. Error analysis complete (settings in 8.7; results at the end of this section). Changes against the baseline are also reported **paired per seed** (`results/tables/model_comparison_defences.csv`): the per-seed difference is much more stable than the raw AUC.

**Baseline (no defence), 3 seeds.** AUC `score` 0.556 ± 0.009, `bpr_loss` 0.556 ± 0.009; balanced accuracy (Youden) 0.541 ± 0.008. Adaptive TPR / FPR at α = 1%: 0.0115 / 0.0092 (the attack is barely above chance at low FPR). Recall@10 0.0934 ± 0.0008, NDCG@10 0.0748 ± 0.0006 (popularity 0.0532 and 0.0461). Best epoch of the target model 93, 120, 105. For comparison BPR-MF: AUC 0.625 ± 0.009, Recall@10 0.077.

**L2 (`score` attack, 3 seeds).** Table: `results/tables/lightgcn_defence_l2_summary.csv`.

| λ | Recall@10 | AUC | AUC change per seed (0 / 1 / 2) | Val Recall@20 vs baseline | Adaptive TPR / FPR at α = 1% | Best epoch target (mean) |
|---|---|---|---|---|---|---|
| 0 | 0.0934 | 0.5564 ± 0.0086 | – | 100% | 0.0115 / 0.0091 | 106 |
| 1e-4 | 0.0949 | 0.5629 ± 0.0035 | +0.012 / −0.004 / +0.011 | 101.0% | 0.0151 / 0.0117 | 120 |
| 1e-3 | 0.0966 | 0.5446 ± 0.0089 | +0.005 / −0.019 / −0.021 | 100.4% | 0.0108 / 0.0099 | 136 |
| 1e-2 | 0.0701 | 0.5125 ± 0.0017 | −0.034 / −0.054 / −0.044 | 74.9% | 0.0094 / 0.0097 | 79 |
| 3e-2 | 0.0540 | 0.5049 ± 0.0026 | | 58.3% | 0.0110 / 0.0107 | 18 |
| 1e-1 | 0.0536 | 0.5047 ± 0.0019 | | 57.4% | 0.0096 / 0.0091 | 7 |

At λ ≥ 0.03 the model does not train: in seeds 1 and 2 both target and shadow stop after 11 to 13 epochs with best epoch 1 to 3, and Recall@10 (0.054) equals the popularity baseline (0.053). The AUC of about 0.505 there means that the model learned almost nothing, not that the defence works. In seed 2 at λ = 0.1 the adaptive attacker even has TPR = FPR = 0 (thresholds calibrated on an untrained shadow model). The non-adaptive attacker has TPR = FPR = 0 at α = 1% for λ ≥ 0.01 (miscalibration, see 4.8).

**Output perturbation (`score` attack, 3 seeds).**

| σ | Recall@10 | AUC | Val Recall@20 vs baseline | Adaptive TPR / FPR at α = 1% | Non-adaptive TPR / FPR |
|---|---|---|---|---|---|
| 0 | 0.0934 | 0.5564 ± 0.0086 | 100% | 0.0115 / 0.0092 | same |
| 0.25 | 0.0762 | 0.5532 ± 0.0089 | 81.9% | 0.0110 / 0.0091 | 0.0178 / 0.0144 |
| 0.5 | 0.0554 | 0.5464 ± 0.0082 | 58.8% | 0.0105 / 0.0086 | 0.0383 / 0.0318 |
| 1.0 | 0.0306 | 0.5331 ± 0.0067 | 33.6% | 0.0104 / 0.0085 | 0.1134 / 0.0981 |

**Popularity smoothing (`score` attack, 3 seeds).**

| γ | Recall@10 | AUC | Val Recall@20 vs baseline | Adaptive TPR / FPR at α = 1% | Non-adaptive TPR / FPR |
|---|---|---|---|---|---|
| 0 | 0.0934 | 0.5564 ± 0.0086 | 100% | 0.0115 / 0.0091 | same |
| 0.25 | 0.0889 | 0.5650 ± 0.0105 | 94.5% | 0.0130 / 0.0097 | 0.0020 / 0.0013 |
| 0.5 | 0.0748 | 0.5713 ± 0.0115 | 80.4% | 0.0152 / 0.0099 | 0.0009 / 0.0004 |
| 1.0 | 0.0205 | 0.5637 ± 0.0100 | 22.6% | 0.0205 / 0.0096 | 0.0011 / 0.0002 |

**Findings so far (descriptive; explanations are hypotheses).**
1. LightGCN is clearly less vulnerable than BPR-MF in the baseline (AUC 0.556 against 0.625) and has higher utility (Recall@10 0.093 against 0.077). A possible reason is the smoothing effect of graph propagation; this was not tested.
2. L2: no clear sweet spot as BPR-MF had at λ = 0.03 (AUC 0.625 to 0.532 with +18% utility). For LightGCN, λ = 1e-3 raises utility slightly (+3%) and lowers the AUC by 0.012 on average, but not in every seed (seed 0: +0.005), so this is a small, uncertain effect. λ = 0.01 lowers the AUC in every seed (about −0.044) at a cost of 25% validation utility; from λ = 0.03 the model does not train at all.
3. Output perturbation lowers the AUC only slightly (paired: −0.0032 ± 0.0008 at σ = 0.25, −0.0233 ± 0.0025 at σ = 1) at a large utility cost (−18% and −67%). The non-adaptive attacker's inflated FPR at σ = 1 (about 10%) is a miscalibration, not a leak (see 4.8).
4. Popularity smoothing raises the AUC in every seed (paired: +0.0085 ± 0.0019 at γ = 0.25, +0.0149 ± 0.0030 at γ = 0.5, +0.0073 ± 0.0015 at γ = 1) while costing little utility at γ = 0.25 (−5%), as for BPR-MF. The raw AUC varies by about 0.01 between seeds, but the paired difference is stable, so the effect is small but reliable. (Correction of an earlier note that called it too small relative to the spread between seeds.)
5. Strengths for the error analysis under rule 6.9 (fixed in 8.7): **λ = 1e-3** (100.4%; λ = 0.01 gives 74.9%, below 80% in every seed: 79.3%, 71.6%, 74.0%), **σ = 0.25** (81.9% on the mean; 82.2%, 81.1%, 82.5% per seed) and **γ = 0.5** (80.4% on the mean; per seed 82.8%, 76.7%, 81.8%: a borderline case). These differ from the BPR-MF settings (λ = 0.03, γ = 0.25) because the two models lose utility at different strengths.
6. Reproducibility check: after an interrupted L2 run (seed 2) the resumed run retrained the undefended shadow model and the λ = 0.01 models with exactly the same training curves as in the interrupted run; the baseline AUC is identical across the scripts that retrain it (exp1, L2 λ = 0, σ = 0, γ = 0).

**Error analysis LightGCN (adaptive attacker, `score`; λ = 1e-3, σ = 0.25, γ = 0.5; mean over 3 seeds).** Files: `results/tables/lightgcn_error_analysis_*.csv`, figure `results/figures/error_analysis_lightgcn_score.png`. Run on Colab (CPU is enough) because scipy is blocked locally (see 10).

Attack AUC per group:

| Condition | Activity low | mid | high | Popularity low | mid | high |
|---|---|---|---|---|---|---|
| Baseline | 0.600 | 0.558 | 0.555 | 0.609 | 0.552 | 0.539 |
| L2 (λ = 1e-3) | 0.592 | 0.551 | 0.538 | 0.585 | 0.547 | 0.530 |
| Output perturbation (σ = 0.25) | 0.595 | 0.555 | 0.551 | 0.600 | 0.549 | 0.535 |
| Popularity smoothing (γ = 0.5) | 0.622 | 0.571 | 0.570 | 0.624 | 0.554 | 0.539 |

Recall@10 per group:

| Condition | Activity low | mid | high | Popularity low | mid | high |
|---|---|---|---|---|---|---|
| Baseline | 0.1357 | 0.0999 | 0.0446 | 0.0059 | 0.0326 | 0.1278 |
| L2 | 0.1406 | 0.1034 | 0.0457 | 0.0041 | 0.0237 | 0.1431 |
| Output perturbation | 0.1068 | 0.0824 | 0.0395 | 0.0074 | 0.0322 | 0.1028 |
| Popularity smoothing | 0.1076 | 0.0803 | 0.0366 | 0.0247 | 0.0422 | 0.0676 |

Disparity (largest minus smallest group), AUC gap / Recall@10 gap (sd of the AUC gap about 0.013, of the Recall gap 0.001 to 0.010):

| Condition | Activity | Popularity |
|---|---|---|
| Baseline | 0.046 / 0.091 | 0.070 / 0.122 |
| L2 | 0.053 / 0.095 | 0.055 / 0.139 |
| Output perturbation | 0.045 / 0.067 | 0.065 / 0.096 |
| Popularity smoothing | 0.054 / 0.071 | 0.085 / 0.043 |

TPR / FPR at the global α = 1% threshold, baseline, by popularity: low 0.003 / 0.002, mid 0.006 / 0.004, high 0.026 / 0.022. Under popularity smoothing: low 0.018 / 0.009, mid 0.013 / 0.009, high 0.014 / 0.012.

**Findings (descriptive; explanations are hypotheses).**
1. Same pattern as BPR-MF, smaller: low-activity users (AUC 0.600 vs 0.555) and rarely interacted items (0.609 vs 0.539) are more vulnerable.
2. The global threshold again flags mainly interactions with popular items (FPR 2.2% vs 0.2%).
3. Even mild L2 (λ = 1e-3) favours popular items: Recall@10 of rare items falls from 0.0059 to 0.0041, of popular items rises from 0.128 to 0.143; the utility gap grows from 0.122 to 0.139 (recall-gap sd 0.001). Same direction as BPR-MF.
4. Popularity smoothing reverses the utility gap (0.122 to 0.043; rare items 0.0059 to 0.0247) but widens the AUC gap (0.070 to 0.085), and the global threshold then flags rare items more often than before (TPR 0.018 vs 0.003).
5. Output perturbation hardly changes the distribution; every group loses utility.
6. AUC-gap differences between conditions are of the size of their sd (about 0.013) and should be read as tendencies; the Recall-gap differences are clear.

## 9c. Model comparison (BPR-MF vs LightGCN)

Script `scripts/13_compare_models.py` (pandas and matplotlib only). Outputs: `results/tables/model_comparison_defences.csv` (both models, all strengths, with paired change against each model's own baseline), `results/tables/model_comparison_error_analysis.csv` (disparity side by side, with the strength used per model), `results/figures/model_comparison_score.png/.pdf` (one panel per defence, AUC against Recall@10, both models). All numbers checked against sections 9 and 9b.

| | BPR-MF | LightGCN |
|---|---|---|
| Baseline AUC / Recall@10 | 0.625 / 0.077 | 0.556 / 0.093 |
| L2, paired ΔAUC / Δ Recall@10 | λ = 0.03: −0.094 ± 0.009 / +18% | λ = 1e-3: −0.012 ± 0.014 / +3%; λ = 0.01: −0.044 ± 0.010 / −25% |
| Output perturbation σ = 1 | −0.059 ± 0.002 / −68% | −0.023 ± 0.003 / −67% |
| Popularity smoothing γ = 0.5 | +0.033 ± 0.001 / −31% | +0.015 ± 0.003 / −20% |
| Error analysis, baseline gap (popularity) AUC / Recall | 0.125 / 0.103 | 0.070 / 0.122 |

**Findings.**
1. LightGCN is less vulnerable and more accurate than BPR-MF in the same set-up.
2. Only BPR-MF has a defence setting that improves both privacy and utility (L2, λ = 0.03). For LightGCN every AUC reduction of note costs utility.
3. Output perturbation costs both models almost the same share of utility per σ; the AUC falls about 2.5 times less for LightGCN, partly because it starts closer to chance.
4. Popularity smoothing strengthens the attack for both models (smaller for LightGCN).
5. Disparate impact: LightGCN has smaller gaps in vulnerability but larger gaps in utility than BPR-MF. For both models L2 widens the utility gap at the expense of rare items, and popularity smoothing narrows the utility gap while widening the vulnerability gap.

## 9d. Error-pattern visualisation: confusion matrices of the attack

Required by the guidelines (error pattern visualisation). Script `scripts/14_confusion_matrix.py` (pandas, numpy and matplotlib only; reads the error-analysis files `error_pairs_*` and `error_taus_*`, no new runs). Adaptive attacker, `score` statistic, threshold calibrated at α = 1% on the shadow model, the four error-analysis conditions per model (8.2, 8.7); a pair is predicted member when its statistic is ≥ τ (same rule as `attack.rates`). Counts are means over the 3 seeds; percentages per row. Outputs: `results/figures/confusion_score_alpha1pct.png/.pdf`, `results/tables/confusion_score_alpha1pct.csv`. Other operating points: `--threshold alpha=0.001` or `youden`.

| Model | Condition | TP | FN | FP | TN | TPR (sd) | FPR (sd) | Precision |
|---|---|---|---|---|---|---|---|---|
| BPR-MF | No defence | 1,161 | 48,770 | 616 | 49,315 | 0.023 (0.013) | 0.012 (0.007) | 0.654 |
| BPR-MF | L2 λ = 0.03 | 580 | 49,351 | 488 | 49,443 | 0.012 (0.001) | 0.010 (0.001) | 0.543 |
| BPR-MF | Output perturbation σ = 0.25 | 1,094 | 48,837 | 609 | 49,322 | 0.022 (0.012) | 0.012 (0.007) | 0.646 |
| BPR-MF | Popularity smoothing γ = 0.25 | 1,310 | 48,621 | 605 | 49,326 | 0.026 (0.015) | 0.012 (0.007) | 0.690 |
| LightGCN | No defence | 576 | 49,355 | 457 | 49,474 | 0.012 (0.006) | 0.009 (0.005) | 0.563 |
| LightGCN | L2 λ = 1e-3 | 541 | 49,390 | 495 | 49,436 | 0.011 (0.003) | 0.010 (0.002) | 0.519 |
| LightGCN | Output perturbation σ = 0.25 | 548 | 49,383 | 455 | 49,476 | 0.011 (0.005) | 0.009 (0.004) | 0.546 |
| LightGCN | Popularity smoothing γ = 0.5 | 758 | 49,173 | 496 | 49,435 | 0.015 (0.007) | 0.010 (0.005) | 0.608 |

Check: TPR and FPR equal the adaptive values at 1% in sections 9 and 9b (Table 6 of the results) for every condition.

**Findings.**
1. Precision (share of flagged pairs that are true members) is the most readable summary: 50% is chance, because members and non-members are balanced. Undefended BPR-MF 65%, under L2 54% (close to chance), under popularity smoothing 69%; LightGCN 56%, 52% and 61%.
2. In absolute numbers the attack finds few members at this operating point: for undefended BPR-MF about 1,161 of about 49,900 members, against 616 false accusations.
3. TPR and FPR vary strongly between seeds (sd about 0.013 and 0.007 for BPR-MF) because the shadow threshold transfers differently per seed; the paired AUC changes (9c) remain the more stable comparison.

## 9e. Attack AUC per seed (robustness overview, requested by the supervisor)

Script `scripts/15_auc_per_seed.py` (pandas and matplotlib only; reads the same raw defence files as `13_compare_models.py`, no new runs). Adaptive attacker, `score` statistic by default (the AUC is the same for both attackers). Outputs:
- `results/figures/auc_per_seed_<statistic>.png/.pdf`: 3 rows (defences) x 2 columns (models); every seed shown as its own marker, the mean as a bar, AUC = 0.5 as reference, the error-analysis setting shaded.
- `results/figures/auc_per_seed_delta_<statistic>.png/.pdf`: the same, as the paired change against the undefended model of the same seed.
- `results/tables/auc_per_seed_<statistic>.csv` (appendix): AUC and paired change per seed, mean, sd, and `consistent` (same sign of the change in every seed).

Design choice: a dot plot rather than a box plot, because a box through three values suggests a distribution that is not there.

**Results (`score`, run 25 November 2026).** All numbers agree with sections 9, 9b and 9c.
1. The undefended AUC is identical in all three grids (BPR-MF 0.6250 / 0.6345 / 0.6166, LightGCN 0.5480 / 0.5652 / 0.5561 for seeds 0 / 1 / 2): deterministic retraining reproduces the baseline exactly.
2. Consistent in every seed (same sign of the paired change):
   - BPR-MF L2 λ ≥ 0.03 (λ = 0.03: −0.094; seeds 0.534 / 0.531 / 0.531);
   - LightGCN L2 λ ≥ 0.01 (−0.044 at 0.01; from 0.03 the model is untrained, see 9b);
   - output perturbation at every σ for both models, but small at σ = 0.25 (BPR-MF −0.009, LightGCN −0.003);
   - popularity smoothing raises the AUC at every γ for both models (BPR-MF up to +0.033 at γ = 0.5, LightGCN up to +0.015).
3. Not consistent: weak L2 (λ = 1e-4 and 1e-3 for both models, λ = 0.01 for BPR-MF). Example: BPR-MF λ = 1e-3 changes the AUC by −0.005 / −0.002 / +0.034 in seeds 0 / 1 / 2. Such differences are within the variation that early stopping alone can cause (section 10) and are not interpreted as an effect of the defence.
4. Error-analysis settings: BPR-MF λ = 0.03, both σ = 0.25 and both γ settings are consistent; LightGCN λ = 1e-3 is not (seed 0: +0.005), as already noted in 8.7.
5. The spread of the raw AUC between seeds (about 0.02 for both baselines) is larger than several of the effects, while their paired changes are consistent. This supports reporting paired changes (9c).

## 10. Limitations and caveats (for the Discussion)

- One dataset (MovieLens-1M) and two models (BPR-MF and LightGCN).
- `within_user` partition is an explicit assumption about the attacker (he holds a disjoint part of the history of the same users). This is favourable to the attacker, so the results probably overestimate what an attacker with less similar auxiliary data could achieve. The `by_user` sensitivity check is implemented but was not run (2.2); whether the results hold for an attacker with data from other users remains open (future work).
- Three seeds: standard deviations are rough. Differences between raw values below about 0.01 AUC are not interpretable; changes against the baseline within the same seed (paired) are much more stable (sd often 0.001 to 0.003) and are the better basis for small effects.
- Two selection-rule cases are borderline: BPR-MF output perturbation σ = 0.25 (80.01%) and LightGCN popularity smoothing γ = 0.5 (80.4%).
- Software environment: from 13 November 2026 Windows application control (probably Smart App Control) blocks compiled package files on the author's laptop (first a scipy DLL, from 20 November also pandas). Scripts that could not run locally were run on Google Colab with the same code (error-analysis report), or locally after temporarily changing the setting (confusion matrices). Results do not depend on where they are run; every rerun reproduced the numbers already recorded.
- Early stopping on a noisy validation metric makes the stopping epoch vary between conditions; for small defence strengths that variation, not the defence, can drive differences in AUC.
- Shadow thresholds do not transfer exactly: realised FPR deviates from α. Non-adaptive TPR/FPR must never be read without the realised FPR.
- Validation negatives may accidentally include validation positives; validation items are not excluded when ranking test items (only training items are).
- The attack set is balanced per user, so it does not reflect the natural member/non-member ratio.
- Popularity smoothing: the mechanism behind its effect (popularity as nuisance variance for the attacker) is consistent with the popularity diagnostic (item 9, finding 5) but not tested directly.
- Error analysis: one setting per defence only (8.2), one statistic (`score`), three seeds; groups of user activity and item popularity are correlated with each other and with the number of pairs per group; only differences clearly larger than the seed sd (about 0.01 AUC) should be interpreted. TPR/FPR at α = 1% are small numbers per group (below 0.1), so they are noisy. The Recall@10 of output perturbation in the hit table uses a different noise draw than the main experiment (8.6).
- Error analysis shows only disparities between groups of the data; it says nothing about demographic groups (no such attributes are used).
- LightGCN: the baseline attack is weak (AUC about 0.556, TPR about equal to FPR at α = 1%), so the room for a defence to lower the AUC is small and differences of about 0.01 are within the spread between seeds.
- LightGCN, strong L2 (λ ≥ 0.03): target and shadow models stop early on an almost flat validation curve (best epoch 1 to 5), so these models are essentially untrained and the adaptive attacker's thresholds are calibrated on a barely trained shadow model. The low AUC there reflects an untrained model, not an effective defence.
- The selection rule for the error-analysis strengths (6.9) was made precise after part of the LightGCN results were known; one case (γ = 0.5) is borderline (80.4%).
- Compute: LightGCN was trained on Google Colab (free tier, T4) in several sessions. Runs interrupted by disconnects were repeated from scratch, except L2 for seeds 1 and 2, which used the resumable version of `05_defence_l2.py` (finished lambda values kept, the rest rerun with the same seeds; see finding 6 in 9b). Results come from complete runs only. Two housekeeping errors were found and fixed before analysis (a duplicate copy of a result file that made one seed count twice, and a missing attack file for one seed); aggregation was repeated afterwards and checked against the per-seed outputs.

## 11. Open points

- [x] Within-user partition (2.1), early stopping as standard protocol (3.2), L2 grid extension (6.2), selection rule (6.9) and error-analysis design (section 8): fixed by the author on 26 November 2026.
- [x] Run `scripts/10_popularity_diagnostic.py` and fill in finding 5 (done: chance level, no leak channel).
- [x] **Error analysis / disparate impact** for BPR-MF (scripts 11 and 12; design in section 8, results in section 9).
- [x] LightGCN baseline, output perturbation and popularity smoothing, 3 seeds (section 9b).
- [x] LightGCN L2, 3 seeds (section 9b).
- [x] LightGCN strengths for the error analysis fixed by rule 6.9 (8.7): λ = 1e-3, σ = 0.25, γ = 0.5.
- [x] LightGCN error analysis (scripts 11 and 12, on Colab; section 9b).
- [x] Comparison BPR-MF vs LightGCN (`scripts/13_compare_models.py`; section 9c).
- [x] Error-pattern visualisation (confusion matrices, `14_confusion_matrix.py`; section 9d).
- [ ] Windows application control blocks scipy and pandas locally: decide on a permanent solution (Smart App Control or an organisation policy); meanwhile use Colab or change the setting temporarily.
- [x] Methodology rewritten to match this file; final pipeline flowchart (`pipeline_flowchart_final.pdf/.png/.svg`); drafts of Results, Discussion, Conclusion and Abstract (see AI_USE_LOG.md). [Rewrite in my own words.]
- [x] BPR-MF placeholders in Table 4 filled (validation Recall@20 0.135 ± 0.003; TPR at 0.1% 0.0033, realised FPR 0.16%).
- [ ] Fill the remaining placeholders in the drafts: quantitative literature values (Discussion 5.2), Appendix references, Python version, repository link.
- [x] `by_user` sensitivity check: decided on 24 November 2026 not to run it (time); reported as a limitation (2.2, section 10).
- [ ] Optional: make the aggregation scripts warn when a seed comes from more than one file or is missing.
- [x] Run `scripts/15_auc_per_seed.py` (section 9e; done 25 November 2026).
- [ ] Add the AUC-per-seed figure to the Results and the table to the appendix.
- [ ] Update Methodology (Tables 1 and 2) and the DSECT statement with the points above.

## 12. Change history of the design

- Early stopping was first planned as a defence and a pilot to choose its patience; replaced by a standard protocol for all models (3.2). The pilot was dropped.
- RecBole was considered and rejected (1.1).
- Partition changed from per-user splits only to an explicit target/shadow partition with a `within_user` and a `by_user` mode (2.1, 2.2).
- L2 grid extended from three to five values (6.2).
- Attack evaluation extended with realised FPR, Youden threshold and balanced accuracy (4.4, 4.5), after noticing that shadow thresholds transfer imperfectly.
- Error analysis designed (section 8). Groups: user activity and item popularity. First idea for the settings (σ = 0.5, γ = 0.5) was dropped because utility is then below the popularity baseline and the choice looked attack-informed; replaced by the validation-only rule (8.2). Done for BPR-MF before LightGCN so the pipeline is validated on the fast model; LightGCN follows after its main grid.
- LightGCN run on Google Colab with the same scripts and grids (6.8). Idea of dropping 1e-4 and 1e-3 for LightGCN to save compute was rejected. Idea of using 2 seeds for LightGCN was discussed and not adopted (n = 2 gives no meaningful spread); 3 seeds kept.
- Selection rule for the error-analysis strengths made precise (6.9) after seeing part of the LightGCN results; disclosed there.
- `05_defence_l2.py` made resumable (writes a `.partial` file after every λ, writes the final `.csv` only when all λ are done) because of Colab disconnects; results are unchanged (finding 6 in 9b).
- LightGCN error-analysis settings fixed (8.7) after the complete LightGCN grid and before running its error analysis.
- Model comparison added (`13_compare_models.py`, section 9c), including paired per-seed changes against the baseline. This corrected an earlier reading that the popularity-smoothing effect for LightGCN was too small relative to the spread between seeds (9b, finding 4).
- 18 November 2026: methodology text brought in line with this file (early stopping is standard training, three defences, Table 2 filled in, error analysis section added, RecBole removed from the packages because it was not used). Pipeline flowchart finalised: within-user partition only (the `by_user` check was not run), defence grids, adaptive inference-time defence on the shadow model, error analysis defined, popularity control attack and paired aggregation added.
- 20 November 2026: confusion matrices of the attack added as the error-pattern visualisation (section 9d).
- 24 November 2026: `by_user` sensitivity check (2.2) not run because of time; reported only as a limitation in the discussion. The [CONFIRM] sentence about `by_user` is removed from the methodology, which describes only the within-user partition that was run.
- 25 November 2026: AUC-per-seed overview added at the supervisor's suggestion (section 9e, `15_auc_per_seed.py`).
- 26 November 2026: all "to confirm" decisions (2.1, 6.2, 6.9) set to fixed by the author; disclosures kept. Overfitting analysis for BPR-MF only recorded as 7.3.