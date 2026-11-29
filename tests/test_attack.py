"""Tests for the attack module. Pure NumPy: no model or torch needed."""
import numpy as np
import pytest
from scipy.stats import norm

from mia_recsys.attack import (attack_statistic, auc, calibrate_threshold, evaluate_attack,
                               fit_thresholds, rates, youden_threshold)

N = 50_000


def gaussian_stats(seed, shift=1.0, n=N):
    rng = np.random.default_rng(seed)
    return rng.normal(shift, 1.0, n), rng.normal(0.0, 1.0, n)      # members, non-members


# ---------- thresholds ----------
@pytest.mark.parametrize("alpha", [1e-3, 1e-2, 5e-2])
def test_calibrated_threshold_gives_alpha_on_the_calibration_data(alpha):
    _, nonmem = gaussian_stats(0)
    tau = calibrate_threshold(nonmem, alpha)
    assert abs(np.mean(nonmem >= tau) - alpha) <= 2 / N


def test_threshold_from_shadow_transfers_to_target_with_known_rates():
    sh_mem, sh_non = gaussian_stats(1)
    tg_mem, tg_non = gaussian_stats(2)
    th = fit_thresholds(sh_mem, sh_non, alphas=[1e-2])
    rows = {r["threshold"]: r for r in evaluate_attack(th, tg_mem, tg_non)}
    r = rows["alpha=0.01"]
    assert abs(r["fpr"] - 0.01) < 0.003                                  # realised FPR close to alpha
    expected_tpr = 1 - norm.cdf(norm.ppf(0.99) - 1.0)                    # about 0.092
    assert abs(r["tpr"] - expected_tpr) < 0.012


def test_auc_and_balanced_accuracy_match_theory():
    sh_mem, sh_non = gaussian_stats(3)
    tg_mem, tg_non = gaussian_stats(4)
    th = fit_thresholds(sh_mem, sh_non, alphas=[1e-2])
    rows = {r["threshold"]: r for r in evaluate_attack(th, tg_mem, tg_non)}
    assert abs(rows["youden"]["auc"] - norm.cdf(1 / np.sqrt(2))) < 0.01     # about 0.760
    assert abs(rows["youden"]["balanced_accuracy"] - norm.cdf(0.5)) < 0.01   # about 0.692
    assert abs(rows["youden"]["tau"] - 0.5) < 0.1                            # optimum between the means


def test_no_signal_gives_chance_level():
    mem, non = gaussian_stats(5, shift=0.0)
    tg_mem, tg_non = gaussian_stats(6, shift=0.0)
    th = fit_thresholds(mem, non, alphas=[1e-2])
    rows = {r["threshold"]: r for r in evaluate_attack(th, tg_mem, tg_non)}
    assert abs(rows["youden"]["auc"] - 0.5) < 0.01
    assert abs(rows["alpha=0.01"]["tpr"] - 0.01) < 0.003                 # TPR equals FPR = alpha
    assert abs(rows["youden"]["balanced_accuracy"] - 0.5) < 0.01


def test_rates_and_balanced_accuracy_by_hand():
    mem = np.array([0.9, 0.8, 0.2, 0.7])
    non = np.array([0.1, 0.6, 0.3, 0.4])
    tpr, fpr = rates(mem, non, tau=0.5)
    assert (tpr, fpr) == (0.75, 0.25)
    row = evaluate_attack({"manual": 0.5}, mem, non)[0]
    assert row["balanced_accuracy"] == 0.75
    assert np.isclose(auc(mem, non), 13 / 16)     # 13 of 16 member/non-member pairs ordered correctly
    assert youden_threshold(mem, non) in (0.7, 0.8, 0.9, 0.6)


# ---------- statistics ----------
def make_table_scorer(table):
    return lambda users, items: table[np.asarray(users), np.asarray(items)]


def test_score_statistic_returns_the_observed_scores():
    table = np.arange(20, dtype=float).reshape(4, 5)
    stat = attack_statistic(make_table_scorer(table), [0, 3, 2], [1, 4, 0], kind="score")
    assert np.array_equal(stat, [1.0, 19.0, 10.0])


def test_bpr_loss_statistic_matches_formula_and_is_reproducible():
    rng_t = np.random.default_rng(0)
    table = rng_t.normal(size=(6, 8))
    scorer = make_table_scorer(table)
    users, items, K = np.array([0, 1, 2, 5]), np.array([3, 4, 5, 6]), 7

    stat = attack_statistic(scorer, users, items, "bpr_loss", n_items=8, n_negatives=K,
                            rng=np.random.default_rng(42))
    neg = np.random.default_rng(42).integers(0, 8, size=(len(users), K))     # same draws
    diff = table[users, items][:, None] - table[users[:, None], neg]
    expected = np.log(1.0 / (1.0 + np.exp(-diff))).mean(axis=1)
    assert np.allclose(stat, expected)
    assert (stat <= 0).all()                                                  # log sigmoid <= 0

    again = attack_statistic(scorer, users, items, "bpr_loss", n_items=8, n_negatives=K,
                             rng=np.random.default_rng(42))
    assert np.array_equal(stat, again)


def test_bpr_loss_statistic_is_higher_for_larger_margins():
    table = np.zeros((1, 50))
    table[0, 0], table[0, 1] = 5.0, 1.0           # item 0 stands out more than item 1
    scorer = make_table_scorer(table)
    stat = attack_statistic(scorer, [0, 0], [0, 1], "bpr_loss", n_items=50, n_negatives=200,
                            rng=np.random.default_rng(0))
    assert stat[0] > stat[1]


def test_bpr_loss_needs_rng_and_unknown_kind_fails():
    scorer = make_table_scorer(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        attack_statistic(scorer, [0], [1], "bpr_loss")
    with pytest.raises(ValueError):
        attack_statistic(scorer, [0], [1], "nonsense")