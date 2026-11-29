"""Diagnostic: how well does the popularity of an item ALONE separate members from non-members?

A "model-free attack": the statistic is log(1 + n_i), with n_i = number of training interactions of
item i in the world that is attacked. Same procedure as the real attack: thresholds from the shadow
world, evaluated on the target world; AUC and the usual operating points.

Two variants:
  raw            members and non-members both get n_i as it is in the training data. A member pair is
                 itself part of the training data, so it adds 1 to its own item's count.
  leave_one_out  for members the pair's own contribution is removed (n_i - 1), so only "real"
                 popularity differences between members and non-members are left.

Reading the result (see the thesis text on popularity smoothing):
  AUC about 0.5 in both variants -> popularity says nothing about membership.
  raw above 0.5, leave_one_out about 0.5 -> the signal is only the pair's own count (a leak that
                 the smoothing penalty, computed from training counts, can carry).
  both above 0.5 -> members are genuinely more (or less) popular items than non-members.

Needs no trained model, so it runs in seconds. Run from the project root:
    python scripts/10_popularity_diagnostic.py
Output: results/raw/diagnostic_popularity_<mode>_seed<k>.csv, results/tables/popularity_diagnostic_summary.csv
"""
import numpy as np
import pandas as pd

from mia_recsys.attack import auc, evaluate_attack, fit_thresholds
from mia_recsys.config import load_all, project_path
from mia_recsys.data import load_table, table_name

VARIANTS = ("raw", "leave_one_out")


def popularity_statistic(members, train_items, n_items, world, variant):
    """log(1 + n_i) for the member and non-member pairs of one world."""
    counts = np.bincount(np.asarray(train_items, dtype=np.int64), minlength=n_items).astype(float)
    m = members[members["world"] == world]
    label = m["label"].to_numpy()
    n = counts[m["item"].to_numpy()]
    if variant == "leave_one_out":
        n = n - (label == 1)                       # a member pair is part of its own item's count
    stat = np.log1p(n)
    return stat[label == 1], stat[label == 0]


def diagnose(splits, members, n_items, alphas, seed):
    train = splits[splits["split"] == "train"]
    train_items = {w: train.loc[train["world"] == w, "item"].to_numpy() for w in ("shadow", "target")}
    rows = []
    for variant in VARIANTS:
        stats = {w: popularity_statistic(members, train_items[w], n_items, w, variant)
                 for w in ("shadow", "target")}
        thresholds = fit_thresholds(stats["shadow"][0], stats["shadow"][1], alphas)
        for row in evaluate_attack(thresholds, *stats["target"]):
            rows.append({"seed": seed, "variant": variant, "shadow_auc": auc(*stats["shadow"]), **row})
    return pd.DataFrame(rows)


def main():
    cfg = load_all()
    cfg_data, cfg_exp = cfg["data"], cfg["experiment"]
    mode = cfg_data["partition"]["mode"]
    results = project_path(cfg_exp["output"]["results_dir"])
    (results / "raw").mkdir(parents=True, exist_ok=True)
    (results / "tables").mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    per_seed = []
    for seed in cfg_exp["seeds"]:
        splits = load_table(table_name("splits", seed, cfg_data), cfg_data)
        members = load_table(table_name("members", seed, cfg_data), cfg_data)
        n_items = int(splits["item"].max()) + 1
        out = diagnose(splits, members, n_items, cfg_exp["attack"]["alpha"], seed)
        out.to_csv(results / "raw" / f"diagnostic_popularity_{mode}_seed{seed}.csv", index=False)
        per_seed.append(out)
    data = pd.concat(per_seed, ignore_index=True)

    youden = data[data["threshold"] == "youden"].set_index(["variant", "seed"])
    one_pct = data[data["threshold"] == "alpha=0.01"].set_index(["variant", "seed"])
    table = pd.DataFrame({
        "auc_target": youden["auc"], "auc_shadow": youden["shadow_auc"],
        "balanced_accuracy_youden": youden["balanced_accuracy"],
        "tpr_at_1pct": one_pct["tpr"], "fpr_at_1pct": one_pct["fpr"],
    }).reset_index()

    print(f"Popularity-only attack | partition {mode} | seeds {list(cfg_exp['seeds'])}")
    print("\n=== per seed ===")
    print(table.round(4).to_string(index=False))

    grouped = table.drop(columns="seed").groupby("variant", sort=False)
    summary = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std")).reset_index()
    summary.to_csv(results / "tables" / "popularity_diagnostic_summary.csv", index=False)
    print("\n=== mean and std over seeds (chance: AUC 0.5) ===")
    print(summary.round(4).to_string(index=False))
    print(f"\nWritten to {results / 'tables' / 'popularity_diagnostic_summary.csv'}")


if __name__ == "__main__":
    main()