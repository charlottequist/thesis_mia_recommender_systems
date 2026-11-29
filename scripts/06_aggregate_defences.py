"""Combine the per-seed defence results into one table (mean and std over seeds).

Run from the project root, after 05_defence_l2.py has been run for every seed:
    python scripts/06_aggregate_defences.py [--defence l2] [--model bpr_mf]
Reads : results/raw/defence_<defence>_<model>_<mode>_seed*.csv
Writes: results/tables/<model>_defence_<defence>_summary.csv
"""
import argparse

import pandas as pd

from mia_recsys.config import load_all, project_path

GROUP = ["attacker", "strength", "statistic", "threshold"]
VALUES = ["tpr", "fpr", "balanced_accuracy", "auc",
          "recall@10", "ndcg@10", "val_recall@20", "gap_at_best", "best_epoch_target"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--defence", default="l2")
    parser.add_argument("--model", default="bpr_mf", choices=["bpr_mf", "lightgcn"])
    args = parser.parse_args()

    cfg = load_all()
    mode = cfg["data"]["partition"]["mode"]
    results = project_path(cfg["experiment"]["output"]["results_dir"])
    files = sorted((results / "raw").glob(f"defence_{args.defence}_{args.model}_{mode}_seed*.csv"))
    if not files:
        raise SystemExit("No result files found. Run the defence script first.")
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    seeds = sorted(data["seed"].unique())
    print(f"{args.defence} | {args.model} | {mode} | seeds found: {seeds}")
    if len(seeds) < 3:
        print("WARNING: fewer than 3 seeds, the standard deviation is not meaningful yet.")

    values = [v for v in VALUES if v in data.columns]
    grouped = data.groupby(GROUP, sort=False)[values]
    table = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
    table["n_seeds"] = data.groupby(GROUP, sort=False)["seed"].nunique()
    table = table.reset_index().sort_values(["attacker", "statistic", "threshold", "strength"])

    table_dir = results / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    out = table_dir / f"{args.model}_defence_{args.defence}_summary.csv"
    table.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    show = table[(table["statistic"] == "score") & table["threshold"].isin(["alpha=0.01", "youden"])]
    print("\n=== 'score' attack: mean over seeds ===")
    print(show[["attacker", "strength", "threshold", "tpr_mean", "fpr_mean", "balanced_accuracy_mean",
                "auc_mean", "auc_std"]].round(4).to_string(index=False))
    util = table.drop_duplicates(["strength"])[["strength", "recall@10_mean", "ndcg@10_mean",
                                                "val_recall@20_mean", "best_epoch_target_mean"]]
    print("\n=== Utility: mean over seeds ===")
    print(util.round(4).to_string(index=False))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()