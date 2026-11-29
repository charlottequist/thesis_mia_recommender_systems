"""Step 4: combine the per-seed results of experiment 1 into one table (mean and std over seeds).

Run from the project root, after 02_experiment1.py has been run for every seed:
    python scripts/04_aggregate.py [--model bpr_mf]
Reads : results/raw/exp1_<model>_<mode>_seed*_attack.csv  (and ..._utility.csv)
Writes: results/tables/exp1_<model>_attack_summary.csv  and  ..._utility_summary.csv
"""
import argparse

import pandas as pd

from mia_recsys.config import load_all, project_path

ATTACK_COLUMNS = ["tpr", "fpr", "balanced_accuracy", "auc"]


def summarise(frame, group_cols, value_cols):
    """Mean and sample standard deviation (ddof=1) over seeds, plus the number of seeds."""
    grouped = frame.groupby(group_cols, sort=False)[value_cols]
    out = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
    out["n_seeds"] = frame.groupby(group_cols, sort=False)["seed"].nunique()
    return out.reset_index()


def load_all_seeds(raw_dir, pattern):
    files = sorted(raw_dir.glob(pattern))
    if not files:
        return None, []
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True), files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bpr_mf", choices=["bpr_mf", "lightgcn"])
    args = parser.parse_args()

    cfg = load_all()
    mode = cfg["data"]["partition"]["mode"]
    results = project_path(cfg["experiment"]["output"]["results_dir"])
    raw_dir, table_dir = results / "raw", results / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp1_{args.model}_{mode}"
    pd.set_option("display.width", 200)

    attack, files = load_all_seeds(raw_dir, f"{stem}_seed*_attack.csv")
    if attack is None:
        raise SystemExit(f"No files found: {raw_dir / (stem + '_seed*_attack.csv')}. "
                         "Run scripts/02_experiment1.py first.")
    seeds = sorted(attack["seed"].unique())
    print(f"{args.model} | {mode} | seeds found: {seeds}")
    if len(seeds) < 3:
        print("WARNING: fewer than 3 seeds, the standard deviation is not meaningful yet.")

    table = summarise(attack, ["statistic", "threshold"], ATTACK_COLUMNS)
    table.to_csv(table_dir / f"{args.model}_exp1_attack_summary.csv", index=False)
    print("\n=== Attack, mean and std over seeds ===")
    print(table.round(4).to_string(index=False))

    util, _ = load_all_seeds(raw_dir, f"{stem}_seed*_utility.csv")
    if util is None:
        print("\n(No utility files yet: run 02_experiment1.py again for each seed.)")
    else:
        value_cols = [c for c in util.columns if c not in ("model", "seed", "ranker")]
        util_table = summarise(util, ["ranker"], value_cols)
        util_table.to_csv(table_dir / f"{args.model}_exp1_utility_summary.csv", index=False)
        print("\n=== Utility (target test set), mean and std over seeds ===")
        print(util_table.round(4).to_string(index=False))

    print(f"\nTables written to {table_dir}")


if __name__ == "__main__":
    main()