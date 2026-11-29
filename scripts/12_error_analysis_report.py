"""Error analysis, part 2: groups, tables and figure (no training, no GPU; reads the files of script 11).

Two ways to split the target world into three groups of about equal size:
  user_activity    users by their number of training interactions (low / mid / high activity)
  item_popularity  items by their number of training interactions (low / mid / high popularity);
                   the cut points are chosen so that the three groups hold about equally many attack pairs

Per condition (baseline, L2, output perturbation, popularity smoothing) and group we report
  * attack AUC (the ADAPTIVE attacker's statistic) and TPR / FPR at the thresholds he calibrated on his
    shadow model (one global threshold, applied to every group: this is where disparate impact shows up)
  * utility: Recall@10 of the group (per-user recall averaged over users, or the hit rate of the test
    interactions of the items in the group)
and the disparity = largest minus smallest group value. Mean and standard deviation over the seeds.

Run from the project root, after 11_error_analysis_data.py for every seed:
    python scripts/12_error_analysis_report.py [--model bpr_mf] [--statistic score]
Output: results/tables/<model>_error_analysis_{attack,utility,disparity}.csv and
        results/figures/error_analysis_<model>_<statistic>.png / .pdf
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mia_recsys.attack import auc, rates  # noqa: E402
from mia_recsys.config import load_all, project_path  # noqa: E402
from mia_recsys.data import load_table, table_name  # noqa: E402

GROUPS = ("low", "mid", "high")
SCHEMES = ("user_activity", "item_popularity")
CONDITIONS = ("baseline", "l2", "output_perturbation", "popularity_smoothing")
MIN_PER_CLASS = 20          # a group needs at least this many members and non-members for an AUC


# ----------------------------------------------------------------------------- groups
def user_groups(splits: pd.DataFrame) -> pd.Series:
    """0 / 1 / 2 = low / mid / high activity, by training interactions in the target world."""
    t = splits[(splits["world"] == "target") & (splits["split"] == "train")]
    n = t.groupby("user").size()
    return pd.Series(pd.qcut(n.rank(method="first"), 3, labels=False), index=n.index)


def item_train_counts(splits: pd.DataFrame, n_items: int) -> np.ndarray:
    t = splits[(splits["world"] == "target") & (splits["split"] == "train")]
    return np.bincount(t["item"].to_numpy(), minlength=n_items)


def item_group(counts: np.ndarray, items: np.ndarray, cuts) -> np.ndarray:
    c = counts[items]
    return np.where(c <= cuts[0], 0, np.where(c <= cuts[1], 1, 2))


# ----------------------------------------------------------------------------- one seed
def analyse_seed(pairs, taus, hits, splits, n_items):
    """Returns (attack_rows, utility_rows) for one seed."""
    ug = user_groups(splits)
    counts = item_train_counts(splits, n_items)
    first = pairs[pairs["condition"] == pairs["condition"].iloc[0]]
    cuts = np.quantile(counts[first["item"].to_numpy()], [1 / 3, 2 / 3])
    attack_rows, utility_rows = [], []
    seed = int(pairs["seed"].iloc[0])

    for cond, pc in pairs.groupby("condition", sort=False):
        strength = float(pc["strength"].iloc[0])
        tc = taus[taus["condition"] == cond]
        for stat, ps in pc.groupby("statistic", sort=False):
            thr = tc[tc["statistic"] == stat].set_index("threshold")["tau"]
            groupings = {"user_activity": ug.reindex(ps["user"]).to_numpy(),
                         "item_popularity": item_group(counts, ps["item"].to_numpy(), cuts)}
            for scheme, grp in groupings.items():
                for g in range(3):
                    sub = ps[grp == g]
                    mem = sub.loc[sub["label"] == 1, "value"].to_numpy()
                    non = sub.loc[sub["label"] == 0, "value"].to_numpy()
                    row = {"seed": seed, "condition": cond, "strength": strength, "statistic": stat,
                           "scheme": scheme, "group": GROUPS[g], "n_members": len(mem),
                           "n_non_members": len(non), "auc": np.nan}
                    if min(len(mem), len(non)) >= MIN_PER_CLASS:
                        row["auc"] = auc(mem, non)
                        for key, name in (("alpha1pct", "alpha=0.01"), ("youden", "youden")):
                            row[f"tpr_{key}"], row[f"fpr_{key}"] = rates(mem, non, float(thr[name]))
                    attack_rows.append(row)

        hc = hits[hits["condition"] == cond]
        user_recall = hc.groupby("user")["hit"].mean()
        u_grp = ug.reindex(user_recall.index).to_numpy()
        i_grp = item_group(counts, hc["item"].to_numpy(), cuts)
        for g in range(3):
            utility_rows.append({"seed": seed, "condition": cond, "strength": strength,
                                 "scheme": "user_activity", "group": GROUPS[g],
                                 "recall@10": float(user_recall[u_grp == g].mean()),
                                 "n": int((u_grp == g).sum())})
            utility_rows.append({"seed": seed, "condition": cond, "strength": strength,
                                 "scheme": "item_popularity", "group": GROUPS[g],
                                 "recall@10": float(hc.loc[i_grp == g, "hit"].mean()),
                                 "n": int((i_grp == g).sum())})
    return attack_rows, utility_rows


# ----------------------------------------------------------------------------- aggregation
def summarise(rows: pd.DataFrame, keys, values):
    g = rows.groupby(keys, sort=False)[values]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    out["n_seeds"] = rows.groupby(keys, sort=False)["seed"].nunique()
    return out.reset_index()


def disparity(attack: pd.DataFrame, utility: pd.DataFrame) -> pd.DataFrame:
    """Largest minus smallest group value (per seed), then mean and std over seeds."""
    a = (attack.groupby(["seed", "condition", "statistic", "scheme"])["auc"]
         .agg(lambda s: s.max() - s.min()).rename("auc_gap").reset_index())
    u = (utility.groupby(["seed", "condition", "scheme"])["recall@10"]
         .agg(lambda s: s.max() - s.min()).rename("recall_gap").reset_index())
    merged = a.merge(u, on=["seed", "condition", "scheme"])
    return summarise(merged, ["condition", "statistic", "scheme"], ["auc_gap", "recall_gap"])


# ----------------------------------------------------------------------------- figure
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
INK, GRID = "#0b0b0b", "#e4e3df"
STYLE = {"baseline": (GREY, "o", "no defence"), "l2": (BLUE, "s", "L2"),
         "output_perturbation": (ORANGE, "^", "output perturbation"),
         "popularity_smoothing": (AQUA, "D", "popularity smoothing")}


def plot(attack_sum, utility_sum, stat, out_stem, settings):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.2), dpi=200, sharex=True)
    xlabel = {"user_activity": "user activity (training interactions)",
              "item_popularity": "item popularity (training interactions)"}
    panels = [(axes[0, 0], attack_sum[attack_sum["statistic"] == stat], "auc", "user_activity",
               "(a) Attack success by user activity", "attack AUC"),
              (axes[0, 1], attack_sum[attack_sum["statistic"] == stat], "auc", "item_popularity",
               "(b) Attack success by item popularity", "attack AUC"),
              (axes[1, 0], utility_sum, "recall@10", "user_activity",
               "(c) Utility by user activity", "Recall@10"),
              (axes[1, 1], utility_sum, "recall@10", "item_popularity",
               "(d) Utility by item popularity", "Recall@10")]
    for ax, data, col, scheme, title, ylabel in panels:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, colors=GREY)
        for k, cond in enumerate(CONDITIONS):
            d = data[(data["condition"] == cond) & (data["scheme"] == scheme)].set_index("group")
            if d.empty:
                continue
            d = d.loc[list(GROUPS)]
            colour, marker, label = STYLE[cond]
            x = np.arange(3) + (k - 1.5) * 0.07
            ax.errorbar(x, d[f"{col}_mean"], yerr=d[f"{col}_std"].fillna(0), color=colour, marker=marker,
                        markersize=5, linewidth=1.3, elinewidth=0.9, capsize=0, label=label,
                        markeredgecolor="white", markeredgewidth=0.8)
        if col == "auc":
            ax.axhline(0.5, color=GREY, linestyle=(0, (4, 3)), linewidth=0.9)
        ax.set_xticks(range(3))
        ax.set_xticklabels(GROUPS)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK)
        if ax in axes[1]:
            ax.set_xlabel(xlabel[scheme], fontsize=8.5, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=4,
               frameon=False, fontsize=8)
    fig.text(0.5, 0.008, settings, ha="center", va="bottom", fontsize=7, color=GREY)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{out_stem}.png")
    fig.savefig(f"{out_stem}.pdf")


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bpr_mf", choices=["bpr_mf", "lightgcn"])
    parser.add_argument("--statistic", default="score", choices=["score", "bpr_loss"])
    args = parser.parse_args()

    cfg = load_all()
    cfg_data = cfg["data"]
    mode = cfg_data["partition"]["mode"]
    results = project_path(cfg["experiment"]["output"]["results_dir"])
    raw = results / "raw"
    seeds = [s for s in cfg["experiment"]["seeds"]
             if (raw / f"error_pairs_{args.model}_{mode}_seed{s}.csv.gz").exists()]
    if not seeds:
        raise SystemExit("No files found. Run scripts/11_error_analysis_data.py first.")
    print(f"{args.model} | {mode} | seeds found: {seeds}")

    attack_rows, utility_rows, strengths = [], [], {}
    for seed in seeds:
        read = lambda kind: pd.read_csv(raw / f"error_{kind}_{args.model}_{mode}_seed{seed}.csv.gz")
        pairs, taus, hits = read("pairs"), read("taus"), read("hits")
        splits = load_table(table_name("splits", seed, cfg_data), cfg_data)
        a, u = analyse_seed(pairs, taus, hits, splits, int(splits["item"].max()) + 1)
        attack_rows += a
        utility_rows += u
        strengths = pairs.groupby("condition")["strength"].first().to_dict()
    attack, utility = pd.DataFrame(attack_rows), pd.DataFrame(utility_rows)

    a_vals = ["auc", "tpr_alpha1pct", "fpr_alpha1pct", "tpr_youden", "fpr_youden", "n_members", "n_non_members"]
    attack_sum = summarise(attack, ["condition", "strength", "statistic", "scheme", "group"], a_vals)
    utility_sum = summarise(utility, ["condition", "strength", "scheme", "group"], ["recall@10", "n"])
    gap = disparity(attack, utility)

    table_dir = results / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    attack_sum.to_csv(table_dir / f"{args.model}_error_analysis_attack.csv", index=False)
    utility_sum.to_csv(table_dir / f"{args.model}_error_analysis_utility.csv", index=False)
    gap.to_csv(table_dir / f"{args.model}_error_analysis_disparity.csv", index=False)

    pd.set_option("display.width", 220)
    sel = attack_sum[attack_sum["statistic"] == args.statistic]
    for scheme in SCHEMES:
        print(f"\n=== {scheme}: attack AUC (mean over seeds) ===")
        print(sel[sel["scheme"] == scheme].pivot(index="condition", columns="group", values="auc_mean")
              .reindex(index=list(CONDITIONS), columns=list(GROUPS)).round(3).to_string())
        print(f"--- TPR / FPR at the global alpha = 1% threshold ({scheme}) ---")
        t = sel[sel["scheme"] == scheme][["condition", "group", "tpr_alpha1pct_mean", "fpr_alpha1pct_mean"]]
        print(t.round(4).to_string(index=False))
        print(f"\n=== {scheme}: Recall@10 (mean over seeds) ===")
        u = utility_sum[utility_sum["scheme"] == scheme]
        print(u.pivot(index="condition", columns="group", values="recall@10_mean")
              .reindex(index=list(CONDITIONS), columns=list(GROUPS)).round(4).to_string())
    print("\n=== disparity: largest minus smallest group ===")
    print(gap[gap["statistic"] == args.statistic].round(4).to_string(index=False))

    fig_dir = results / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    settings = ("settings: L2 lambda = {l2:g}, noise sigma = {op:g}, popularity gamma = {ps:g} "
                "(mean over {n} seeds, bars = 1 sd)").format(
        l2=strengths.get("l2", float("nan")), op=strengths.get("output_perturbation", float("nan")),
        ps=strengths.get("popularity_smoothing", float("nan")), n=len(seeds))
    stem = fig_dir / f"error_analysis_{args.model}_{args.statistic}"
    plot(attack_sum, utility_sum, args.statistic, stem, settings)
    print(f"\nTables in {table_dir}; figure {stem}.png and .pdf")


if __name__ == "__main__":
    main()