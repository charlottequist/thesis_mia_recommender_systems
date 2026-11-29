"""Comparison of the two recommenders (BPR-MF and LightGCN): same defences, same attack, side by side.

What it makes (statistic `score` by default, adaptive attacker; the AUC is the same for both attackers):
  1. Table  results/tables/model_comparison_defences.csv
     per model, defence and strength: attack AUC and Recall@10 (mean and sd over seeds), and the
     CHANGE against the model's own undefended baseline, computed per seed first (paired) and then
     averaged: delta AUC and the relative change in Recall@10 (%). Plus validation Recall@20 as % of
     the baseline (the quantity the selection rule 6.9 uses).
  2. Figure results/figures/model_comparison_<statistic>.png / .pdf
     one panel per defence: attack AUC against Recall@10 for both models (mean +- 1 sd over seeds),
     with chance (AUC 0.5) and the popularity baseline as reference lines.
  3. Table  results/tables/model_comparison_error_analysis.csv  (only if both error-analysis
     reports exist): the disparity (largest minus smallest group) per model, condition and scheme,
     with the strength that was used per model.

Only pandas and matplotlib are needed (no sklearn / scipy), so it also runs where those are blocked.

Run from the project root, after 06_aggregate_defences.py / 12_error_analysis_report.py for both models:
    python scripts/13_compare_models.py [--statistic score]
Reads: results/raw/defence_<defence>_<model>_<mode>_seed*.csv
       results/raw/exp1_<model>_<mode>_seed*_utility.csv          (popularity baseline)
       results/tables/<model>_error_analysis_disparity.csv          (optional)
       results/raw/error_taus_<model>_<mode>_seed*.csv.gz           (optional, strengths used)
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from mia_recsys.config import load_all, project_path  # noqa: E402

MODELS = [("bpr_mf", "BPR-MF"), ("lightgcn", "LightGCN")]
DEFENCES = [("l2", "L2 regularisation", r"$\lambda$"),
            ("output_perturbation", "Output perturbation", r"$\sigma$"),
            ("popularity_smoothing", "Popularity smoothing", r"$\gamma$")]

# Same palette as 07_plot_tradeoff.py (categorical slots 1 and 2, text tokens).
COLOUR = {"bpr_mf": "#2a78d6", "lightgcn": "#eb6834"}
MARKER = {"bpr_mf": "o", "lightgcn": "s"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def fmt(x):
    return f"{x:g}"


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def per_seed(results, defence, model, mode, statistic):
    """One row per seed and strength: AUC, Recall@10, validation Recall@20 (adaptive attacker)."""
    files = sorted((results / "raw").glob(f"defence_{defence}_{model}_{mode}_seed*.csv"))
    if not files:
        return None
    seen = {}
    for f in files:                                    # guard against copies of the same seed
        seed = int(pd.read_csv(f, usecols=["seed"])["seed"].iloc[0])
        if seed in seen:
            raise SystemExit(f"Seed {seed} of {defence}/{model} is in two files: {seen[seed].name} "
                             f"and {f.name}. Remove the copy and run again.")
        seen[seed] = f
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[(d["statistic"] == statistic) & (d["attacker"] == "adaptive")]
    cols = {"auc": ("auc", "first"), "recall": ("recall@10", "first")}
    if "val_recall@20" in d.columns:
        cols["val"] = ("val_recall@20", "first")
    return d.groupby(["seed", "strength"]).agg(**cols).reset_index()


def popularity(results, model, mode):
    files = sorted((results / "raw").glob(f"exp1_{model}_{mode}_seed*_utility.csv"))
    if not files:
        return None
    u = pd.concat([pd.read_csv(f) for f in files])
    return float(u.loc[u["ranker"] == "popularity", "recall@10"].mean())


def summarise(rows):
    """Mean/sd per strength, plus paired changes against the strength-0 row of the same seed."""
    base = rows[rows["strength"] == 0].set_index("seed")
    r = rows.copy()
    r["d_auc"] = r["auc"] - r["seed"].map(base["auc"])
    r["rel_recall"] = 100 * (r["recall"] / r["seed"].map(base["recall"]) - 1)
    agg = {"auc_mean": ("auc", "mean"), "auc_sd": ("auc", "std"),
           "recall10_mean": ("recall", "mean"), "recall10_sd": ("recall", "std"),
           "delta_auc_mean": ("d_auc", "mean"), "delta_auc_sd": ("d_auc", "std"),
           "recall10_change_pct_mean": ("rel_recall", "mean"),
           "recall10_change_pct_sd": ("rel_recall", "std"),
           "n_seeds": ("seed", "nunique")}
    out = r.groupby("strength").agg(**agg).reset_index()
    if "val" in r.columns:                             # rule 6.9: ratio of the means over seeds
        val = r.groupby("strength")["val"].mean()
        out["val_recall20_pct_of_baseline"] = (100 * val / val.loc[0]).values
    return out


def error_analysis(results, mode):
    """Disparity tables of both models side by side, with the strength each model used."""
    parts = []
    for model, name in MODELS:
        f = results / "tables" / f"{model}_error_analysis_disparity.csv"
        if not f.exists():
            print(f"(no error-analysis table for {name} yet: {f.name})")
            return None
        gap = pd.read_csv(f)
        taus = sorted((results / "raw").glob(f"error_taus_{model}_{mode}_seed*.csv.gz"))
        if taus:
            strength = (pd.concat([pd.read_csv(t, usecols=["condition", "strength"]) for t in taus])
                        .drop_duplicates("condition").set_index("condition")["strength"])
            gap["strength"] = gap["condition"].map(strength)
        gap.insert(0, "model", name)
        parts.append(gap)
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--statistic", default="score", choices=["score", "bpr_loss"])
    args = parser.parse_args()

    cfg = load_all()
    mode = cfg["data"]["partition"]["mode"]
    results = project_path(cfg["experiment"]["output"]["results_dir"])

    # ---------------- table 1: defences, both models ----------------
    tables, seeds_used = [], {}
    for defence, _, _ in DEFENCES:
        for model, name in MODELS:
            rows = per_seed(results, defence, model, mode, args.statistic)
            if rows is None:
                print(f"(missing: {defence} for {name})")
                continue
            seeds_used[(defence, model)] = sorted(int(s) for s in rows["seed"].unique())
            t = summarise(rows)
            t.insert(0, "defence", defence)
            t.insert(0, "model", name)
            tables.append(t)
    if not tables:
        raise SystemExit("No defence results found. Run the defence scripts first.")
    table = pd.concat(tables, ignore_index=True)
    for key, s in seeds_used.items():
        if len(s) < 3:
            print(f"WARNING: {key[0]} / {key[1]} has only seeds {s}; its sd is not meaningful.")

    table_dir = results / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    out1 = table_dir / "model_comparison_defences.csv"
    table.to_csv(out1, index=False)

    pd.set_option("display.width", 220)
    pops = {name: popularity(results, model, mode) for model, name in MODELS}
    print(f"Model comparison | {mode} | statistic {args.statistic} | adaptive attacker")
    print("popularity baseline Recall@10: "
          + ", ".join(f"{n} {p:.4f}" for n, p in pops.items() if p is not None))
    show = ["model", "strength", "auc_mean", "auc_sd", "delta_auc_mean", "delta_auc_sd",
            "recall10_mean", "recall10_change_pct_mean"]
    if "val_recall20_pct_of_baseline" in table.columns:
        show.append("val_recall20_pct_of_baseline")
    for defence, title, _ in DEFENCES:
        part = table[table["defence"] == defence]
        if part.empty:
            continue
        print(f"\n=== {title} ===")
        print(part[show].round(4).to_string(index=False))

    # ---------------- figure: one panel per defence ----------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=200, sharey=True)
    for ax, (defence, title, sym) in zip(axes, DEFENCES):
        style_axes(ax)
        for model, name in MODELS:
            part = table[(table["model"] == name) & (table["defence"] == defence)]
            if part.empty:
                continue
            c = COLOUR[model]
            ax.plot(part["recall10_mean"], part["auc_mean"], color=c, linewidth=1.3, zorder=3)
            ax.errorbar(part["recall10_mean"], part["auc_mean"], xerr=part["recall10_sd"].fillna(0),
                        yerr=part["auc_sd"].fillna(0), fmt="none", ecolor=c, elinewidth=0.9,
                        capsize=0, zorder=3)
            ax.scatter(part["recall10_mean"], part["auc_mean"], s=30, marker=MARKER[model], color=c,
                       edgecolors="white", linewidths=1.1, zorder=4, label=name)
            # label the undefended point and the strongest strength only (the line shows the order)
            first, last = part.iloc[0], part.iloc[-1]
            ax.annotate("no defence", (first["recall10_mean"], first["auc_mean"]), xytext=(6, 5),
                        textcoords="offset points", fontsize=7, color=c)
            dy = 6 if model == "bpr_mf" else -12           # keep the two labels apart
            ax.annotate(f"{sym} = {fmt(last['strength'])}", (last["recall10_mean"], last["auc_mean"]),
                        xytext=(6, dy), textcoords="offset points", fontsize=7, color=c)
        ax.axhline(0.5, color=INK2, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
        pop = [p for p in pops.values() if p is not None]
        if pop:
            ax.axvline(sum(pop) / len(pop), color=INK2, linestyle=":", linewidth=0.9, zorder=1)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("utility: Recall@10 (higher is better)", fontsize=8.5, color=INK)
    axes[0].set_ylabel(f"attack AUC, {args.statistic} statistic\n(lower is better)", fontsize=8.5,
                       color=INK)
    # reference-line labels once, in the first panel
    lo, hi = axes[0].get_xlim()
    axes[0].text(hi, 0.5, "chance  ", ha="right", va="bottom", fontsize=7, color=INK2)
    pop = [p for p in pops.values() if p is not None]
    if pop:
        axes[0].text(sum(pop) / len(pop), axes[0].get_ylim()[1], " popularity", rotation=90,
                     ha="left", va="top", fontsize=7, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8, ncol=2)
    for text in leg.get_texts():
        text.set_color(INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    fig_dir = results / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = fig_dir / f"model_comparison_{args.statistic}"
    fig.savefig(f"{stem}.png")
    fig.savefig(f"{stem}.pdf")

    # ---------------- table 2: error analysis, both models ----------------
    gap = error_analysis(results, mode)
    out2 = None
    if gap is not None:
        gap = gap[gap["statistic"] == args.statistic]
        out2 = table_dir / "model_comparison_error_analysis.csv"
        gap.to_csv(out2, index=False)
        cols = ["model", "scheme", "condition"] + (["strength"] if "strength" in gap.columns else []) \
            + ["auc_gap_mean", "auc_gap_std", "recall_gap_mean", "recall_gap_std"]
        print("\n=== Error analysis: disparity (largest minus smallest group) ===")
        print(gap.sort_values(["scheme", "condition", "model"])[cols].round(4).to_string(index=False))

    print(f"\nWritten: {out1}")
    if out2 is not None:
        print(f"Written: {out2}")
    print(f"Written: {stem}.png and {stem}.pdf")


if __name__ == "__main__":
    main()