"""Privacy-utility figure for one defence (default: L2 regularisation).

Left panel : attack AUC against utility (Recall@10) - one point per defence strength,
             mean over seeds with +-1 sd bars, small dots = single seeds.
Right panel: true-positive rate at a nominal 1% false-positive rate, for the adaptive and the
             non-adaptive attacker (the non-adaptive attacker uses thresholds that no longer fit
             the defended model, so its TPR can collapse to 0 without any extra privacy).

Run from the project root, after 05_defence_l2.py (all seeds):
    python scripts/07_plot_tradeoff.py [--defence l2] [--model bpr_mf] [--statistic score]
Writes: results/figures/tradeoff_<model>_<defence>_<statistic>.png and .pdf
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from mia_recsys.config import load_all, project_path  # noqa: E402

SYMBOL = {"l2": r"$\lambda$", "output_perturbation": r"$\sigma$", "popularity_smoothing": r"$\gamma$"}

# Palette (reference palette, light mode): categorical slots 1 and 2, text tokens.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def load(results, defence, model, mode, statistic):
    files = sorted((results / "raw").glob(f"defence_{defence}_{model}_{mode}_seed*.csv"))
    if not files:
        raise SystemExit("No result files found. Run the defence script first.")
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return data[data["statistic"] == statistic], sorted(data["seed"].unique())


def popularity_utility(results, model, mode):
    files = sorted((results / "raw").glob(f"exp1_{model}_{mode}_seed*_utility.csv"))
    if not files:
        return None
    u = pd.concat([pd.read_csv(f) for f in files])
    return float(u.loc[u["ranker"] == "popularity", "recall@10"].mean())


def fmt(x):
    return f"{x:g}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--defence", default="l2")
    parser.add_argument("--model", default="bpr_mf", choices=["bpr_mf", "lightgcn"])
    parser.add_argument("--statistic", default="score", choices=["score", "bpr_loss"])
    args = parser.parse_args()

    cfg = load_all()
    mode = cfg["data"]["partition"]["mode"]
    results = project_path(cfg["experiment"]["output"]["results_dir"])
    d, seeds = load(results, args.defence, args.model, mode, args.statistic)
    pop = popularity_utility(results, args.model, mode)

    # per seed and strength: AUC and Recall@10 (identical for both attackers)
    base = (d[d["attacker"] == "adaptive"].groupby(["seed", "strength"])
            .agg(auc=("auc", "first"), util=("recall@10", "first")).reset_index())
    tpr = (d[d["threshold"] == "alpha=0.01"].groupby(["attacker", "seed", "strength"])["tpr"]
           .first().reset_index())
    mean = base.groupby("strength")[["auc", "util"]].mean()
    std = base.groupby("strength")[["auc", "util"]].std().fillna(0.0)
    strengths = list(mean.index)

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=200)
    sym = SYMBOL.get(args.defence, "strength")

    # ---------------- panel a: AUC against utility ----------------
    style_axes(ax1)
    ax1.scatter(base["util"], base["auc"], s=9, color=BLUE, alpha=0.30, linewidths=0, zorder=2)
    ax1.plot(mean["util"], mean["auc"], color=BLUE, linewidth=1.4, zorder=3)
    ax1.errorbar(mean["util"], mean["auc"], xerr=std["util"], yerr=std["auc"], fmt="none",
                 ecolor=BLUE, elinewidth=1.0, capsize=0, zorder=3)
    ax1.scatter(mean["util"], mean["auc"], s=34, color=BLUE, edgecolors="white",
                linewidths=1.2, zorder=4)
    ax1.axhline(0.5, color=INK2, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
    ax1.text(ax1.get_xlim()[1], 0.5, "chance  ", ha="right", va="bottom", fontsize=7.5, color=INK2)
    if pop is not None:
        ax1.axvline(pop, color=INK2, linestyle=":", linewidth=0.9, zorder=1)
        ax1.text(pop, 0.5 + 0.005, " popularity", rotation=90, ha="left", va="bottom",
                 fontsize=7.5, color=INK2)

    # labels: nearby points share one label so they do not overlap
    near = [s for s in strengths if abs(mean.loc[s, "util"] - mean.loc[strengths[0], "util"]) < 0.004
            and abs(mean.loc[s, "auc"] - mean.loc[strengths[0], "auc"]) < 0.015]
    if len(near) > 1:
        x = mean.loc[near, "util"].mean()
        y = mean.loc[near, "auc"].max() + std.loc[near, "auc"].max()
        ax1.annotate(f"{sym} = {fmt(near[0])} to {fmt(near[-1])}", (x, y), xytext=(0, 5),
                     textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    for s in strengths:
        if s in near:
            continue
        ax1.annotate(f"{sym} = {fmt(s)}", (mean.loc[s, "util"], mean.loc[s, "auc"]),
                     xytext=(7, 6), textcoords="offset points", fontsize=7.5, color=INK)
    ax1.set_xlabel("utility: Recall@10 (higher is better)", fontsize=8.5, color=INK)
    ax1.set_ylabel(f"attack AUC, {args.statistic} statistic (lower is better)", fontsize=8.5, color=INK)
    ax1.set_title("(a) Privacy against utility", fontsize=9, color=INK, loc="left")

    # ---------------- panel b: TPR at 1% nominal FPR, by defence strength ----------------
    style_axes(ax2)
    pos = {s: i for i, s in enumerate(strengths)}          # equally spaced strengths
    series = [("adaptive", "adaptive attacker", BLUE, "o", -0.07),
              ("non_adaptive", "non-adaptive attacker", ORANGE, "s", 0.07)]
    ax2.axhline(0.01, color=INK2, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1,
                label="nominal FPR (1%)")
    for key, label, colour, marker, dodge in series:
        t = tpr[tpr["attacker"] == key]
        m, sd = t.groupby("strength")["tpr"].mean().loc[strengths], \
            t.groupby("strength")["tpr"].std().fillna(0.0).loc[strengths]
        x = [pos[s] + dodge for s in strengths]
        ax2.plot(x, m.values, color=colour, linewidth=1.4, label=label, zorder=3)
        ax2.errorbar(x, m.values, yerr=sd.values, fmt="none", ecolor=colour, elinewidth=1.0,
                     capsize=0, zorder=3)
        ax2.scatter(x, m.values, s=30, marker=marker, color=colour, edgecolors="white",
                    linewidths=1.2, zorder=4)
    ax2.set_xticks(range(len(strengths)))
    ax2.set_xticklabels([fmt(s) for s in strengths])
    ax2.set_xlabel(f"defence strength {sym}", fontsize=8.5, color=INK)
    ax2.set_ylabel("TPR at nominal 1% FPR", fontsize=8.5, color=INK)
    ax2.set_title("(b) Attacker knowledge", fontsize=9, color=INK, loc="left")
    ax2.set_ylim(bottom=-0.006)
    leg = ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    for text in leg.get_texts():
        text.set_color(INK)

    fig.tight_layout(w_pad=2.0)
    out_dir = results / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"tradeoff_{args.model}_{args.defence}_{args.statistic}"
    fig.savefig(f"{stem}.png")
    fig.savefig(f"{stem}.pdf")
    print(f"seeds used: {[int(s) for s in seeds]}")
    print(f"Written: {stem}.png and {stem}.pdf")


if __name__ == "__main__":
    main()