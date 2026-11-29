"""Attack AUC per seed, per model and per defence strength: is an effect consistent across seeds?

With three seeds a mean +- sd says little; the three values themselves show whether an effect appears in
every seed. This script shows every seed instead of a box plot (a box through three points would suggest
a distribution that is not there).

What it makes (statistic `score` by default, adaptive attacker; the AUC is the same for both attackers):
  1. Figure results/figures/auc_per_seed_<statistic>.png / .pdf
     3 rows (defences) x 2 columns (BPR-MF, LightGCN). x = defence strength (0 = no defence),
     y = attack AUC. One marker per seed (circle = seed 0, triangle = seed 1, square = seed 2), a thin
     line connecting the same seed across strengths, a black bar for the mean, a dashed line at
     AUC = 0.5 (chance) and a shaded band at the strength used in the error analysis.
  2. Figure results/figures/auc_per_seed_delta_<statistic>.png / .pdf
     the same layout, but y = change in AUC against the undefended model OF THE SAME SEED (paired).
     A line at 0 = no change. Points below 0 in every seed = a consistent reduction.
  3. Table  results/tables/auc_per_seed_<statistic>.csv   (for the appendix)
     per model, defence and strength: AUC per seed, mean and sd, the paired change per seed, its mean
     and sd, and `consistent` = whether the change has the same sign in every seed.

Only pandas and matplotlib are needed (no sklearn / scipy), so it also runs where those are blocked.

Run from the project root, after the defence scripts (all seeds) for both models:
    python scripts/15_auc_per_seed.py [--statistic score]
Reads: results/raw/defence_<defence>_<model>_<mode>_seed*.csv
       results/raw/error_taus_<model>_<mode>_seed*.csv.gz       (optional: strengths of the error analysis)
"""
import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import pandas as pd  # noqa: E402

from mia_recsys.config import load_all, project_path  # noqa: E402

MODELS = [("bpr_mf", "BPR-MF"), ("lightgcn", "LightGCN")]
DEFENCES = [("l2", "L2 regularisation", r"$\lambda$"),
            ("output_perturbation", "Output perturbation", r"$\sigma$"),
            ("popularity_smoothing", "Popularity smoothing", r"$\gamma$")]

# Same palette and styling as 07_plot_tradeoff.py and 13_compare_models.py.
COLOUR = {"bpr_mf": "#2a78d6", "lightgcn": "#eb6834"}
SEED_MARKER = {0: "o", 1: "^", 2: "s"}
INK, INK2, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"


def fmt(x):
    """Strength label: 0, 1e-04 -> 10^-4 style for L2, plain otherwise."""
    if x == 0:
        return "0"
    if x < 0.01:
        exp = int(round(math.log10(x)))
        if abs(x - 10 ** exp) < 1e-12:
            return rf"$10^{{{exp}}}$"
    return f"{x:g}"


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7.5)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def per_seed(results, defence, model, mode, statistic):
    """One row per seed and strength: attack AUC (adaptive attacker; the AUC does not depend on it)."""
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
    rows = d.groupby(["seed", "strength"]).agg(auc=("auc", "first")).reset_index()
    base = rows[rows["strength"] == 0].set_index("seed")["auc"]
    if base.empty:
        raise SystemExit(f"{defence}/{model}: no strength-0 (undefended) rows; cannot pair.")
    rows["d_auc"] = rows["auc"] - rows["seed"].map(base)
    return rows


def used_strengths(results, model, mode):
    """Strength per defence used in the error analysis (from error_taus files), or {} if absent."""
    taus = sorted((results / "raw").glob(f"error_taus_{model}_{mode}_seed*.csv.gz"))
    if not taus:
        return {}
    t = pd.concat([pd.read_csv(f, usecols=["condition", "strength"]) for f in taus])
    return t.drop_duplicates("condition").set_index("condition")["strength"].to_dict()


def wide_table(rows, model_name, defence):
    """Appendix table: one row per strength, AUC and paired change per seed, plus summaries."""
    auc = rows.pivot(index="strength", columns="seed", values="auc")
    dlt = rows.pivot(index="strength", columns="seed", values="d_auc")
    out = pd.DataFrame(index=auc.index)
    for s in auc.columns:
        out[f"auc_seed{s}"] = auc[s]
    out["auc_mean"] = auc.mean(axis=1)
    out["auc_sd"] = auc.std(axis=1)
    for s in dlt.columns:
        out[f"delta_auc_seed{s}"] = dlt[s]
    out["delta_auc_mean"] = dlt.mean(axis=1)
    out["delta_auc_sd"] = dlt.std(axis=1)
    sign = dlt.apply(lambda r: "yes" if (r < 0).all() or (r > 0).all() else "no", axis=1)
    out["consistent"] = sign.where(out.index != 0, "")   # not defined for the baseline itself
    out["n_seeds"] = auc.notna().sum(axis=1)
    out = out.reset_index()
    out.insert(0, "defence", defence)
    out.insert(0, "model", model_name)
    return out


def draw(data, used, y, ylabel, ref, ref_label, statistic, path_stem):
    """3 x 2 grid of dot plots; `y` is 'auc' or 'd_auc'."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 7.6), dpi=200, sharey="row")
    for r, (defence, title, sym) in enumerate(DEFENCES):
        for c, (model, name) in enumerate(MODELS):
            ax = axes[r, c]
            style_axes(ax)
            rows = data.get((defence, model))
            if rows is None:
                ax.text(0.5, 0.5, "no results", ha="center", va="center", transform=ax.transAxes,
                        fontsize=8, color=INK2)
                continue
            strengths = sorted(rows["strength"].unique())
            pos = {s: i for i, s in enumerate(strengths)}   # categorical x: grids are not evenly spaced
            col = COLOUR[model]
            # band at the strength used in the error analysis
            s_used = used.get(model, {}).get(defence)
            if s_used is not None and s_used in pos:
                ax.axvspan(pos[s_used] - 0.4, pos[s_used] + 0.4, color=BAND, zorder=0)
            ax.axhline(ref, color=INK2, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
            # one thin line and one marker shape per seed (small horizontal offset so points don't hide)
            seeds = sorted(rows["seed"].unique())
            for k, seed in enumerate(seeds):
                part = rows[rows["seed"] == seed].sort_values("strength")
                off = (k - (len(seeds) - 1) / 2) * 0.12
                xs = [pos[s] + off for s in part["strength"]]
                ax.plot(xs, part[y], color=col, linewidth=0.7, alpha=0.45, zorder=2)
                ax.scatter(xs, part[y], s=26, marker=SEED_MARKER.get(seed, "D"), color=col,
                           edgecolors="white", linewidths=0.9, zorder=4)
            # mean per strength as a short black bar
            mean = rows.groupby("strength")[y].mean()
            for s, m in mean.items():
                ax.plot([pos[s] - 0.28, pos[s] + 0.28], [m, m], color=INK, linewidth=1.4, zorder=3)
            ax.set_xticks(range(len(strengths)))
            ax.set_xticklabels([fmt(s) for s in strengths])
            ax.set_xlim(-0.6, len(strengths) - 0.4)
            ax.set_xlabel(f"{sym} (0 = no defence)", fontsize=8, color=INK)
            if r == 0:
                ax.set_title(name, fontsize=9.5, color=INK, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{title}\n{ylabel}", fontsize=8, color=INK)
            # reference-line label at the right end, away from the undefended points at x = 0
            ax.text(len(strengths) - 0.45, ref, f"{ref_label} ", ha="right", va="bottom", fontsize=6.5,
                    color=INK2, zorder=5)
    # one legend for seeds, mean and band
    handles = [Line2D([], [], linestyle="none", marker=SEED_MARKER[s], color=INK2, markersize=5.5,
                      markeredgecolor="white", label=f"seed {s}") for s in sorted(SEED_MARKER)]
    handles += [Line2D([], [], color=INK, linewidth=1.4, label="mean over seeds"),
                plt.Rectangle((0, 0), 1, 1, color=BAND, label="setting used in error analysis")]
    leg = fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=7,
                     handletextpad=0.4, columnspacing=1.0)
    for text in leg.get_texts():
        text.set_color(INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=1.2, w_pad=1.0)
    fig.savefig(f"{path_stem}.png")
    fig.savefig(f"{path_stem}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--statistic", default="score", choices=["score", "bpr_loss"])
    args = parser.parse_args()

    cfg = load_all()
    mode = cfg["data"]["partition"]["mode"]
    results = project_path(cfg["experiment"]["output"]["results_dir"])

    data, tables = {}, []
    for defence, _, _ in DEFENCES:
        for model, name in MODELS:
            rows = per_seed(results, defence, model, mode, args.statistic)
            if rows is None:
                print(f"(missing: {defence} for {name})")
                continue
            seeds = sorted(int(s) for s in rows["seed"].unique())
            if len(seeds) < 3:
                print(f"WARNING: {defence} / {name} has only seeds {seeds}.")
            data[(defence, model)] = rows
            tables.append(wide_table(rows, name, defence))
    if not tables:
        raise SystemExit("No defence results found. Run the defence scripts first.")
    used = {model: used_strengths(results, model, mode) for model, _ in MODELS}

    # ---------------- table (appendix) ----------------
    table = pd.concat(tables, ignore_index=True)
    table_dir = results / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    out_t = table_dir / f"auc_per_seed_{args.statistic}.csv"
    table.to_csv(out_t, index=False)

    pd.set_option("display.width", 220)
    print(f"Attack AUC per seed | {mode} | statistic {args.statistic} | adaptive attacker")
    show = [c for c in table.columns if c.startswith("auc_seed")] + ["auc_mean", "delta_auc_mean",
                                                                      "consistent"]
    for defence, title, _ in DEFENCES:
        part = table[table["defence"] == defence]
        if part.empty:
            continue
        print(f"\n=== {title} ===")
        print(part[["model", "strength"] + show].round(4).to_string(index=False))

    # ---------------- figures ----------------
    fig_dir = results / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem1 = fig_dir / f"auc_per_seed_{args.statistic}"
    draw(data, used, "auc", "attack AUC", 0.5, "chance", args.statistic, stem1)
    stem2 = fig_dir / f"auc_per_seed_delta_{args.statistic}"
    draw(data, used, "d_auc", "change in AUC vs. no defence\n(same seed)", 0.0, "no change",
         args.statistic, stem2)

    print(f"\nWritten: {out_t}")
    print(f"Written: {stem1}.png and {stem1}.pdf")
    print(f"Written: {stem2}.png and {stem2}.pdf")


if __name__ == "__main__":
    main()