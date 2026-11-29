"""Error-pattern visualisation of the attack: confusion matrices at one operating point.

For both models and the four error-analysis conditions (no defence and the one setting per defence of
DECISIONS.md 8.2 / 8.7), the adaptive attacker's decision on every target pair is compared with the truth:

                         predicted member   predicted non-member
    actual member              TP                  FN
    actual non-member          FP                  TN

A pair is predicted to be a member when its statistic is >= tau, the threshold the attacker calibrated
on his shadow model (same rule as mia_recsys.attack.rates). Counts are averaged over the seeds; the
percentages are per row (TPR / FNR for members, FPR / TNR for non-members).

Input: the files written by 11_error_analysis_data.py (no new runs, no GPU):
    results/raw/error_pairs_<model>_<mode>_seed<k>.csv.gz
    results/raw/error_taus_<model>_<mode>_seed<k>.csv.gz
Only pandas, numpy and matplotlib are needed (no scikit-learn / scipy).

Run from the project root:
    python scripts/14_confusion_matrix.py [--threshold alpha=0.01] [--statistic score]
Output: results/tables/confusion_<statistic>_<threshold>.csv   (e.g. confusion_score_alpha1pct.csv)
        results/figures/confusion_<statistic>_<threshold>.png / .pdf
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mia_recsys.config import load_all, project_path  # noqa: E402

MODELS = [("bpr_mf", "BPR-MF"), ("lightgcn", "LightGCN")]
CONDITIONS = [("baseline", "No defence", ""), ("l2", "L2", "λ"),
              ("output_perturbation", "Output perturbation", "σ"),
              ("popularity_smoothing", "Popularity smoothing", "γ")]
INK, INK2 = "#0b0b0b", "#52514e"
CMAP = "Blues"


def label_threshold(name):
    if name.startswith("alpha="):
        return f"{100 * float(name.split('=')[1]):g}% FPR"
    return "Youden threshold" if name == "youden" else name


def counts_one_seed(pairs, taus, condition, statistic, threshold):
    p = pairs[(pairs["condition"] == condition) & (pairs["statistic"] == statistic)]
    t = taus[(taus["condition"] == condition) & (taus["statistic"] == statistic)
             & (taus["threshold"] == threshold)]
    if p.empty or t.empty:
        return None
    tau = float(t["tau"].iloc[0])
    pred = p["value"].to_numpy() >= tau
    lab = p["label"].to_numpy() == 1
    return {"tp": int((pred & lab).sum()), "fn": int((~pred & lab).sum()),
            "fp": int((pred & ~lab).sum()), "tn": int((~pred & ~lab).sum()),
            "strength": float(p["strength"].iloc[0])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", default="alpha=0.01", help="alpha=0.01, alpha=0.001 or youden")
    parser.add_argument("--statistic", default="score", choices=["score", "bpr_loss"])
    args = parser.parse_args()

    cfg = load_all()
    mode = cfg["data"]["partition"]["mode"]
    results = project_path(cfg["experiment"]["output"]["results_dir"])

    rows = []
    for model, name in MODELS:
        pair_files = sorted((results / "raw").glob(f"error_pairs_{model}_{mode}_seed*.csv.gz"))
        if not pair_files:
            print(f"(no error-analysis files for {name}; skipped)")
            continue
        for pf in pair_files:
            tf = pf.with_name(pf.name.replace("error_pairs_", "error_taus_"))
            if not tf.exists():
                raise SystemExit(f"Missing {tf.name} next to {pf.name}.")
            pairs = pd.read_csv(pf, usecols=["seed", "condition", "strength", "statistic", "label", "value"])
            taus = pd.read_csv(tf)
            seed = int(pairs["seed"].iloc[0])
            for cond, _, _ in CONDITIONS:
                c = counts_one_seed(pairs, taus, cond, args.statistic, args.threshold)
                if c is not None:
                    rows.append({"model": name, "seed": seed, "condition": cond, **c})
    if not rows:
        raise SystemExit("No error-analysis files found. Run 11_error_analysis_data.py first.")

    per_seed = pd.DataFrame(rows)
    dup = per_seed.duplicated(["model", "seed", "condition"])
    if dup.any():
        raise SystemExit("A seed appears in more than one file (a copy?). Remove the copy and run again.\n"
                         + per_seed[dup].to_string(index=False))
    per_seed["tpr"] = per_seed["tp"] / (per_seed["tp"] + per_seed["fn"])
    per_seed["fpr"] = per_seed["fp"] / (per_seed["fp"] + per_seed["tn"])
    per_seed["precision"] = per_seed["tp"] / (per_seed["tp"] + per_seed["fp"]).replace(0, np.nan)
    table = (per_seed.groupby(["model", "condition"], sort=False)
             .agg(strength=("strength", "first"), n_seeds=("seed", "nunique"),
                  tp=("tp", "mean"), fn=("fn", "mean"), fp=("fp", "mean"), tn=("tn", "mean"),
                  tpr=("tpr", "mean"), tpr_sd=("tpr", "std"), fpr=("fpr", "mean"), fpr_sd=("fpr", "std"),
                  precision=("precision", "mean"))
             .reset_index())
    for key, n in table[["model", "n_seeds"]].drop_duplicates().itertuples(index=False):
        if n < 3:
            print(f"WARNING: {key} has only {n} seed(s).")

    thr_tag = (f"alpha{100 * float(args.threshold.split('=')[1]):g}pct".replace(".", "p")
               if args.threshold.startswith("alpha=") else args.threshold)
    tag = f"{args.statistic}_{thr_tag}"
    out_t = results / "tables" / f"confusion_{tag}.csv"
    out_t.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_t, index=False)
    pd.set_option("display.width", 200)
    print(f"Confusion matrices | adaptive attacker | statistic {args.statistic} | threshold {args.threshold}"
          " | mean over seeds")
    print(table.round({"tp": 0, "fn": 0, "fp": 0, "tn": 0, "tpr": 4, "tpr_sd": 4, "fpr": 4, "fpr_sd": 4,
                       "precision": 3, "strength": 4}).to_string(index=False))

    # ---------------- figure: rows = models, columns = conditions ----------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    models = [n for _, n in MODELS if n in set(table["model"])]
    fig, axes = plt.subplots(len(models), 4, figsize=(9.0, 2.5 * len(models) + 0.7), dpi=200,
                             squeeze=False)
    for r, mname in enumerate(models):
        for c, (cond, title, sym) in enumerate(CONDITIONS):
            ax = axes[r][c]
            row = table[(table["model"] == mname) & (table["condition"] == cond)]
            if row.empty:
                ax.axis("off")
                continue
            row = row.iloc[0]
            counts = np.array([[row["tp"], row["fn"]], [row["fp"], row["tn"]]])
            share = counts / counts.sum(axis=1, keepdims=True)
            ax.imshow(share, cmap=CMAP, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    dark = share[i, j] > 0.6
                    ax.text(j, i, f"{100 * share[i, j]:.1f}%\n({counts[i, j]:,.0f})", ha="center",
                            va="center", fontsize=7.5, color="white" if dark else INK)
            ax.set_xticks([0, 1], ["member", "non-member"], fontsize=7.5, color=INK2)
            ax.set_yticks([0, 1], ["member", "non-member"], fontsize=7.5, color=INK2)
            ax.tick_params(length=0)
            for side in ax.spines.values():
                side.set_visible(False)
            if r == len(models) - 1:
                ax.set_xlabel("predicted", fontsize=8, color=INK)
            if c == 0:
                ax.set_ylabel(f"{mname}\nactual", fontsize=8.5, color=INK)
            head = title if cond == "baseline" else f"{title}\n{sym} = {row['strength']:g}"
            ax.set_title(head, fontsize=8.5, color=INK, loc="center")
    fig.suptitle(f"Adaptive attacker at {label_threshold(args.threshold)} ({args.statistic} statistic); "
                 "row percentages, mean counts over seeds in brackets", fontsize=9, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.6, h_pad=1.0)
    out_f = results / "figures" / f"confusion_{tag}"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_f}.png")
    fig.savefig(f"{out_f}.pdf")
    print(f"\nWritten: {out_t}\nWritten: {out_f}.png and {out_f}.pdf")


if __name__ == "__main__":
    main()