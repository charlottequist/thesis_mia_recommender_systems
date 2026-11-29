"""Overfitting analysis (own run, separate from the main grid): how does the attack's success
relate to the generalisation gap?

BPR-MF is trained for a fixed number of epochs WITHOUT early stopping (beyond its optimum, on
purpose). After every epoch we log the train and validation BPR loss. Every `checkpoint_every`
epochs we run the attack on a snapshot of the shadow and the target model of that epoch.

Run from the project root:  python scripts/03_overfitting.py [--seed 0]
Output: results/raw/overfit_<mode>_seed<k>.csv and results/figures/overfit_<mode>_seed<k>.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from scipy.stats import spearmanr

from mia_recsys.config import load_all, project_path
from mia_recsys.data import load_table, table_name
from mia_recsys.experiment import FrozenEmbeddings, attack_pair, world_data
from mia_recsys.fit import fit_model
from mia_recsys.models import build_model
from mia_recsys.seeding import derive_seed, make_rng, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_all()
    cfg_data, cfg_models = cfg["data"], cfg["models"]
    oa = cfg["experiment"]["overfitting_analysis"]
    seed, name, mode = args.seed, oa["model"], cfg_data["partition"]["mode"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"overfitting analysis | {name} | seed {seed} | {oa['epochs']} epochs | {device}")

    splits = load_table(table_name("splits", seed, cfg_data), cfg_data)
    members = load_table(table_name("members", seed, cfg_data), cfg_data)
    n_users, n_items = int(splits["user"].max()) + 1, int(splits["item"].max()) + 1
    worlds = {w: world_data(splits, w) for w in ("shadow", "target")}

    snapshots, histories = {"shadow": {}, "target": {}}, {}
    for world in ("shadow", "target"):
        model_seed = derive_seed(seed, f"{world}_model", cfg)
        set_seed(model_seed, cfg["experiment"]["deterministic_torch"])
        d = worlds[world]
        model = build_model(name, n_users, n_items, d["train_u"], d["train_i"], cfg_models).to(device)

        def keep_snapshot(epoch, m, rec, store=snapshots[world]):
            if epoch % oa["checkpoint_every"] == 0:
                store[epoch] = FrozenEmbeddings(m)

        print(f"\nTraining {world} model for {oa['epochs']} epochs (no early stopping) ...")
        history, _ = fit_model(model, d["train_u"], d["train_i"], d["val_u"], d["val_i"], n_items,
                               make_rng(model_seed), cfg_models, early_stopping=False,
                               max_epochs=oa["epochs"], device=device,
                               train_loss_sample=oa["train_loss_sample"], on_epoch=keep_snapshot,
                               label=world)
        histories[world] = pd.DataFrame(history)

    # ---- attack at every checkpoint ----
    target_hist = histories["target"].set_index("epoch")
    best_epoch = int(target_hist["recall@20"].idxmax())
    rows = []
    for epoch in sorted(snapshots["target"]):
        for r in attack_pair(snapshots["shadow"][epoch], snapshots["target"][epoch], members,
                             n_items, cfg, seed, device):
            r.update({"epoch": epoch, "train_loss": target_hist.loc[epoch, "train_loss"],
                      "val_loss": target_hist.loc[epoch, "val_loss"],
                      "gap": target_hist.loc[epoch, "gap"],
                      "val_recall@20": target_hist.loc[epoch, "recall@20"]})
            rows.append(r)
    res = pd.DataFrame(rows)
    res.insert(0, "seed", seed)

    out_dir = project_path(cfg["experiment"]["output"]["results_dir"])
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    stem = f"overfit_{mode}_seed{seed}"
    res.to_csv(out_dir / "raw" / f"{stem}.csv", index=False)

    # ---- relation gap <-> attack success (Spearman over checkpoints) ----
    print(f"\nBest epoch by validation Recall@20 (target): {best_epoch}")
    print("Spearman correlation between generalisation gap and attack success, over checkpoints:")
    for stat in res["statistic"].unique():
        s = res[(res["statistic"] == stat) & (res["threshold"] == "youden")]
        for col in ("auc", "balanced_accuracy"):
            rho, p = spearmanr(s["gap"], s[col])
            print(f"  {stat:9s} gap vs {col:18s} rho = {rho:+.3f} (p = {p:.3g}, n = {len(s)})")
        t = res[(res["statistic"] == stat) & (res["alpha"] == 0.01)]
        rho, p = spearmanr(t["gap"], t["tpr"])
        print(f"  {stat:9s} gap vs TPR@1% FPR        rho = {rho:+.3f} (p = {p:.3g}, n = {len(t)})")

    # ---- figure ----
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 8.5), sharex=True)
    h = histories["target"]
    axes[0].plot(h["epoch"], h["train_loss"], label="train loss")
    axes[0].plot(h["epoch"], h["val_loss"], label="validation loss")
    axes[0].set_ylabel("BPR loss")
    axes[0].legend()
    axes[1].plot(h["epoch"], h["recall@20"], color="tab:green")
    axes[1].set_ylabel("validation Recall@20")
    for stat in res["statistic"].unique():
        s = res[(res["statistic"] == stat) & (res["threshold"] == "youden")]
        axes[2].plot(s["epoch"], s["auc"], marker="o", ms=3, label=f"AUC ({stat})")
    axes[2].axhline(0.5, color="grey", ls="--", lw=0.8, label="chance")
    axes[2].set_ylabel("attack AUC (target)")
    axes[2].set_xlabel("epoch")
    axes[2].legend()
    for ax in axes:
        ax.axvline(best_epoch, color="black", ls=":", lw=0.8)
    axes[0].set_title(f"{name}: overfitting and attack success (dotted line = best validation epoch)",
                      fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / f"{stem}.png", dpi=200)
    print(f"\nWritten: {out_dir / 'raw' / (stem + '.csv')} and the figure in {out_dir / 'figures'}")


if __name__ == "__main__":
    main()