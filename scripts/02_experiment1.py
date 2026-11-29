"""Experiment 1: BPR-MF without defences, standard training, simple score attack.

Steps (see the flowchart):
  1. load the splits and members of one seed (made by 01_prepare_data.py)
  2. train a SHADOW model on the shadow world and a TARGET model on the target world
     (early stopping on validation Recall@20, best epoch restored)
  3. attack: thresholds from the shadow model, applied to the target model; for the
     'score' attack and the 'bpr_loss' attack
  4. utility of the target model on its test set, next to a popularity baseline

Run from the project root:  python scripts/02_experiment1.py [--seed 0]
Output: results/raw/exp1_<mode>_seed<k>_attack.csv and ..._history_<world>.csv
"""
import argparse

import pandas as pd
import torch

from mia_recsys.config import load_all, project_path
from mia_recsys.data import load_table, table_name
from mia_recsys.experiment import PopularityModel, attack_pair, world_data
from mia_recsys.fit import fit_model
from mia_recsys.metrics import evaluate_ranking
from mia_recsys.models import build_model
from mia_recsys.seeding import derive_seed, make_rng, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="bpr_mf", choices=["bpr_mf", "lightgcn"])
    args = parser.parse_args()

    cfg = load_all()
    cfg_data, cfg_models = cfg["data"], cfg["models"]
    seed, name = args.seed, args.model
    mode = cfg_data["partition"]["mode"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"model {name} | seed {seed} | partition {mode} | device {device}")

    splits = load_table(table_name("splits", seed, cfg_data), cfg_data)
    members = load_table(table_name("members", seed, cfg_data), cfg_data)
    n_users, n_items = int(splits["user"].max()) + 1, int(splits["item"].max()) + 1
    worlds = {w: world_data(splits, w) for w in ("shadow", "target")}

    out_dir = project_path(cfg["experiment"]["output"]["results_dir"]) / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp1_{name}_{mode}_seed{seed}"

    # ---- 2. train shadow and target model (independent seeds) ----
    models, best_epochs = {}, {}
    for world in ("shadow", "target"):
        component = f"{world}_model"
        model_seed = derive_seed(seed, component, cfg)
        set_seed(model_seed, cfg["experiment"]["deterministic_torch"])
        d = worlds[world]
        model = build_model(name, n_users, n_items, d["train_u"], d["train_i"], cfg_models).to(device)
        print(f"\nTraining {world} model ...")
        history, best = fit_model(
            model, d["train_u"], d["train_i"], d["val_u"], d["val_i"], n_items,
            make_rng(model_seed), cfg_models, device=device,
            train_loss_sample=cfg["experiment"]["overfitting_analysis"]["train_loss_sample"],
            label=world)
        pd.DataFrame(history).to_csv(out_dir / f"{stem}_history_{world}.csv", index=False)
        models[world], best_epochs[world] = model, best

    # ---- 3. attack ----
    rows = attack_pair(models["shadow"], models["target"], members, n_items, cfg, seed, device)
    attack = pd.DataFrame(rows)
    attack.insert(0, "seed", seed)
    attack.insert(0, "model", name)
    attack["best_epoch_target"] = best_epochs["target"]
    attack.to_csv(out_dir / f"{stem}_attack.csv", index=False)

    # ---- 4. utility on the target test set ----
    d = worlds["target"]
    k = tuple(cfg_models["evaluation"]["top_k"])
    utility = evaluate_ranking(models["target"], d["test_u"], d["test_i"],
                               exclude_pairs=[(d["train_u"], d["train_i"])], k_list=k, device=device)
    popularity = evaluate_ranking(PopularityModel(d["train_i"], n_users, n_items), d["test_u"],
                                  d["test_i"], exclude_pairs=[(d["train_u"], d["train_i"])], k_list=k)

    util_rows = [{"model": name, "seed": seed, "ranker": who,
                  **{metric: float(value) for metric, value in res.items()}}
                 for who, res in (("model", utility), ("popularity", popularity))]
    pd.DataFrame(util_rows).to_csv(out_dir / f"{stem}_utility.csv", index=False)

    # ---- report ----
    pd.set_option("display.width", 200)
    show = attack[["statistic", "threshold", "tpr", "fpr", "balanced_accuracy", "auc", "shadow_auc"]]
    print("\n=== Attack on the target model (thresholds from the shadow model) ===")
    print(show.round(4).to_string(index=False))
    print(f"\nTarget non-members: {int(attack['n_target_non_members'].iloc[0]):,} "
          "(0.1% FPR = about that many / 1000 false positives)")
    print("Chance level: AUC 0.5, balanced accuracy 0.5, TPR = FPR")
    print("\n=== Utility, target test set ===")
    print("model      :", {a: round(b, 4) for a, b in utility.items()})
    print("popularity :", {a: round(b, 4) for a, b in popularity.items()})
    print(f"\nBest epochs: {best_epochs}. Files written to {out_dir}")


if __name__ == "__main__":
    main()