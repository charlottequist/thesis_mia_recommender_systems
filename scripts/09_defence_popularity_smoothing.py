"""Experiment 4: popularity smoothing as an inference-time defence.

The recommender returns, for every item i, the score  s(u, i) - gamma * reference_std * z_i,
where z_i is the z-score (over all items) of log(1 + n_i) and n_i is the number of training
interactions of item i in the model that is being queried. The score is lowered for popular items
and raised for unpopular ones. The model is NOT retrained: the undefended models of experiment 1 are
reused (same seeds, so identical). reference_std = mean over validation users of the std of that
user's scores over all items (configs/defences.yaml), computed per model.

For every gamma in configs/defences.yaml (popularity_smoothing.gamma_grid), plus gamma = 0:
  * NON-ADAPTIVE attacker: thresholds from an undefended shadow model (no smoothing)
  * ADAPTIVE attacker:     thresholds from a shadow model that gets the same smoothing (same gamma,
                           penalties from ITS own training counts)
  * utility of the smoothed rankings on the target test set (Recall@10, NDCG@10) and on the
    validation set (Recall@20, the number used to judge whether a gamma keeps the model useful)

Run from the project root:  python scripts/09_defence_popularity_smoothing.py [--seed 0] [--model bpr_mf]
Output: results/raw/defence_popularity_smoothing_<model>_<mode>_seed<k>.csv
"""
import argparse
import time

import pandas as pd
import torch

from mia_recsys.config import load_all, project_path
from mia_recsys.data import load_table, table_name
from mia_recsys.experiment import (PenalisedScores, attack_pair, popularity_penalty,
                                   reference_score_std, world_data)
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
    gammas = [0.0] + [float(x) for x in cfg["defences"]["popularity_smoothing"]["gamma_grid"]]
    print(f"Popularity smoothing | model {name} | seed {seed} | partition {mode} | device {device}")
    print(f"gamma values (in units of the reference score std): {gammas}")

    splits = load_table(table_name("splits", seed, cfg_data), cfg_data)
    members = load_table(table_name("members", seed, cfg_data), cfg_data)
    n_users, n_items = int(splits["user"].max()) + 1, int(splits["item"].max()) + 1
    worlds = {w: world_data(splits, w) for w in ("shadow", "target")}
    sample = cfg["experiment"]["overfitting_analysis"]["train_loss_sample"]
    top_k = tuple(cfg_models["evaluation"]["top_k"])
    d_t = worlds["target"]

    out_dir = project_path(cfg["experiment"]["output"]["results_dir"]) / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"defence_popularity_smoothing_{name}_{mode}_seed{seed}.csv"

    def train(world):
        """The undefended model of experiment 1 (same seeds, so it is reproduced exactly)."""
        model_seed = derive_seed(seed, f"{world}_model", cfg)
        set_seed(model_seed, cfg["experiment"]["deterministic_torch"])
        d = worlds[world]
        model = build_model(name, n_users, n_items, d["train_u"], d["train_i"], cfg_models).to(device)
        history, best = fit_model(
            model, d["train_u"], d["train_i"], d["val_u"], d["val_i"], n_items,
            make_rng(model_seed), cfg_models, l2_lambda=0.0, device=device,
            train_loss_sample=sample, label=world)
        return model, history, best

    t0 = time.time()
    shadow, _, _ = train("shadow")
    target, history, best = train("target")
    ref = {"shadow": reference_score_std(shadow, worlds["shadow"]["val_u"], device),
           "target": reference_score_std(target, d_t["val_u"], device)}
    print(f"\nreference score std: shadow {ref['shadow']:.4f} | target {ref['target']:.4f}")

    rows = []
    for gamma in gammas:
        print(f"\n=== gamma = {gamma:g} x reference std ===")
        pen_t = popularity_penalty(d_t["train_i"], n_items, ref["target"], gamma)
        pen_s = popularity_penalty(worlds["shadow"]["train_i"], n_items, ref["shadow"], gamma)

        smoothed = PenalisedScores(target, pen_t)
        excl = [(d_t["train_u"], d_t["train_i"])]
        utility = evaluate_ranking(smoothed, d_t["test_u"], d_t["test_i"], exclude_pairs=excl,
                                   k_list=top_k, device=device)
        val_utility = evaluate_ranking(smoothed, d_t["val_u"], d_t["val_i"], exclude_pairs=excl,
                                       k_list=(20,), device=device)
        info = {"model": name, "seed": seed, "defence": "popularity_smoothing", "strength": gamma,
                "best_epoch_target": best, "epochs_target": len(history),
                "val_recall@20": float(val_utility["recall@20"]),
                "gap_at_best": history[best - 1]["gap"], "ref_std_target": ref["target"],
                **{k: float(v) for k, v in utility.items()}}

        if gamma == 0.0:                                          # no defence: attackers coincide
            attackers = [("non_adaptive", None), ("adaptive", None)]
        else:
            attackers = [("non_adaptive", {"target": pen_t}),
                         ("adaptive", {"target": pen_t, "shadow": pen_s})]
        for attacker, penalty in attackers:
            for row in attack_pair(shadow, target, members, n_items, cfg, seed, device, penalty=penalty):
                rows.append({**info, "attacker": attacker, **row})
        pd.DataFrame(rows).to_csv(out_file, index=False)

    result = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    show = result[result["threshold"].isin(["alpha=0.01", "youden"]) & (result["statistic"] == "score")]
    print("\n=== Attack with the 'score' statistic (rows: attacker, gamma, threshold) ===")
    print(show[["attacker", "strength", "threshold", "tpr", "fpr", "balanced_accuracy", "auc"]]
          .round(4).to_string(index=False))
    print("\n=== Utility per gamma (smoothed rankings; target test set) and validation Recall@20 ===")
    util_cols = ["strength", "recall@10", "ndcg@10", "val_recall@20"]
    print(result.drop_duplicates("strength")[util_cols].round(4).to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Written to {out_file}")


if __name__ == "__main__":
    main()