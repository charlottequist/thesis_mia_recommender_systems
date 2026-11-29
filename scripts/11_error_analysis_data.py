"""Error analysis, part 1 (computes and stores the raw material; needs the trained models).

For one seed it trains the models that are needed for four conditions and stores, per condition,
  * the attack statistic of every TARGET member / non-member pair, and the thresholds (tau) that the
    ADAPTIVE attacker calibrated on his shadow model,
  * for every target test pair whether the item is in the user's top-10 (utility per group later).

Conditions (one setting per defence, chosen on VALIDATION utility only: the strongest strength of each
grid whose validation Recall@20 is still at least about 80% of the undefended model; see DECISIONS.md):
    baseline              no defence
    l2                    L2 regularisation, default lambda = 0.03
    output_perturbation   Gaussian noise, default sigma = 0.25 (x reference std)
    popularity_smoothing  popularity penalty, default gamma = 0.25 (x reference std)
The models for the two inference defences are the undefended ones (same seeds as experiment 1).

Run from the project root (this is the part that goes to Google Colab for LightGCN):
    python scripts/11_error_analysis_data.py [--seed 0] [--model bpr_mf] [--l2 0.03] [--sigma 0.25] [--gamma 0.25]
Output: results/raw/error_{pairs,taus,hits}_<model>_<mode>_seed<k>.csv.gz
The groups and the figures are made by scripts/12_error_analysis_report.py (no GPU or training needed).
"""
import argparse
import time

import pandas as pd
import torch

from mia_recsys.config import load_all, project_path
from mia_recsys.data import load_table, table_name
from mia_recsys.experiment import (NoisyScores, PenalisedScores, attack_pair, hit_table,
                                   popularity_penalty, reference_score_std, world_data)
from mia_recsys.fit import fit_model
from mia_recsys.metrics import evaluate_ranking
from mia_recsys.models import build_model
from mia_recsys.seeding import derive_seed, make_rng, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="bpr_mf", choices=["bpr_mf", "lightgcn"])
    parser.add_argument("--l2", type=float, default=0.03)
    parser.add_argument("--sigma", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=0.25)
    args = parser.parse_args()

    cfg = load_all()
    cfg_data, cfg_models = cfg["data"], cfg["models"]
    seed, name = args.seed, args.model
    mode = cfg_data["partition"]["mode"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Error analysis data | model {name} | seed {seed} | partition {mode} | device {device}")
    print(f"settings: L2 lambda {args.l2:g} | noise sigma {args.sigma:g} | popularity gamma {args.gamma:g}")

    splits = load_table(table_name("splits", seed, cfg_data), cfg_data)
    members = load_table(table_name("members", seed, cfg_data), cfg_data)
    n_users, n_items = int(splits["user"].max()) + 1, int(splits["item"].max()) + 1
    worlds = {w: world_data(splits, w) for w in ("shadow", "target")}
    d_s, d_t = worlds["shadow"], worlds["target"]
    sample = cfg["experiment"]["overfitting_analysis"]["train_loss_sample"]
    excl = [(d_t["train_u"], d_t["train_i"])]

    def train(world, lam):
        model_seed = derive_seed(seed, f"{world}_model", cfg)
        set_seed(model_seed, cfg["experiment"]["deterministic_torch"])
        d = worlds[world]
        model = build_model(name, n_users, n_items, d["train_u"], d["train_i"], cfg_models).to(device)
        fit_model(model, d["train_u"], d["train_i"], d["val_u"], d["val_i"], n_items,
                  make_rng(model_seed), cfg_models, l2_lambda=lam, device=device,
                  train_loss_sample=sample, label=f"{world} lambda={lam:g}")
        return model

    t0 = time.time()
    shadow0, target0 = train("shadow", 0.0), train("target", 0.0)
    shadow_l2, target_l2 = train("shadow", args.l2), train("target", args.l2)
    ref = {"shadow": reference_score_std(shadow0, d_s["val_u"], device),
           "target": reference_score_std(target0, d_t["val_u"], device)}
    noise_seed = derive_seed(seed, "noise", cfg)
    pen_s = popularity_penalty(d_s["train_i"], n_items, ref["shadow"], args.gamma)
    pen_t = popularity_penalty(d_t["train_i"], n_items, ref["target"], args.gamma)
    sig_s, sig_t = args.sigma * ref["shadow"], args.sigma * ref["target"]

    # name: (strength, shadow, target, noise, penalty, ranking wrapper of the target model)
    conditions = {
        "baseline": (0.0, shadow0, target0, None, None, target0),
        "l2": (args.l2, shadow_l2, target_l2, None, None, target_l2),
        "output_perturbation": (args.sigma, shadow0, target0,
                                {"target": (sig_t, noise_seed), "shadow": (sig_s, noise_seed + 1)}, None,
                                NoisyScores(target0, sig_t, noise_seed + 10)),
        "popularity_smoothing": (args.gamma, shadow0, target0, None,
                                 {"target": pen_t, "shadow": pen_s}, PenalisedScores(target0, pen_t)),
    }

    pairs, taus, hits = [], [], []
    for cond, (strength, shadow, target, noise, penalty, ranker) in conditions.items():
        print(f"\n--- condition {cond} (strength {strength:g}) ---")
        _, p, t = attack_pair(shadow, target, members, n_items, cfg, seed, device,
                              noise=noise, penalty=penalty, return_details=True)
        h = hit_table(ranker, d_t["test_u"], d_t["test_i"], excl, k=10, device=device)
        # sanity check: per-user recall from the hit table must equal Recall@10 of evaluate_ranking
        macro = h.groupby("user")["hit"].mean().mean()
        reference = evaluate_ranking(ranker, d_t["test_u"], d_t["test_i"], exclude_pairs=excl,
                                     k_list=(10,), device=device)["recall@10"]
        print(f"Recall@10 from the hit table {macro:.4f} | from evaluate_ranking {reference:.4f}"
              "  (equal up to the random noise draw for output perturbation)")
        for frame, store in ((p, pairs), (t, taus), (h, hits)):
            frame = frame.copy()
            frame.insert(0, "strength", strength)
            frame.insert(0, "condition", cond)
            frame.insert(0, "seed", seed)
            store.append(frame)

    out_dir = project_path(cfg["experiment"]["output"]["results_dir"]) / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, store in (("pairs", pairs), ("taus", taus), ("hits", hits)):
        path = out_dir / f"error_{label}_{name}_{mode}_seed{seed}.csv.gz"
        pd.concat(store, ignore_index=True).to_csv(path, index=False)
        print(f"written: {path}")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()