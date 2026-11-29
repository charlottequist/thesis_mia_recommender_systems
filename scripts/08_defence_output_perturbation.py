"""Experiment 3: output perturbation as an inference-time defence.

The recommender returns every relevance score with added Gaussian noise
N(0, (sigma * reference_std)^2), one fresh draw per queried (user, item) pair. The model itself is
NOT retrained: the undefended models of experiment 1 are reused (same seeds, so identical).
reference_std = mean over validation users of the std of that user's scores over all items
(configs/defences.yaml), computed per model.

For every sigma in configs/defences.yaml (output_perturbation.sigma_grid), plus sigma = 0:
  * NON-ADAPTIVE attacker: thresholds from an undefended, noise-free shadow model
  * ADAPTIVE attacker:     thresholds from a shadow model that receives the same noise (same sigma)
  * utility of the NOISY rankings on the target test set (Recall@10, NDCG@10) and on the validation
    set (Recall@20, the number used to judge whether a sigma keeps the recommender useful)

Run from the project root:  python scripts/08_defence_output_perturbation.py [--seed 0] [--model bpr_mf]
Output: results/raw/defence_output_perturbation_<model>_<mode>_seed<k>.csv
"""
import argparse
import time

import pandas as pd
import torch

from mia_recsys.config import load_all, project_path
from mia_recsys.data import load_table, table_name
from mia_recsys.experiment import NoisyScores, attack_pair, reference_score_std, world_data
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
    sigmas = [0.0] + [float(x) for x in cfg["defences"]["output_perturbation"]["sigma_grid"]]
    print(f"Output perturbation | model {name} | seed {seed} | partition {mode} | device {device}")
    print(f"sigma values (in units of the reference score std): {sigmas}")

    splits = load_table(table_name("splits", seed, cfg_data), cfg_data)
    members = load_table(table_name("members", seed, cfg_data), cfg_data)
    n_users, n_items = int(splits["user"].max()) + 1, int(splits["item"].max()) + 1
    worlds = {w: world_data(splits, w) for w in ("shadow", "target")}
    sample = cfg["experiment"]["overfitting_analysis"]["train_loss_sample"]
    top_k = tuple(cfg_models["evaluation"]["top_k"])
    d_t = worlds["target"]

    out_dir = project_path(cfg["experiment"]["output"]["results_dir"]) / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"defence_output_perturbation_{name}_{mode}_seed{seed}.csv"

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

    noise_seed = derive_seed(seed, "noise", cfg)     # separate streams: +0 target queries, +1 shadow
    rows = []                                        # queries, +10 / +11 utility on test / validation
    for sigma in sigmas:
        print(f"\n=== sigma = {sigma:g} x reference std ===")
        sig_t, sig_s = sigma * ref["target"], sigma * ref["shadow"]

        noisy_test = NoisyScores(target, sig_t, noise_seed + 10)
        noisy_val = NoisyScores(target, sig_t, noise_seed + 11)
        utility = evaluate_ranking(noisy_test, d_t["test_u"], d_t["test_i"],
                                   exclude_pairs=[(d_t["train_u"], d_t["train_i"])],
                                   k_list=top_k, device=device)
        val_utility = evaluate_ranking(noisy_val, d_t["val_u"], d_t["val_i"],
                                       exclude_pairs=[(d_t["train_u"], d_t["train_i"])],
                                       k_list=(20,), device=device)
        info = {"model": name, "seed": seed, "defence": "output_perturbation", "strength": sigma,
                "best_epoch_target": best, "epochs_target": len(history),
                "val_recall@20": float(val_utility["recall@20"]),
                "gap_at_best": history[best - 1]["gap"],
                "ref_std_target": ref["target"], "sigma_abs_target": sig_t,
                **{k: float(v) for k, v in utility.items()}}

        target_noise = {"target": (sig_t, noise_seed)}
        if sigma == 0.0:                                          # no defence: attackers coincide
            attackers = [("non_adaptive", None), ("adaptive", None)]
        else:
            attackers = [("non_adaptive", target_noise),
                         ("adaptive", {**target_noise, "shadow": (sig_s, noise_seed + 1)})]
        for attacker, noise in attackers:
            for row in attack_pair(shadow, target, members, n_items, cfg, seed, device, noise=noise):
                rows.append({**info, "attacker": attacker, **row})
        pd.DataFrame(rows).to_csv(out_file, index=False)

    result = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    show = result[result["threshold"].isin(["alpha=0.01", "youden"]) & (result["statistic"] == "score")]
    print("\n=== Attack with the 'score' statistic (rows: attacker, sigma, threshold) ===")
    print(show[["attacker", "strength", "threshold", "tpr", "fpr", "balanced_accuracy", "auc"]]
          .round(4).to_string(index=False))
    print("\n=== Utility per sigma (noisy rankings; target test set) and validation Recall@20 ===")
    util_cols = ["strength", "recall@10", "ndcg@10", "val_recall@20"]
    print(result.drop_duplicates("strength")[util_cols].round(4).to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Written to {out_file}")


if __name__ == "__main__":
    main()