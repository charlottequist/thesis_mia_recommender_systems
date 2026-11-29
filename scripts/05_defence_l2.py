"""Experiment 2: L2 regularisation as a training-time defence.

For every lambda in configs/defences.yaml (l2.lambda_grid), plus lambda = 0 (undefended):
  * train a TARGET model with that L2 strength (standard protocol, same seed for every lambda,
    so only the regularisation differs)
  * NON-ADAPTIVE attacker: thresholds from an UNDEFENDED shadow model
  * ADAPTIVE attacker:     thresholds from a shadow model trained with the SAME lambda
  * utility of the target model on its test set (Recall@10, NDCG@10) and the validation
    Recall@20 (the number used to judge whether a lambda keeps the model useful)

Run from the project root:  python scripts/05_defence_l2.py [--seed 0] [--model bpr_mf]
Output: results/raw/defence_l2_<model>_<mode>_seed<k>.csv   (one row per attacker, lambda,
        statistic and threshold)

Resumable: while the run is in progress, results are written after every lambda to
    results/raw/defence_l2_<model>_<mode>_seed<k>.csv.partial
If the run is interrupted (for example a Colab disconnect), simply start the same command again:
the lambdas already in the .partial file are skipped and the run continues with the next one.
Only when all lambdas are done is the final .csv written and the .partial file removed, so the
aggregation scripts never see an incomplete seed. Each lambda uses the same seeds whether or not
the run was resumed, so the results are the same as for an uninterrupted run. The undefended
shadow model (needed for the non-adaptive attacker) is retrained after a resume (same seed).
If the final .csv already exists, the script stops without doing anything (delete it to rerun).
"""
import argparse
import time

import pandas as pd
import torch

from mia_recsys.config import load_all, project_path
from mia_recsys.data import load_table, table_name
from mia_recsys.experiment import attack_pair, world_data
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
    lambdas = [0.0] + [float(x) for x in cfg["defences"]["l2"]["lambda_grid"]]
    print(f"L2 defence | model {name} | seed {seed} | partition {mode} | device {device}")
    print(f"lambda values: {lambdas}")

    splits = load_table(table_name("splits", seed, cfg_data), cfg_data)
    members = load_table(table_name("members", seed, cfg_data), cfg_data)
    n_users, n_items = int(splits["user"].max()) + 1, int(splits["item"].max()) + 1
    worlds = {w: world_data(splits, w) for w in ("shadow", "target")}
    sample = cfg["experiment"]["overfitting_analysis"]["train_loss_sample"]
    top_k = tuple(cfg_models["evaluation"]["top_k"])

    out_dir = project_path(cfg["experiment"]["output"]["results_dir"]) / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"defence_l2_{name}_{mode}_seed{seed}.csv"
    partial_file = out_dir / (out_file.name + ".partial")
    if out_file.exists():
        print(f"Already complete: {out_file}\nNothing to do (delete that file to run this seed again).")
        return

    rows, done = [], set()
    if partial_file.exists():
        rows = pd.read_csv(partial_file).to_dict("records")
        done = {round(float(r["strength"]), 12) for r in rows}
        print(f"Resuming from {partial_file.name}: lambda values already done: "
              f"{sorted(done)}")
    todo = [lam for lam in lambdas if round(lam, 12) not in done]
    print(f"lambda values still to run: {todo}")

    def save_partial():
        tmp = out_dir / (partial_file.name + ".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(partial_file)                      # replace in one step: never a half-written file

    def train(world, lam):
        """Same seed for every lambda: only the regularisation strength changes."""
        model_seed = derive_seed(seed, f"{world}_model", cfg)
        set_seed(model_seed, cfg["experiment"]["deterministic_torch"])
        d = worlds[world]
        model = build_model(name, n_users, n_items, d["train_u"], d["train_i"], cfg_models).to(device)
        history, best = fit_model(
            model, d["train_u"], d["train_i"], d["val_u"], d["val_i"], n_items,
            make_rng(model_seed), cfg_models, l2_lambda=lam, device=device,
            train_loss_sample=sample, label=f"{world} lambda={lam:g}")
        return model, history, best

    t0 = time.time()
    if todo:
        shadow_none, _, _ = train("shadow", 0.0)      # undefended shadow = non-adaptive attacker
    d_t = worlds["target"]

    for lam in todo:
        print(f"\n=== lambda = {lam:g} ===")
        target, history, best = train("target", lam)
        utility = evaluate_ranking(target, d_t["test_u"], d_t["test_i"],
                                   exclude_pairs=[(d_t["train_u"], d_t["train_i"])],
                                   k_list=top_k, device=device)
        info = {"model": name, "seed": seed, "defence": "l2", "strength": lam,
                "best_epoch_target": best, "epochs_target": len(history),
                "val_recall@20": max(h["recall@20"] for h in history),
                "gap_at_best": history[best - 1]["gap"],
                **{k: float(v) for k, v in utility.items()}}

        attackers = [("non_adaptive", shadow_none)]
        if lam == 0.0:
            attackers.append(("adaptive", shadow_none))     # no defence: both attackers coincide
        else:
            shadow_lam, _, _ = train("shadow", lam)
            attackers.append(("adaptive", shadow_lam))

        for attacker, shadow in attackers:
            for row in attack_pair(shadow, target, members, n_items, cfg, seed, device):
                rows.append({**info, "attacker": attacker, **row})
        save_partial()
        print(f"lambda = {lam:g} saved ({(time.time() - t0) / 60:.1f} min so far)")

    # all lambdas done: write the final file in the original lambda order, then remove the .partial
    result = pd.DataFrame(rows)
    order = {round(lam, 12): i for i, lam in enumerate(lambdas)}
    result = (result.assign(_o=result["strength"].map(lambda s: order[round(float(s), 12)]))
              .sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True))
    result.to_csv(out_file, index=False)
    partial_file.unlink()
    pd.set_option("display.width", 220)
    show = result[result["threshold"].isin(["alpha=0.01", "youden"])
                  & (result["statistic"] == "score")]
    print("\n=== Attack with the 'score' statistic (rows: attacker, lambda, threshold) ===")
    print(show[["attacker", "strength", "threshold", "tpr", "fpr", "balanced_accuracy", "auc"]]
          .round(4).to_string(index=False))
    print("\n=== Utility per lambda (target test set) and validation Recall@20 ===")
    util_cols = ["strength", "recall@10", "ndcg@10", "val_recall@20", "best_epoch_target", "gap_at_best"]
    print(result.drop_duplicates("strength")[util_cols].round(4).to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Written to {out_file}")


if __name__ == "__main__":
    main()