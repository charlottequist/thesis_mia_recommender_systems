"""Measure how long one training epoch and one evaluation take (CPU or GPU).

Run from the project root (after 01_prepare_data.py):  python scripts/bench_epoch.py
Uses the GPU automatically when one is available (e.g. on Google Colab).
"""
import time

import torch

from mia_recsys.config import load_all
from mia_recsys.data import load_table, table_name
from mia_recsys.metrics import evaluate_ranking
from mia_recsys.models import build_model
from mia_recsys.seeding import derive_seed, make_rng, set_seed
from mia_recsys.training import BprSampler, train_epoch

N_EPOCHS = 2


def main():
    cfg = load_all()
    seed = 0
    set_seed(derive_seed(seed, "target_model", cfg), cfg["experiment"]["deterministic_torch"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else
             f" | CPU threads: {torch.get_num_threads()}"))

    splits = load_table(table_name("splits", seed, cfg["data"]), cfg["data"])
    n_users, n_items = splits["user"].max() + 1, splits["item"].max() + 1
    world = splits[splits["world"] == "target"]
    train = world[world["split"] == "train"]
    val = world[world["split"] == "val"]
    tu, ti = train["user"].to_numpy(), train["item"].to_numpy()
    print(f"target world: {len(train):,} training interactions")

    tc = cfg["models"]["training"]
    for name in ("bpr_mf", "lightgcn"):
        model = build_model(name, n_users, n_items, tu, ti, cfg["models"]).to(device)
        sampler = BprSampler(tu, ti, n_items, make_rng(derive_seed(seed, "target_model", cfg)))
        opt = torch.optim.Adam(model.parameters(), lr=tc["learning_rate"])

        # warm-up epoch (the first epoch on a GPU includes start-up overhead); not timed
        train_epoch(model, sampler, opt, tc["batch_size"], device=device)

        t0 = time.time()
        for _ in range(N_EPOCHS):
            loss = train_epoch(model, sampler, opt, tc["batch_size"], device=device)
        per_epoch = (time.time() - t0) / N_EPOCHS

        t0 = time.time()
        metrics = evaluate_ranking(model, val["user"].to_numpy(), val["item"].to_numpy(),
                                   exclude_pairs=[(tu, ti)], k_list=(10, 20), device=device)
        eval_time = time.time() - t0

        print(f"\n{name}: {per_epoch:.1f} s per epoch | evaluation {eval_time:.1f} s | "
              f"BPR loss after {N_EPOCHS + 1} epochs: {loss:.4f}")
        print("   100 epochs would take about "
              f"{100 * per_epoch / 60:.0f} min ; validation metrics: "
              + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
