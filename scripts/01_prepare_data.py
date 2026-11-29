"""Step 1: prepare data. Binarise, partition into target/shadow worlds, split per user,
and sample members/non-members, for every seed in configs/experiment.yaml.

The partition mode (within_user / by_user) is set in configs/data.yaml.

Run from the project root:  python scripts/01_prepare_data.py
Output: data/processed/splits_<mode>_seed<k>.csv and members_<mode>_seed<k>.csv
"""
from mia_recsys.config import load_all
from mia_recsys.data import (load_ratings, binarise, subsample_users, make_splits,
                             save_table, table_name)
from mia_recsys.members import sample_members, summarise_members
from mia_recsys.seeding import derive_seed, make_rng


def main():
    cfg = load_all()
    cfg_data, cfg_exp = cfg["data"], cfg["experiment"]
    mode = cfg_data["partition"]["mode"]

    ratings = load_ratings(cfg_data)
    interactions = binarise(ratings, cfg_data)
    print(f"Raw ratings: {len(ratings):,} | binarised interactions: {len(interactions):,} | "
          f"users: {interactions['user'].nunique():,} | items: {interactions['item'].nunique():,}")
    print(f"Partition mode: {mode}")

    if cfg_data["debug"]["enabled"]:
        n = cfg_data["debug"]["n_users"]
        interactions = subsample_users(interactions, n, make_rng(0))
        print(f"DEBUG MODE: using {n} users, {len(interactions):,} interactions")

    for seed in cfg_exp["seeds"]:
        rng_part = make_rng(derive_seed(seed, "partition", cfg))
        rng_mem = make_rng(derive_seed(seed, "member_sampling", cfg))

        splits = make_splits(interactions, cfg_data, rng_part)
        members = sample_members(splits, cfg_data, rng_mem)

        save_table(splits, table_name("splits", seed, cfg_data), cfg_data)
        save_table(members, table_name("members", seed, cfg_data), cfg_data)

        print(f"\n--- seed {seed} ---")
        print("users per world:", splits.groupby("world")["user"].nunique().to_dict())
        print(splits.groupby(["world", "split"]).size().unstack()[["train", "val", "test"]])
        print(summarise_members(members, cfg_exp["attack"]["min_non_members_warning"]))


if __name__ == "__main__":
    main()