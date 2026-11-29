"""Data loading, binarisation, target/shadow partition and per-user splits.

Pipeline (Methodology 3.3.1-3.3.2):
    ratings.dat -> binarise -> partition into a target and a shadow world (disjoint)
    -> split each world per user into train/val/test.

Partition modes (configs/data.yaml, partition.mode):
    within_user : every user's interactions are divided over BOTH worlds. Both worlds contain
                  the same users (the attacker has auxiliary data about the target users).
    by_user     : every user belongs to ONE world. The worlds contain different users
                  (the attacker has data from other users of the same population).

Every function that uses randomness takes a NumPy Generator (see seeding.make_rng),
so that the result depends only on the seed.
"""
import numpy as np
import pandas as pd

from .config import project_path

PARTITION_MODES = ("within_user", "by_user")


def load_ratings(cfg_data: dict) -> pd.DataFrame:
    """Read the raw MovieLens ratings file (columns: user_id, item_id, rating, timestamp)."""
    d = cfg_data["dataset"]
    path = project_path(d["raw_dir"]) / d["ratings_file"]
    if not path.exists():
        raise FileNotFoundError(f"Ratings file not found: {path}")
    # '::' is a multi-character separator, which needs the (slower) python engine
    return pd.read_csv(path, sep=d["separator"], engine="python", header=None, names=d["columns"])


def binarise(ratings: pd.DataFrame, cfg_data: dict) -> pd.DataFrame:
    """Keep every observed rating as one positive interaction (rating value is not used).

    Returns a DataFrame with columns 'user' and 'item' (contiguous ids 0..n-1 if remap_ids).
    """
    b = cfg_data["binarise"]
    out = ratings.loc[ratings["rating"] >= b["positive_threshold"], ["user_id", "item_id"]]
    out = out.drop_duplicates().copy()
    if b["remap_ids"]:
        out["user"] = pd.factorize(out["user_id"], sort=True)[0]
        out["item"] = pd.factorize(out["item_id"], sort=True)[0]
    else:
        out["user"], out["item"] = out["user_id"], out["item_id"]
    return out[["user", "item"]].sort_values(["user", "item"]).reset_index(drop=True)


def subsample_users(interactions: pd.DataFrame, n_users: int, rng: np.random.Generator) -> pd.DataFrame:
    """Debug mode: keep all interactions of a random subset of users."""
    users = np.sort(rng.choice(interactions["user"].unique(), size=n_users, replace=False))
    return interactions[interactions["user"].isin(users)].reset_index(drop=True)


def _split_sizes(m: int, cfg_split: dict) -> tuple:
    """Number of train/val/test interactions for a user with m interactions in one world."""
    min_vt = cfg_split["min_val_test_per_user"]
    n_test = max(min_vt, int(round(cfg_split["test"] * m)))
    n_val = max(min_vt, int(round(cfg_split["val"] * m)))
    n_train = m - n_val - n_test
    if n_train < 1:
        raise ValueError(f"User with {m} interactions in one world is too small to split.")
    return n_train, n_val, n_test


def make_splits(interactions: pd.DataFrame, cfg_data: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Partition into target/shadow worlds and split each world per user.

    Returns a DataFrame with columns: user, item, world ('target'/'shadow'),
    split ('train'/'val'/'test'). Every (user, item) pair appears exactly once.
    """
    part = cfg_data["partition"]
    mode = part.get("mode", "within_user")
    if mode not in PARTITION_MODES:
        raise ValueError(f"partition.mode must be one of {PARTITION_MODES}, got {mode!r}")
    frac_target = part["target_fraction"]
    cfg_split = cfg_data["split"]

    target_users = set()
    if mode == "by_user":
        all_users = np.sort(interactions["user"].unique())
        n_target_users = int(round(frac_target * len(all_users)))
        target_users = set(rng.permutation(all_users)[:n_target_users].tolist())

    users_out, items_out, worlds_out, splits_out = [], [], [], []
    for user, grp in interactions.groupby("user", sort=True):
        items = grp["item"].to_numpy()
        items = items[rng.permutation(len(items))]          # random order for this user
        if mode == "within_user":
            n_target = int(round(frac_target * len(items)))
            halves = (("target", items[:n_target]), ("shadow", items[n_target:]))
        else:                                               # by_user: the whole user goes to one world
            halves = ((("target" if user in target_users else "shadow"), items),)

        for world, w_items in halves:
            n_train, n_val, n_test = _split_sizes(len(w_items), cfg_split)
            # w_items is already in random order, so slicing gives a random split
            parts = (("train", w_items[:n_train]),
                     ("val", w_items[n_train:n_train + n_val]),
                     ("test", w_items[n_train + n_val:]))
            for split, part_items in parts:
                users_out.append(np.full(len(part_items), user))
                items_out.append(part_items)
                worlds_out.append(np.full(len(part_items), world))
                splits_out.append(np.full(len(part_items), split))

    return pd.DataFrame({
        "user": np.concatenate(users_out),
        "item": np.concatenate(items_out),
        "world": np.concatenate(worlds_out),
        "split": np.concatenate(splits_out),
    })


def table_name(kind: str, seed: int, cfg_data: dict) -> str:
    """File name (without extension) of a processed table, e.g. 'splits_within_user_seed0'."""
    mode = cfg_data["partition"].get("mode", "within_user")
    return f"{kind}_{mode}_seed{seed}"


def save_table(df: pd.DataFrame, name: str, cfg_data: dict):
    """Save a table to data/processed/<name>.csv and return the path."""
    out_dir = project_path(cfg_data["dataset"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def load_table(name: str, cfg_data: dict) -> pd.DataFrame:
    path = project_path(cfg_data["dataset"]["processed_dir"]) / f"{name}.csv"
    return pd.read_csv(path)