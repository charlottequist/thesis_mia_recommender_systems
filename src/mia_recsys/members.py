"""Members and non-members for the membership inference attack (Methodology 3.3.3).

A member is a (user, item) pair from the TRAIN set of the model being attacked.
A non-member is a pair of the same user from that world's held-out TEST set.
Per user and world, n_u = min(|train_u|, |test_u|) of each class is sampled, so the
classes are balanced overall and per user.
"""
import warnings

import numpy as np
import pandas as pd


def sample_members(splits: pd.DataFrame, cfg_data: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Sample members (label 1) and non-members (label 0) for both worlds.

    Returns a DataFrame with columns: user, item, world, label.
    """
    m = cfg_data["members"]
    if m["rule"] != "min_train_test" or m["ratio"] != 1.0:
        raise NotImplementedError("Only rule 'min_train_test' with ratio 1.0 is implemented.")

    train = splits[splits["split"] == "train"]
    test = splits[splits["split"] == "test"]
    train_items = {k: g["item"].to_numpy() for k, g in train.groupby(["world", "user"])}
    test_items = {k: g["item"].to_numpy() for k, g in test.groupby(["world", "user"])}

    users_out, items_out, worlds_out, labels_out = [], [], [], []
    for key in sorted(train_items.keys() & test_items.keys()):   # sorted: reproducible order
        world, user = key
        n_u = min(len(train_items[key]), len(test_items[key]))
        members = rng.choice(train_items[key], size=n_u, replace=False)
        non_members = rng.choice(test_items[key], size=n_u, replace=False)
        for items, label in ((members, 1), (non_members, 0)):
            users_out.append(np.full(len(items), user))
            items_out.append(items)
            worlds_out.append(np.full(len(items), world))
            labels_out.append(np.full(len(items), label))

    return pd.DataFrame({
        "user": np.concatenate(users_out),
        "item": np.concatenate(items_out),
        "world": np.concatenate(worlds_out),
        "label": np.concatenate(labels_out),
    })


def summarise_members(members: pd.DataFrame, min_non_members: int = 0) -> pd.DataFrame:
    """Count members and non-members per world; warn if there are too few non-members.

    An FPR of 0.1% is only measurable with enough non-members: with 5,000 non-members
    it corresponds to just 5 false positives.
    """
    counts = members.groupby(["world", "label"]).size().unstack(fill_value=0)
    counts.columns = ["non_members", "members"]
    for world, row in counts.iterrows():
        if row["non_members"] < min_non_members:
            warnings.warn(
                f"{world}: only {row['non_members']} non-members; an FPR of 0.1% is "
                f"estimated from very few false positives.", stacklevel=2)
    return counts