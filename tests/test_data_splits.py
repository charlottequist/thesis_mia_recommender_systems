"""Leakage and balance tests for BOTH partition modes. Synthetic data: no MovieLens needed."""
import copy

import numpy as np
import pandas as pd
import pytest

from mia_recsys.config import load_config
from mia_recsys.data import make_splits, table_name
from mia_recsys.members import sample_members


@pytest.fixture(scope="module", params=["within_user", "by_user"])
def mode(request):
    return request.param


@pytest.fixture(scope="module")
def cfg_data(mode):
    cfg = copy.deepcopy(load_config("data"))
    cfg["partition"]["mode"] = mode
    return cfg


@pytest.fixture(scope="module")
def interactions():
    """200 users, 300 items, 20-120 unique interactions per user (like ML-1M: >= 20)."""
    rng = np.random.default_rng(123)
    rows = []
    for user in range(200):
        n = rng.integers(20, 121)
        for item in rng.choice(300, size=n, replace=False):
            rows.append((user, int(item)))
    return pd.DataFrame(rows, columns=["user", "item"])


@pytest.fixture(scope="module")
def splits(interactions, cfg_data):
    return make_splits(interactions, cfg_data, np.random.default_rng(0))


@pytest.fixture(scope="module")
def members(splits, cfg_data):
    return sample_members(splits, cfg_data, np.random.default_rng(1))


def pairs(df):
    return set(zip(df["user"], df["item"]))


# ---------- splits ----------
def test_every_interaction_used_exactly_once(interactions, splits):
    assert len(splits) == len(interactions)
    assert not splits.duplicated(["user", "item"]).any()
    assert pairs(splits) == pairs(interactions)


def test_target_and_shadow_are_disjoint(splits):
    target = pairs(splits[splits["world"] == "target"])
    shadow = pairs(splits[splits["world"] == "shadow"])
    assert target.isdisjoint(shadow)


def test_train_val_test_are_disjoint_within_each_world(splits):
    for world in ("target", "shadow"):
        w = splits[splits["world"] == world]
        train, val, test = (pairs(w[w["split"] == s]) for s in ("train", "val", "test"))
        assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)


def test_split_fractions_are_close_to_config(splits, cfg_data):
    for world in ("target", "shadow"):
        w = splits[splits["world"] == world]
        share = w["split"].value_counts(normalize=True)
        for s in ("train", "val", "test"):
            assert abs(share[s] - cfg_data["split"][s]) < 0.03, (world, s, share[s])


def test_every_user_in_a_world_has_train_val_and_test(splits):
    counts = splits.groupby(["world", "user", "split"]).size().unstack(fill_value=0)
    assert (counts["train"] >= 1).all()
    assert (counts["val"] >= 1).all()
    assert (counts["test"] >= 1).all()


def test_user_overlap_between_worlds_matches_the_mode(splits, interactions, mode):
    target_users = set(splits.loc[splits["world"] == "target", "user"])
    shadow_users = set(splits.loc[splits["world"] == "shadow", "user"])
    all_users = set(interactions["user"])
    if mode == "within_user":
        # documented assumption: both worlds contain the SAME users
        assert target_users == shadow_users == all_users
    else:
        assert target_users.isdisjoint(shadow_users)
        assert target_users | shadow_users == all_users


def test_partition_sizes_match_the_mode(splits, interactions, cfg_data, mode):
    frac = cfg_data["partition"]["target_fraction"]
    if mode == "within_user":
        n_total = interactions.groupby("user").size()
        n_target = splits[splits["world"] == "target"].groupby("user").size()
        assert ((n_target - frac * n_total).abs() <= 1).all()          # about half per user
    else:
        n_users_target = splits.loc[splits["world"] == "target", "user"].nunique()
        assert n_users_target == int(round(frac * interactions["user"].nunique()))


def test_splits_are_reproducible_and_seed_dependent(interactions, cfg_data):
    a = make_splits(interactions, cfg_data, np.random.default_rng(5))
    b = make_splits(interactions, cfg_data, np.random.default_rng(5))
    c = make_splits(interactions, cfg_data, np.random.default_rng(6))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_unknown_mode_is_rejected(interactions, cfg_data):
    bad = copy.deepcopy(cfg_data)
    bad["partition"]["mode"] = "something_else"
    with pytest.raises(ValueError):
        make_splits(interactions, bad, np.random.default_rng(0))


def test_table_name_contains_the_mode(cfg_data, mode):
    assert table_name("splits", 2, cfg_data) == f"splits_{mode}_seed2"


# ---------- members and non-members ----------
def test_members_come_from_train_and_non_members_from_test(members, splits):
    merged = members.merge(splits, on=["user", "item", "world"], how="left", validate="one_to_one")
    assert merged["split"].notna().all()                       # every sampled pair exists
    assert (merged.loc[merged["label"] == 1, "split"] == "train").all()
    assert (merged.loc[merged["label"] == 0, "split"] == "test").all()


def test_members_and_non_members_are_balanced_per_user_and_world(members):
    counts = members.groupby(["world", "user", "label"]).size().unstack(fill_value=0)
    assert (counts[0] == counts[1]).all()
    assert (counts[0] >= 1).all()


def test_n_u_is_min_of_train_and_test_size(members, splits):
    sizes = splits[splits["split"].isin(["train", "test"])].groupby(
        ["world", "user", "split"]).size().unstack()
    expected = sizes[["train", "test"]].min(axis=1)
    got = members[members["label"] == 1].groupby(["world", "user"]).size()
    pd.testing.assert_series_equal(got.sort_index(), expected.sort_index(),
                                   check_names=False, check_dtype=False)


def test_no_pair_is_both_member_and_non_member(members):
    assert not members.duplicated(["world", "user", "item"]).any()


def test_members_in_target_world_never_appear_in_shadow_world(members):
    t = pairs(members[members["world"] == "target"])
    s = pairs(members[members["world"] == "shadow"])
    assert t.isdisjoint(s)