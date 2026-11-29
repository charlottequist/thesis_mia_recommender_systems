"""Helpers shared by the experiment scripts: world data, attack on a shadow/target pair,
and a popularity baseline for utility."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from .attack import (attack_statistic, auc, evaluate_attack, fit_thresholds, make_scorer)
from .seeding import derive_seed, make_rng


def world_data(splits: pd.DataFrame, world: str) -> dict:
    """Train/val/test (user, item) arrays of one world."""
    w = splits[splits["world"] == world]
    out = {}
    for name in ("train", "val", "test"):
        part = w[w["split"] == name]
        out[f"{name}_u"] = part["user"].to_numpy()
        out[f"{name}_i"] = part["item"].to_numpy()
    return out


class FrozenEmbeddings:
    """A snapshot of a model's final embeddings, usable wherever make_scorer expects a model."""

    def __init__(self, model):
        model.eval()
        with torch.no_grad():
            u, i = model.embeddings()
        self.u, self.i = u.detach().clone(), i.detach().clone()

    def eval(self):
        return self

    def embeddings(self):
        return self.u, self.i


class PopularityModel:
    """Non-personalised baseline: every user gets the same ranking (most popular training items)."""

    def __init__(self, train_i, n_users, n_items):
        self.n_users, self.n_items = n_users, n_items
        self.counts = torch.as_tensor(np.bincount(train_i, minlength=n_items), dtype=torch.float32)

    def eval(self):
        return self

    def score_all(self, users):
        return self.counts.unsqueeze(0).repeat(len(users), 1)


@torch.no_grad()
def reference_score_std(model, users, device: str = "cpu", batch_users: int = 512) -> float:
    """Reference scale of a model's scores (configs/defences.yaml: reference.score_std).

    Mean over the given (validation) users of the standard deviation of that user's scores
    across ALL items. Noise strengths are expressed in units of this number.
    """
    model.eval()
    users = np.unique(np.asarray(users))
    total = 0.0
    for start in range(0, len(users), batch_users):
        batch = torch.as_tensor(users[start:start + batch_users], device=device)
        total += model.score_all(batch).std(dim=1, unbiased=False).sum().item()
    return total / len(users)


class NoisyScores:
    """Output perturbation for rankings: every score the model releases gets independent
    Gaussian noise N(0, sigma^2). Wraps a model wherever evaluate_ranking expects one."""

    def __init__(self, model, sigma: float, seed: int):
        self.model, self.sigma = model, float(sigma)
        self.n_users, self.n_items = model.n_users, model.n_items
        self.gen = torch.Generator().manual_seed(int(seed))

    def eval(self):
        self.model.eval()
        return self

    @torch.no_grad()
    def score_all(self, users):
        scores = self.model.score_all(users)
        if self.sigma > 0:
            noise = torch.randn(scores.shape, generator=self.gen).to(scores.device)
            scores = scores + self.sigma * noise
        return scores


def _noisy_scorer(scorer, sigma: float, rng):
    """Output perturbation for the attacker's queries: one fresh noise draw per queried pair."""
    if not sigma or sigma <= 0:
        return scorer

    def noisy(users, items):
        s = np.asarray(scorer(users, items), dtype=np.float64)
        return s + sigma * rng.standard_normal(s.shape)

    return noisy


def popularity_penalty(train_items, n_items: int, ref_std: float, gamma: float) -> np.ndarray:
    """Popularity smoothing (configs/defences.yaml): the amount subtracted from every score of item i,
    gamma * ref_std * z_i, with z_i the z-score over all items of log(1 + n_i) and n_i the number of
    training interactions of item i in the model that is being queried."""
    counts = np.bincount(np.asarray(train_items, dtype=np.int64), minlength=n_items).astype(np.float64)
    z = np.log1p(counts)
    z = (z - z.mean()) / z.std()
    return gamma * ref_std * z


class PenalisedScores:
    """Popularity smoothing for rankings: returned score = model score - penalty[item]."""

    def __init__(self, model, penalty: np.ndarray):
        self.model = model
        self.n_users, self.n_items = model.n_users, model.n_items
        self.penalty = torch.as_tensor(np.asarray(penalty), dtype=torch.float32)

    def eval(self):
        self.model.eval()
        return self

    @torch.no_grad()
    def score_all(self, users):
        scores = self.model.score_all(users)
        return scores - self.penalty.to(scores.device)


def _penalised_scorer(scorer, penalty: np.ndarray):
    """Popularity smoothing for the attacker's queries: the item's penalty is subtracted."""
    def penalised(users, items):
        s = np.asarray(scorer(users, items), dtype=np.float64)
        return s - penalty[np.asarray(items, dtype=np.int64)]

    return penalised


def attack_pair(shadow, target, members: pd.DataFrame, n_items: int, cfg: dict, seed: int,
                device: str = "cpu", statistics=None, noise=None, penalty=None,
                return_details: bool = False):
    """Run the black-box attack: thresholds from the SHADOW model, evaluated on the TARGET model.

    `shadow` / `target` are models (or FrozenEmbeddings). Returns one dict per
    (statistic, threshold) with TPR, realised FPR, balanced accuracy, AUC, and the shadow AUC.

    noise: optional {"shadow": (sigma, noise_seed), "target": (sigma, noise_seed)} with the ABSOLUTE
    noise std added to every score the model returns to the attacker (output perturbation).
    Without it the scores are returned exactly (all earlier experiments).

    penalty: optional {"shadow": vector, "target": vector} with one value per item that is subtracted
    from the returned score (popularity smoothing).

    return_details: if True, return (rows, pairs, taus) instead of rows, where `pairs` holds the attack
    statistic of every TARGET pair (statistic, user, item, label, value) and `taus` the thresholds
    that were calibrated on the shadow model. Used by the error analysis.
    """
    ca = cfg["experiment"]["attack"]
    statistics = statistics or ca["statistics"]
    scorers = {"shadow": make_scorer(shadow, device), "target": make_scorer(target, device)}
    for world, (sigma, noise_seed) in (noise or {}).items():
        scorers[world] = _noisy_scorer(scorers[world], sigma, make_rng(noise_seed))
    for world, vector in (penalty or {}).items():
        scorers[world] = _penalised_scorer(scorers[world], np.asarray(vector, dtype=np.float64))
    base = derive_seed(seed, "attack_negatives", cfg)
    rows, details, taus = [], [], []
    for kind in statistics:
        stats, target_pairs = {}, None
        for offset, world in enumerate(("shadow", "target")):
            m = members[members["world"] == world]
            t = attack_statistic(scorers[world], m["user"].to_numpy(), m["item"].to_numpy(), kind,
                                 n_items=n_items, n_negatives=ca["bpr_negatives"],
                                 rng=make_rng(base + offset))
            lab = m["label"].to_numpy()
            stats[world] = (t[lab == 1], t[lab == 0])          # (members, non-members)
            if world == "target":
                target_pairs = pd.DataFrame({"statistic": kind, "user": m["user"].to_numpy(),
                                             "item": m["item"].to_numpy(), "label": lab, "value": t})

        thresholds = fit_thresholds(stats["shadow"][0], stats["shadow"][1], ca["alpha"])
        shadow_auc = auc(*stats["shadow"])
        for row in evaluate_attack(thresholds, *stats["target"]):
            row.update({"statistic": kind, "shadow_auc": shadow_auc,
                        "n_target_non_members": len(stats["target"][1])})
            rows.append(row)
        details.append(target_pairs)
        taus.extend({"statistic": kind, "threshold": name, "tau": float(tau)}
                    for name, tau in thresholds.items())
    if return_details:
        return rows, pd.concat(details, ignore_index=True), pd.DataFrame(taus)
    return rows


@torch.no_grad()
def hit_table(model, eval_users, eval_items, exclude_pairs, k: int = 10, batch_users: int = 1024,
              device: str = "cpu") -> pd.DataFrame:
    """For every evaluation pair (user, item): is the item in the user's top-k?

    Same ranking rule as metrics.evaluate_ranking (all items scored, the excluded training items
    removed). The per-user recall is the mean of `hit` over a user's pairs, so Recall@k of any group
    of users or items can be computed afterwards.
    """
    model.eval()
    n_users, n_items = model.n_users, model.n_items
    eval_users = np.asarray(eval_users, dtype=np.int64)
    eval_items = np.asarray(eval_items, dtype=np.int64)
    ex_u = np.concatenate([np.asarray(p[0]) for p in exclude_pairs]).astype(np.int64)
    ex_i = np.concatenate([np.asarray(p[1]) for p in exclude_pairs]).astype(np.int64)
    excl = sp.csr_matrix((np.ones(len(ex_u), dtype=np.float32), (ex_u, ex_i)),
                         shape=(n_users, n_items))
    users = np.unique(eval_users)
    hit = np.zeros(len(eval_users), dtype=bool)
    pos = np.full(n_users, -1, dtype=np.int64)
    for start in range(0, len(users), batch_users):
        batch = users[start:start + batch_users]
        scores = model.score_all(torch.as_tensor(batch, device=device))
        e = excl[batch].tocoo()
        scores[torch.as_tensor(e.row.astype(np.int64), device=device),
               torch.as_tensor(e.col.astype(np.int64), device=device)] = -float("inf")
        top = scores.topk(k, dim=1).indices.cpu().numpy()
        pos[batch] = np.arange(len(batch))
        sel = np.flatnonzero(np.isin(eval_users, batch))
        hit[sel] = (top[pos[eval_users[sel]]] == eval_items[sel, None]).any(axis=1)
    return pd.DataFrame({"user": eval_users, "item": eval_items, "hit": hit})