"""Tests for the models, negative sampler, metrics and a small learning check (synthetic data)."""
import numpy as np
import pytest
import torch

from mia_recsys.metrics import evaluate_ranking
from mia_recsys.models import BPRMF, LightGCN, build_norm_adjacency
from mia_recsys.training import BprSampler, eval_bpr_loss, make_fixed_triples, train_epoch


# ---------- adjacency ----------
def test_adjacency_is_symmetric_normalised_and_bipartite():
    users = np.array([0, 0, 1, 2])
    items = np.array([0, 1, 1, 2])           # degrees: users 2,1,1 ; items 1,2,1
    adj = build_norm_adjacency(users, items, n_users=3, n_items=3).to_dense().numpy()
    assert np.allclose(adj, adj.T)
    assert np.allclose(adj[:3, :3], 0) and np.allclose(adj[3:, 3:], 0)   # no user-user / item-item edges
    assert np.isclose(adj[0, 3 + 0], 1 / np.sqrt(2 * 1))                  # user0-item0
    assert np.isclose(adj[0, 3 + 1], 1 / np.sqrt(2 * 2))                  # user0-item1
    assert np.isclose(adj[1, 3 + 1], 1 / np.sqrt(1 * 2))                  # user1-item1


def test_adjacency_handles_nodes_without_training_interactions():
    adj = build_norm_adjacency(np.array([0]), np.array([0]), n_users=2, n_items=2).to_dense().numpy()
    assert np.isfinite(adj).all()
    assert np.allclose(adj[1], 0) and np.allclose(adj[:, 3], 0)           # isolated user 1 / item 1


# ---------- sampler ----------
def test_negatives_are_never_training_positives_and_reproducible():
    rng = np.random.default_rng(0)
    users = rng.integers(0, 20, 500)
    items = rng.integers(0, 30, 500)
    s = BprSampler(users, items, n_items=30, rng=np.random.default_rng(1))
    query = np.repeat(np.arange(20), 100)
    neg = s.sample_negatives(query)
    positives = set(zip(users.tolist(), items.tolist()))
    assert not any((u, j) in positives for u, j in zip(query.tolist(), neg.tolist()))
    s2 = BprSampler(users, items, n_items=30, rng=np.random.default_rng(1))
    assert np.array_equal(neg, s2.sample_negatives(query))


# ---------- loss ----------
def test_l2_penalty_increases_total_loss_but_not_bpr_loss():
    torch.manual_seed(0)
    m = BPRMF(5, 8, dim=4)
    u, p, n = torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5])
    total0, bpr0 = m.bpr_loss(u, p, n, 0.0)
    total1, bpr1 = m.bpr_loss(u, p, n, 0.5)
    assert torch.isclose(bpr0, bpr1) and torch.isclose(total0, bpr0)
    assert total1 > bpr1


# ---------- metrics (hand-computed) ----------
class FixedScores:
    """Stand-in model with prescribed scores."""
    def __init__(self, scores):
        self.scores = torch.tensor(scores, dtype=torch.float32)
        self.n_users, self.n_items = self.scores.shape

    def eval(self):
        return self

    def score_all(self, users):
        return self.scores[users].clone()


def test_recall_and_ndcg_against_hand_computed_values():
    # one user, 5 items; scores rank items 4,3,2,1,0 (best first); item 4 is a training item
    model = FixedScores([[0.1, 0.2, 0.3, 0.4, 0.9]])
    out = evaluate_ranking(model, eval_users=[0, 0], eval_items=[3, 1],
                           exclude_pairs=[([0], [4])], k_list=(2, 3))
    # after excluding item 4 the ranking is 3,2,1,0 ; relevant items: {3, 1}
    # k=2: hits at rank1 only -> recall 1/2 ; DCG = 1 ; IDCG = 1 + 1/log2(3)
    assert np.isclose(out["recall@2"], 0.5)
    assert np.isclose(out["ndcg@2"], 1.0 / (1.0 + 1.0 / np.log2(3)))
    # k=3: hits at rank1 and rank3 -> recall 1 ; DCG = 1 + 1/log2(4) ; IDCG = 1 + 1/log2(3)
    assert np.isclose(out["recall@3"], 1.0)
    assert np.isclose(out["ndcg@3"], (1 + 0.5) / (1 + 1 / np.log2(3)))


def test_perfect_ranking_gives_ndcg_one():
    model = FixedScores([[0.9, 0.8, 0.1, 0.0]])
    out = evaluate_ranking(model, [0, 0], [0, 1], exclude_pairs=[([0], [3])], k_list=(2,))
    assert np.isclose(out["ndcg@2"], 1.0) and np.isclose(out["recall@2"], 1.0)


# ---------- learning ----------
def _toy_data(seed=0):
    """Two user groups with disjoint item tastes: users 0-29 like items 0-49, users 30-59 items 50-99."""
    rng = np.random.default_rng(seed)
    tr_u, tr_i, te_u, te_i = [], [], [], []
    for u in range(60):
        pool = np.arange(0, 50) if u < 30 else np.arange(50, 100)
        liked = rng.choice(pool, size=25, replace=False)
        te_i += liked[:5].tolist(); te_u += [u] * 5
        tr_i += liked[5:].tolist(); tr_u += [u] * 20
    return (np.array(tr_u), np.array(tr_i), np.array(te_u), np.array(te_i))


@pytest.mark.parametrize("name", ["bpr_mf", "lightgcn"])
def test_models_learn_group_structure(name):
    torch.manual_seed(0)
    tr_u, tr_i, te_u, te_i = _toy_data()
    if name == "bpr_mf":
        model = BPRMF(60, 100, dim=16)
    else:
        model = LightGCN(60, 100, build_norm_adjacency(tr_u, tr_i, 60, 100), dim=16, n_layers=2)
    sampler = BprSampler(tr_u, tr_i, 100, np.random.default_rng(0))
    triples = make_fixed_triples(sampler, te_u, te_i)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)

    loss_first = train_epoch(model, sampler, opt, batch_size=64)
    for _ in range(40):
        loss_last = train_epoch(model, sampler, opt, batch_size=64)
    assert loss_last < loss_first                                    # training loss goes down
    assert eval_bpr_loss(model, triples) < np.log(2)                 # better than a random model

    out = evaluate_ranking(model, te_u, te_i, exclude_pairs=[(tr_u, tr_i)], k_list=(10,))
    # random ranking over the 80 unmasked items would give recall@10 of about 0.125
    assert out["recall@10"] > 0.25, out