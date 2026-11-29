"""BPR-MF (Rendle et al., 2009) and LightGCN (He et al., 2020).

Both models learn one embedding per user and per item and score a (user, item) pair as
the dot product of the two final embeddings. They differ only in how the final embeddings
are obtained:
    BPR-MF   : the embeddings are used as learned.
    LightGCN : the embeddings are propagated over the normalised user-item graph and the
               layers 0..K are averaged.
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_norm_adjacency(users: np.ndarray, items: np.ndarray, n_users: int, n_items: int) -> torch.Tensor:
    """Symmetrically normalised adjacency D^-1/2 A D^-1/2 of the bipartite user-item graph.

    A = [[0, R], [R^T, 0]] where R[u, i] = 1 for every TRAINING interaction (u, i).
    Nodes 0..n_users-1 are users, nodes n_users.. are items. Nodes without any training
    interaction have degree 0 and simply get an all-zero row (no division by zero).
    """
    r = sp.coo_matrix((np.ones(len(users), dtype=np.float32), (users, items)),
                      shape=(n_users, n_items))
    a = sp.bmat([[None, r], [r.T, None]], format="csr")
    deg = np.asarray(a.sum(axis=1)).ravel()
    with np.errstate(divide="ignore"):
        d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    d = sp.diags(d_inv_sqrt)
    norm = (d @ a @ d).tocoo()
    indices = torch.from_numpy(np.vstack([norm.row, norm.col]).astype(np.int64))
    values = torch.from_numpy(norm.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, size=norm.shape).coalesce()


class RecModel(nn.Module):
    """Shared interface: embeddings(), layer0(), scoring and the BPR loss."""

    def __init__(self, n_users: int, n_items: int, dim: int, init_std: float):
        super().__init__()
        self.n_users, self.n_items = n_users, n_items
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_emb.weight, std=init_std)
        nn.init.normal_(self.item_emb.weight, std=init_std)

    def embeddings(self):
        """Final (user_embeddings, item_embeddings) used for scoring."""
        raise NotImplementedError

    def layer0(self, users, pos, neg):
        """The learned (layer-0) embeddings of a batch; these receive the L2 penalty."""
        return self.user_emb(users), self.item_emb(pos), self.item_emb(neg)

    def bpr_loss(self, users, pos, neg, l2_lambda: float = 0.0):
        """Returns (total_loss, bpr_loss). total = bpr + L2 penalty (defences.yaml: l2).

        penalty = lambda * 1/(2B) * sum over the batch of (|e_u|^2 + |e_i|^2 + |e_j|^2)
        """
        user_all, item_all = self.embeddings()
        u, p, n = user_all[users], item_all[pos], item_all[neg]
        bpr = -F.logsigmoid((u * p).sum(-1) - (u * n).sum(-1)).mean()
        total = bpr
        if l2_lambda > 0:
            u0, p0, n0 = self.layer0(users, pos, neg)
            reg = (u0.pow(2).sum() + p0.pow(2).sum() + n0.pow(2).sum()) / (2 * len(users))
            total = bpr + l2_lambda * reg
        return total, bpr

    @torch.no_grad()
    def score_pairs(self, users, items) -> torch.Tensor:
        """Relevance score s(u, i) for given pairs (the quantity the attacker observes)."""
        user_all, item_all = self.embeddings()
        return (user_all[users] * item_all[items]).sum(-1)

    @torch.no_grad()
    def score_all(self, users) -> torch.Tensor:
        """Scores of the given users for ALL items: shape (len(users), n_items)."""
        user_all, item_all = self.embeddings()
        return user_all[users] @ item_all.T


class BPRMF(RecModel):
    def __init__(self, n_users, n_items, dim: int = 64, init_std: float = 0.1):
        super().__init__(n_users, n_items, dim, init_std)

    def embeddings(self):
        return self.user_emb.weight, self.item_emb.weight


class LightGCN(RecModel):
    def __init__(self, n_users, n_items, adj: torch.Tensor, dim: int = 64,
                 n_layers: int = 3, init_std: float = 0.1):
        super().__init__(n_users, n_items, dim, init_std)
        self.n_layers = n_layers
        self.register_buffer("adj", adj)       # moves with the model to the right device

    def embeddings(self):
        x = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        layers = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.adj, x)
            layers.append(x)
        final = torch.stack(layers, dim=0).mean(dim=0)        # uniform mean over layers 0..K
        return final[: self.n_users], final[self.n_users:]


def build_model(name: str, n_users: int, n_items: int, train_users: np.ndarray,
                train_items: np.ndarray, cfg_models: dict) -> RecModel:
    """Create a model from configs/models.yaml. Graph-based models use TRAINING pairs only."""
    if name == "bpr_mf":
        c = cfg_models["bpr_mf"]
        return BPRMF(n_users, n_items, c["embedding_dim"], c["init"]["std"])
    if name == "lightgcn":
        c = cfg_models["lightgcn"]
        adj = build_norm_adjacency(train_users, train_items, n_users, n_items)
        return LightGCN(n_users, n_items, adj, c["embedding_dim"], c["n_layers"], c["init"]["std"])
    raise ValueError(f"Unknown model: {name}")