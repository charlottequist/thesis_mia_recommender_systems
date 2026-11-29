"""Utility metrics: Recall@k and NDCG@k with full ranking over all items (models.yaml: evaluation).

For each user with at least one evaluation interaction:
  1. score ALL items,
  2. remove ("exclude") items the user already interacted with in the excluded sets
     (always the training set),
  3. take the top-k items and compare them with the user's evaluation interactions.
Recall@k = hits / |evaluation items of the user|.
NDCG@k   = DCG@k / IDCG@k with binary relevance and discount 1/log2(rank + 1).
Both are averaged over users.
"""
import numpy as np
import scipy.sparse as sp
import torch


def _csr(users, items, n_users, n_items) -> sp.csr_matrix:
    m = sp.coo_matrix((np.ones(len(users), dtype=np.float32), (users, items)),
                      shape=(n_users, n_items)).tocsr()
    m.data[:] = 1.0                                   # guard against duplicate pairs
    return m


@torch.no_grad()
def evaluate_ranking(model, eval_users, eval_items, exclude_pairs, k_list=(10,),
                     batch_users: int = 1024, device="cpu") -> dict:
    """Returns {'recall@k': ..., 'ndcg@k': ...} averaged over users with >= 1 eval item.

    exclude_pairs: list of (users, items) arrays whose items are removed from the ranking
                   (pass the training pairs; optionally also validation pairs).
    """
    model.eval()
    n_users, n_items = model.n_users, model.n_items
    rel = _csr(np.asarray(eval_users), np.asarray(eval_items), n_users, n_items)
    ex_u = np.concatenate([np.asarray(p[0]) for p in exclude_pairs])
    ex_i = np.concatenate([np.asarray(p[1]) for p in exclude_pairs])
    excl = _csr(ex_u, ex_i, n_users, n_items)

    max_k = max(k_list)
    discount = 1.0 / np.log2(np.arange(2, max_k + 2))
    ideal_dcg = np.cumsum(discount)                   # ideal_dcg[m-1] = IDCG with m relevant items

    users = np.flatnonzero(np.diff(rel.indptr) > 0)   # users with at least one eval item
    sums = {k: [0.0, 0.0] for k in k_list}            # [recall_sum, ndcg_sum]

    for start in range(0, len(users), batch_users):
        batch = users[start:start + batch_users]
        scores = model.score_all(torch.as_tensor(batch, device=device))
        e = excl[batch].tocoo()
        scores[torch.as_tensor(e.row.astype(np.int64), device=device),
               torch.as_tensor(e.col.astype(np.int64), device=device)] = -float("inf")
        top = scores.topk(max_k, dim=1).indices.cpu().numpy()

        rel_dense = rel[batch].toarray()
        hits = np.take_along_axis(rel_dense, top, axis=1)       # (batch, max_k) 0/1
        n_rel = rel_dense.sum(axis=1)
        for k in k_list:
            recall = hits[:, :k].sum(axis=1) / n_rel
            dcg = (hits[:, :k] * discount[:k]).sum(axis=1)
            idcg = ideal_dcg[np.minimum(n_rel, k).astype(int) - 1]
            sums[k][0] += recall.sum()
            sums[k][1] += (dcg / idcg).sum()

    out = {}
    for k in k_list:
        out[f"recall@{k}"] = sums[k][0] / len(users)
        out[f"ndcg@{k}"] = sums[k][1] / len(users)
    return out