"""Training building blocks: BPR negative sampling, one training epoch, validation loss.

Negative sampling (models.yaml): per positive (u, i), one item j is sampled uniformly from
the items the user has NOT interacted with in the training set.
"""
import numpy as np
import torch


class BprSampler:
    def __init__(self, users: np.ndarray, items: np.ndarray, n_items: int, rng: np.random.Generator):
        self.users = np.asarray(users, dtype=np.int64)
        self.items = np.asarray(items, dtype=np.int64)
        self.n_items = n_items
        self.rng = rng
        self._keys = np.sort(self.users * n_items + self.items)   # all training positives

    def _is_positive(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        q = users * self.n_items + items
        idx = np.searchsorted(self._keys, q)
        idx[idx == len(self._keys)] = len(self._keys) - 1
        return self._keys[idx] == q

    def sample_negatives(self, users: np.ndarray) -> np.ndarray:
        """One negative per user entry; never an item the user has in the training set."""
        users = np.asarray(users, dtype=np.int64)
        neg = self.rng.integers(0, self.n_items, size=len(users))
        todo = np.flatnonzero(self._is_positive(users, neg))
        for _ in range(100):
            if len(todo) == 0:
                return neg
            neg[todo] = self.rng.integers(0, self.n_items, size=len(todo))
            todo = todo[self._is_positive(users[todo], neg[todo])]
        raise RuntimeError("Could not sample negatives (a user interacted with (almost) all items).")

    def batches(self, batch_size: int, device="cpu"):
        """Yield (users, positives, negatives) tensors for one shuffled epoch."""
        order = self.rng.permutation(len(self.users))
        for start in range(0, len(order), batch_size):
            sel = order[start:start + batch_size]
            u, p = self.users[sel], self.items[sel]
            n = self.sample_negatives(u)
            yield (torch.as_tensor(u, device=device), torch.as_tensor(p, device=device),
                   torch.as_tensor(n, device=device))


def train_epoch(model, sampler: BprSampler, optimiser, batch_size: int,
                l2_lambda: float = 0.0, device="cpu") -> float:
    """One pass over the training interactions. Returns the mean BPR loss (without L2 term)."""
    model.train()
    total, count = 0.0, 0
    for u, p, n in sampler.batches(batch_size, device):
        optimiser.zero_grad()
        loss, bpr = model.bpr_loss(u, p, n, l2_lambda)
        loss.backward()
        optimiser.step()
        total += bpr.item() * len(u)
        count += len(u)
    return total / count


def make_fixed_triples(sampler: BprSampler, users: np.ndarray, items: np.ndarray, device="cpu"):
    """Validation triples with FIXED negatives, so the validation loss is comparable across epochs.

    Negatives are drawn once; they never equal an item of the user's training set.
    """
    users = np.asarray(users, dtype=np.int64)
    neg = sampler.sample_negatives(users)
    return (torch.as_tensor(users, device=device),
            torch.as_tensor(np.asarray(items, dtype=np.int64), device=device),
            torch.as_tensor(neg, device=device))


@torch.no_grad()
def eval_bpr_loss(model, triples) -> float:
    """Mean BPR loss (no L2 term) on fixed validation triples."""
    model.eval()
    u, p, n = triples
    _, bpr = model.bpr_loss(u, p, n, 0.0)
    return bpr.item()