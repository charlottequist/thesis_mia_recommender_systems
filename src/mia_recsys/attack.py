"""Black-box membership inference attack (Methodology 3.2 / 3.3.5).

What the attacker observes
    For any (user, item) pair he chooses, the system returns the relevance score s(u, i).
    He sees nothing else: no training data, no parameters, no rankings of other users.

Attacker statistic t(u, i)  (higher = more member-like)
    'score'    : t = s(u, i)
    'bpr_loss' : t = - (1/K) * sum_k BPR-loss(u, i, j_k) = (1/K) * sum_k log sigmoid(s(u,i) - s(u,j_k)),
                 with K items j_k that the attacker draws at random from all items.
                 Because it compares an item with other items of the SAME user, it is less
                 sensitive to differences in score scale between users.

Decision rule
    predict "member" if t(u, i) >= tau.

Thresholds (calibrated on the SHADOW model only)
    alpha-thresholds : tau such that the FPR on shadow non-members equals alpha (0.1%, 1%).
    youden           : tau that maximises balanced accuracy (TPR - FPR) on the shadow model.
    A threshold is then APPLIED to the target model, where the realised FPR is measured: it can
    differ from alpha because the threshold may not transfer perfectly.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

STATISTICS = ("score", "bpr_loss")


# ---------------------------------------------------------------- query interface
def _to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def make_scorer(model, device="cpu", chunk: int = 200_000):
    """Black-box query interface: scorer(users, items) -> numpy array of relevance scores.

    Takes a SNAPSHOT of the model's final embeddings at the moment of the call, so call it
    again after the model has changed (e.g. at a new checkpoint).
    """
    import torch
    model.eval()
    with torch.no_grad():
        user_all, item_all = model.embeddings()
        user_all, item_all = user_all.detach(), item_all.detach()

    def scorer(users, items):
        users = np.asarray(users, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)
        out = []
        with torch.no_grad():
            for start in range(0, len(users), chunk):
                u = torch.as_tensor(users[start:start + chunk], device=device)
                i = torch.as_tensor(items[start:start + chunk], device=device)
                out.append(_to_numpy((user_all[u] * item_all[i]).sum(-1)))
        return np.concatenate(out) if out else np.empty(0)

    return scorer


# ---------------------------------------------------------------- statistics
def attack_statistic(scorer, users, items, kind: str = "score", n_items: int = None,
                     n_negatives: int = 10, rng: np.random.Generator = None) -> np.ndarray:
    """Attacker statistic for each (user, item) query; higher = more member-like."""
    users = np.asarray(users, dtype=np.int64)
    items = np.asarray(items, dtype=np.int64)
    s_pos = np.asarray(scorer(users, items), dtype=np.float64)
    if kind == "score":
        return s_pos
    if kind == "bpr_loss":
        if n_items is None or rng is None:
            raise ValueError("bpr_loss needs n_items and an rng for the random items.")
        neg = rng.integers(0, n_items, size=(len(users), n_negatives))
        s_neg = np.asarray(scorer(np.repeat(users, n_negatives), neg.ravel()),
                           dtype=np.float64).reshape(len(users), n_negatives)
        diff = s_pos[:, None] - s_neg
        return -np.logaddexp(0.0, -diff).mean(axis=1)        # mean of log sigmoid(diff)
    raise ValueError(f"Unknown statistic {kind!r}; choose from {STATISTICS}.")


# ---------------------------------------------------------------- thresholds
def calibrate_threshold(nonmember_stats, alpha: float) -> float:
    """tau such that (about) a fraction alpha of the given non-members has t >= tau."""
    return float(np.quantile(np.asarray(nonmember_stats), 1.0 - alpha, method="higher"))


def youden_threshold(member_stats, nonmember_stats) -> float:
    """tau that maximises TPR - FPR (= balanced accuracy up to a constant) on the given data."""
    y = np.r_[np.ones(len(member_stats)), np.zeros(len(nonmember_stats))]
    s = np.r_[np.asarray(member_stats), np.asarray(nonmember_stats)]
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def fit_thresholds(shadow_member_stats, shadow_nonmember_stats, alphas) -> dict:
    """All thresholds from ONE shadow model: {'alpha=0.001': tau, ..., 'youden': tau}."""
    th = {f"alpha={a:g}": calibrate_threshold(shadow_nonmember_stats, a) for a in alphas}
    th["youden"] = youden_threshold(shadow_member_stats, shadow_nonmember_stats)
    return th


# ---------------------------------------------------------------- evaluation
def auc(member_stats, nonmember_stats) -> float:
    y = np.r_[np.ones(len(member_stats)), np.zeros(len(nonmember_stats))]
    return float(roc_auc_score(y, np.r_[np.asarray(member_stats), np.asarray(nonmember_stats)]))


def rates(member_stats, nonmember_stats, tau: float):
    """(TPR, FPR) of the rule 't >= tau'."""
    return (float(np.mean(np.asarray(member_stats) >= tau)),
            float(np.mean(np.asarray(nonmember_stats) >= tau)))


def evaluate_attack(thresholds: dict, target_member_stats, target_nonmember_stats) -> list:
    """Apply thresholds (from a shadow model) to the TARGET model.

    Returns one dict per threshold with: threshold name, alpha (or None), tau, tpr,
    realised fpr, balanced_accuracy, and the target AUC (threshold-free, same in every row).
    """
    target_auc = auc(target_member_stats, target_nonmember_stats)
    rows = []
    for name, tau in thresholds.items():
        tpr, fpr = rates(target_member_stats, target_nonmember_stats, tau)
        rows.append({
            "threshold": name,
            "alpha": float(name.split("=")[1]) if name.startswith("alpha=") else None,
            "tau": tau,
            "tpr": tpr,
            "fpr": fpr,                                   # realised FPR on the target model
            "balanced_accuracy": (tpr + (1.0 - fpr)) / 2.0,
            "auc": target_auc,
        })
    return rows