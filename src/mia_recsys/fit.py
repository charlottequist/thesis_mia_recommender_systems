"""Training loop with the STANDARD protocol (configs/models.yaml: training).

    * Adam, BPR loss, one uniformly sampled negative per positive (see training.py)
    * after every epoch: validation Recall@20 (full ranking, training items excluded)
    * early stopping: stop when that metric has not improved for `patience` epochs and restore
      the weights of the best epoch (can be switched off for the separate overfitting analysis)
    * after every epoch we also log a TRAIN and a VALIDATION BPR loss, both computed in eval
      mode on FIXED (user, positive, negative) triples, so the two curves and the generalisation
      gap (val - train) are comparable across epochs.
"""
import copy

import numpy as np
import torch

from .metrics import evaluate_ranking
from .training import BprSampler, eval_bpr_loss, make_fixed_triples, train_epoch


def _parse_metric(name: str):
    """'recall@20' -> ('recall@20', 20)."""
    return name, int(name.split("@")[1])


def fit_model(model, train_u, train_i, val_u, val_i, n_items, rng, cfg_models, *,
              l2_lambda: float = 0.0, early_stopping: bool = True, max_epochs: int = None,
              device: str = "cpu", train_loss_sample: int = 50_000, on_epoch=None,
              verbose: bool = True, label: str = "model"):
    """Train `model` in place. Returns (history, best_epoch).

    history: list of dicts (epoch, bpr_loss_batches, train_loss, val_loss, gap, <val metric>).
    on_epoch(epoch, model, record): optional callback after every epoch (used for checkpoints).
    """
    tc = cfg_models["training"]
    es = tc["early_stopping"]
    metric, k = _parse_metric(es["metric"])
    max_epochs = max_epochs or tc["max_epochs"]

    train_u, train_i = np.asarray(train_u), np.asarray(train_i)
    val_u, val_i = np.asarray(val_u), np.asarray(val_i)

    sampler = BprSampler(train_u, train_i, n_items, rng)
    sel = rng.choice(len(train_u), size=min(train_loss_sample, len(train_u)), replace=False)
    train_triples = make_fixed_triples(sampler, train_u[sel], train_i[sel], device)
    val_triples = make_fixed_triples(sampler, val_u, val_i, device)

    optimiser = torch.optim.Adam(model.parameters(), lr=tc["learning_rate"])
    history, best_value, best_epoch, best_state, wait = [], -np.inf, 0, None, 0

    for epoch in range(1, max_epochs + 1):
        batch_loss = train_epoch(model, sampler, optimiser, tc["batch_size"], l2_lambda, device)
        train_loss = eval_bpr_loss(model, train_triples)
        val_loss = eval_bpr_loss(model, val_triples)
        value = evaluate_ranking(model, val_u, val_i, exclude_pairs=[(train_u, train_i)],
                                 k_list=(k,), device=device)[metric]
        rec = {"epoch": epoch, "bpr_loss_batches": batch_loss, "train_loss": train_loss,
               "val_loss": val_loss, "gap": val_loss - train_loss, metric: value}
        history.append(rec)

        if value > best_value:
            best_value, best_epoch, wait = value, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        if on_epoch is not None:
            on_epoch(epoch, model, rec)
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"  [{label}] epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                  f"{metric} {value:.4f} | best {best_value:.4f} @ {best_epoch}")
        if early_stopping and wait >= es["patience"]:
            break

    if early_stopping and es.get("restore_best", True) and best_state is not None:
        model.load_state_dict(best_state)
    if verbose:
        stopped = "early stop" if len(history) < max_epochs else "max epochs reached"
        print(f"  [{label}] done: {len(history)} epochs ({stopped}), best epoch {best_epoch}, "
              f"best {metric} {best_value:.4f}")
    return history, best_epoch