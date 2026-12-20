"""Top-K ranking metrics."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def hits(recs: np.ndarray, targets: sp.csr_matrix) -> np.ndarray:
    """Boolean matrix: recs[u, r] is one of user u's target items."""
    out = np.zeros(recs.shape, dtype=bool)
    for row in range(recs.shape[0]):
        lo, hi = targets.indptr[row], targets.indptr[row + 1]
        if hi > lo:
            out[row] = np.isin(recs[row], targets.indices[lo:hi])
    return out


def recall_at_k(recs: np.ndarray, targets: sp.csr_matrix, k: int) -> np.ndarray:
    """Hits in the top k divided by min(k, number of targets), per user."""
    h = hits(recs[:, :k], targets).sum(axis=1)
    n = np.diff(targets.indptr)
    return h / np.maximum(np.minimum(n, k), 1)


def ndcg_at_k(recs: np.ndarray, targets: sp.csr_matrix, k: int) -> np.ndarray:
    h = hits(recs[:, :k], targets)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (h * discounts[: h.shape[1]]).sum(axis=1)
    n = np.minimum(np.diff(targets.indptr), k)
    ideal = np.cumsum(discounts)[np.maximum(n, 1) - 1]
    return np.where(n > 0, dcg / ideal, 0.0)


def summarize(recs: np.ndarray, targets: sp.csr_matrix, n_items: int,
              ks=(10, 20, 100)) -> dict[str, float]:
    """Mean metrics over users that have at least one target."""
    has = np.diff(targets.indptr) > 0
    recs, targets = recs[has], targets[has]
    out = {"users": int(has.sum())}
    for k in ks:
        if k > recs.shape[1]:
            continue
        out[f"recall@{k}"] = float(recall_at_k(recs, targets, k).mean())
        out[f"ndcg@{k}"] = float(ndcg_at_k(recs, targets, k).mean())
    out["coverage@20"] = float(np.unique(recs[:, :20]).size / n_items)
    return out
