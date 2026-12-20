import numpy as np
import pytest
import scipy.sparse as sp

from animerec.metrics import ndcg_at_k, recall_at_k, summarize, top_k


def targets(rows, n_items=10):
    data = [(r, i) for r, items in enumerate(rows) for i in items]
    r, c = zip(*data) if data else ((), ())
    return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), n_items))


def test_top_k_orders_best_first():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert top_k(s, 3).tolist() == [[1, 3, 2]]


def test_recall_divides_by_min_of_k_and_targets():
    recs = np.array([[1, 2, 3], [4, 5, 6]])
    t = targets([[1, 9], [0, 7, 8, 9]])
    np.testing.assert_allclose(recall_at_k(recs, t, 3), [0.5, 0.0])
    # five targets but only 2 slots: two hits is a perfect score
    t2 = targets([[1, 2, 5, 6, 7]])
    assert recall_at_k(np.array([[1, 2]]), t2, 2)[0] == 1.0


def test_ndcg_rewards_early_hits():
    t = targets([[3]])
    first = ndcg_at_k(np.array([[3, 1, 2]]), t, 3)[0]
    last = ndcg_at_k(np.array([[1, 2, 3]]), t, 3)[0]
    assert first == pytest.approx(1.0)
    assert last == pytest.approx(1 / np.log2(4))


def test_summarize_skips_users_without_targets():
    recs = np.tile(np.arange(20), (2, 1))
    t = targets([[0], []], n_items=20)
    out = summarize(recs, t, n_items=20, ks=(10, 20))
    assert out["users"] == 1
    assert out["recall@10"] == 1.0
