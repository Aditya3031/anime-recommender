import numpy as np
import scipy.sparse as sp

from animerec.data import Encoded
from animerec.models import EASE, ContentModel, ItemKNN, Popularity, recommend


def matrix(toy_ratings):
    enc = Encoded.build(toy_ratings.assign(split="train"))
    return enc, enc.matrix(["train"])


def test_ease_has_zero_diagonal_and_finds_the_cluster(toy_ratings):
    _, X = matrix(toy_ratings)
    m = EASE(lam=10).fit(X)
    assert np.allclose(np.diag(m.B_), 0)
    user = sp.csr_matrix(([1.0, 1.0], ([0, 0], [0, 1])), shape=(1, 10))   # two mecha titles
    recs = recommend(m, user, 3)[0]
    assert set(recs) <= {2, 3, 4}


def test_recommend_never_returns_seen_or_disallowed(toy_ratings):
    _, X = matrix(toy_ratings)
    allowed = np.ones(10, dtype=bool)
    allowed[2] = False
    recs = recommend(EASE(10).fit(X), X, 4, allowed=allowed, batch=37)
    for u in range(X.shape[0]):
        assert not set(recs[u]) & set(X[u].indices)
        assert 2 not in recs[u]


def test_item_knn_keeps_k_neighbours(toy_ratings):
    _, X = matrix(toy_ratings)
    m = ItemKNN(k=3).fit(X)
    assert (np.diff(m.S_.tocsc().indptr) <= 3).all()
    assert m.S_.diagonal().sum() == 0


def test_popularity_ranks_by_count(toy_ratings):
    _, X = matrix(toy_ratings)
    m = Popularity().fit(X)
    counts = np.asarray(X.sum(axis=0)).ravel()
    assert recommend(m, sp.csr_matrix((1, 10)), 1)[0, 0] == counts.argmax()


def test_content_model_needs_no_ratings(toy_items):
    m = ContentModel().fit(toy_items)
    user = sp.csr_matrix(([1.0], ([0], [6])), shape=(1, 10))              # one romance title
    recs = recommend(m, user, 4)[0]
    assert set(recs) == {5, 7, 8, 9}
