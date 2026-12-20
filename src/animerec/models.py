"""Candidate generators.

Every model takes a user-by-item interaction matrix and returns one score per
item. Items the user already has are masked by `recommend`, not by the models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .metrics import top_k


def gram(X: sp.csr_matrix) -> np.ndarray:
    """Dense item-item co-occurrence counts."""
    return (X.T @ X).toarray().astype(np.float64)


class Popularity:
    name = "popularity"

    def fit(self, X: sp.csr_matrix):
        self.pop_ = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        return np.broadcast_to(self.pop_, (X.shape[0], self.pop_.size)).copy()


class ItemKNN:
    """Cosine item-item neighbours, keeping the k most similar per item."""

    name = "item_knn"

    def __init__(self, k: int = 100, shrink: float = 10.0):
        self.k, self.shrink = k, shrink

    def fit(self, X: sp.csr_matrix, G: np.ndarray | None = None):
        G = gram(X) if G is None else G
        d = np.sqrt(np.diag(G))
        S = G / (np.outer(d, d) + self.shrink)
        np.fill_diagonal(S, 0.0)
        k = min(self.k, S.shape[0] - 1)
        drop = np.argpartition(-S, k, axis=0)[k:]          # everything but the top k per column
        np.put_along_axis(S, drop, 0.0, axis=0)
        self.S_ = sp.csr_matrix(S.astype(np.float32))
        return self

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        return np.asarray((X @ self.S_).todense())


class EASE:
    """Embarrassingly Shallow Autoencoder (Steck, 2019).

    A closed-form linear item-item model: B = argmin ||X - XB||^2 + lam ||B||^2
    with diag(B) = 0. One matrix inverse, no training loop, and on dense
    implicit data it is usually stronger than matrix factorisation.
    """

    name = "ease"

    def __init__(self, lam: float = 500.0):
        self.lam = lam

    def fit(self, X: sp.csr_matrix, G: np.ndarray | None = None):
        G = gram(X) if G is None else G.copy()
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = P / (-np.diag(P))
        np.fill_diagonal(B, 0.0)
        self.B_ = B.astype(np.float32)
        return self

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        return np.asarray(X @ self.B_)


def _identity(tokens):
    return tokens


def item_tokens(items: pd.DataFrame) -> list[list[str]]:
    """Content tokens per item: genres, detailed tags, type and decade."""
    out = []
    for row in items.itertuples(index=False):
        toks = [f"g:{g.lower()}" for g in row.genres] + [f"t:{t.lower()}" for t in row.tags]
        toks.append(f"type:{str(row.type).lower()}")
        if pd.notna(row.year):
            toks.append(f"decade:{int(row.year) // 10 * 10}")
        out.append(toks)
    return out


class ContentModel:
    """TF-IDF over genres and tags. Needs no ratings for the item itself.

    The user profile is the mean vector of the items they liked; an item scores
    by cosine similarity to that profile. This is what covers new titles.
    """

    name = "content"

    def fit(self, items: pd.DataFrame):
        vec = TfidfVectorizer(analyzer=_identity, min_df=2, sublinear_tf=True)
        self.F_ = normalize(vec.fit_transform(item_tokens(items)).astype(np.float32))
        self.vocab_ = vec.get_feature_names_out()
        return self

    def profile(self, X: sp.csr_matrix) -> sp.csr_matrix:
        return normalize(X @ self.F_)

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        return np.asarray((self.profile(X) @ self.F_.T).todense())


def recommend(model, X: sp.csr_matrix, k: int, batch: int = 2000,
              exclude: sp.csr_matrix | None = None, allowed: np.ndarray | None = None) -> np.ndarray:
    """Top-k item indices per user, never returning items in `exclude` (default X)."""
    exclude = X if exclude is None else exclude
    out = []
    for start in range(0, X.shape[0], batch):
        s = model.score(X[start:start + batch]).astype(np.float32)
        ex = exclude[start:start + batch].tocoo()
        s[ex.row, ex.col] = -np.inf
        if allowed is not None:
            s[:, ~allowed] = -np.inf
        out.append(top_k(s, k))
    return np.vstack(out)
