"""Second stage: score retrieval candidates with a LightGBM LambdaRank model.

Stage one (EASE + item-KNN) proposes ~130 titles per user from 8k+. Stage two
looks at each (user, title) pair with features no single retrieval model can
use on its own: how the user rates things, how the title is rated, how old it
is compared with what the user watches, and how well its tags match.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import LIKED
from .metrics import top_k

TYPE_CODES = {"TV": 0, "MOVIE": 1, "OVA": 2, "ONA": 3, "SPECIAL": 4, "TV_SPECIAL": 5,
              "MUSIC": 6, "CM": 7, "PV": 8}

FEATURES = [
    "ease", "ease_rank", "ease_rel", "ease_liked", "ease_liked_rank", "knn", "knn_rank", "content", "content_rank",
    "pop_log", "item_mean", "item_like_rate", "mal_score", "year", "episodes_log",
    "type", "sequel", "user_n_log", "user_mean", "user_like_rate", "year_gap",
]


class FeatureBuilder:
    def __init__(self, ease, knn, content, items: pd.DataFrame, R_train: sp.csr_matrix, ease_liked=None):
        """`items` is aligned with the encoded item index; `R_train` holds ratings.

        `ease_liked` is an EASE model fitted on liked ratings only: it answers
        "will they love it" where the main EASE answers "will they watch it".
        """
        self.ease, self.knn, self.content, self.ease_liked = ease, knn, content, ease_liked
        counts = np.diff(R_train.tocsc().indptr).astype(np.float32)
        sums = np.asarray(R_train.sum(axis=0)).ravel()
        likes = np.asarray((R_train >= LIKED).sum(axis=0)).ravel()
        prior = 20.0                                         # shrink rare titles toward the global mean
        g_mean = R_train.data.mean()
        g_like = (R_train.data >= LIKED).mean()
        self.item = pd.DataFrame({
            "pop_log": np.log1p(counts),
            "item_mean": (sums + prior * g_mean) / (counts + prior),
            "item_like_rate": (likes + prior * g_like) / (counts + prior),
            "mal_score": items["score"].to_numpy(np.float32),
            "year": items["year"].to_numpy(np.float32),
            "episodes_log": np.log1p(items["episodes"].to_numpy(np.float32)),
            "type": items["type"].map(TYPE_CODES).fillna(-1).to_numpy(np.float32),
            "sequel": items["sequel"].to_numpy(np.float32),
        })
        self.year = np.nan_to_num(self.item["year"].to_numpy(), nan=np.nanmedian(self.item["year"]))

    def candidates(self, X: sp.csr_matrix, R: sp.csr_matrix, n_ease: int, n_knn: int, n_liked: int,
                   allowed=None):
        """Scores from every stage-one model, plus the union of their top lists."""
        liked_in = (R >= LIKED).astype(np.float32)
        e, k, c = self.ease.score(X), self.knn.score(X), self.content.score(X)
        el = self.ease_liked.score(liked_in) if self.ease_liked is not None else np.zeros_like(e)
        for s in (e, k, c, el):
            s[X.nonzero()] = -np.inf
            if allowed is not None:
                s[:, ~allowed] = -np.inf
        parts = [top_k(e, n_ease), top_k(k, n_knn)]
        if self.ease_liked is not None and n_liked:
            parts.append(top_k(el, n_liked))
        return e, k, c, el, np.hstack(parts)

    def build(self, X: sp.csr_matrix, R: sp.csr_matrix, n_ease: int = 100, n_knn: int = 50,
              n_liked: int = 50, batch: int = 2000, allowed=None) -> pd.DataFrame:
        """One row per (user row, candidate item). `R` has ratings for the same rows as X."""
        frames = []
        for start in range(0, X.shape[0], batch):
            Xb, Rb = X[start:start + batch], R[start:start + batch]
            e, k, c, el, cand = self.candidates(Xb, Rb, n_ease, n_knn, n_liked, allowed)
            rows, items = [], []
            for r in range(cand.shape[0]):
                uniq = np.unique(cand[r])
                rows.append(np.full(uniq.size, r))
                items.append(uniq)
            rows, items = np.concatenate(rows), np.concatenate(items)
            f = pd.DataFrame({"row": rows + start, "item": items, "ease": e[rows, items],
                              "ease_liked": el[rows, items], "knn": k[rows, items], "content": c[rows, items]})
            f["ease_rel"] = f["ease"] / f.groupby("row")["ease"].transform("max").clip(lower=1e-6)
            for col in ("ease", "ease_liked", "knn", "content"):
                f[f"{col}_rank"] = f.groupby("row")[col].rank(ascending=False, method="first")

            n = np.diff(Rb.indptr).astype(np.float32)
            sums = np.asarray(Rb.sum(axis=1)).ravel()
            liked = np.asarray((Rb >= LIKED).sum(axis=1)).ravel()
            mean_year = (Xb @ self.year) / np.maximum(n, 1)
            f["user_n_log"] = np.log1p(n)[rows]
            f["user_mean"] = (sums / np.maximum(n, 1))[rows]
            f["user_like_rate"] = (liked / np.maximum(n, 1))[rows]
            f = f.join(self.item, on="item")
            f["year_gap"] = f["year"] - mean_year[rows]
            frames.append(f)
        return pd.concat(frames, ignore_index=True)


def add_labels(f: pd.DataFrame, targets: sp.csr_matrix) -> pd.DataFrame:
    """label = 1 when the candidate is one of the user's held-out liked items."""
    t = targets.tocoo()
    pos = pd.DataFrame({"row": t.row, "item": t.col, "label": 1})
    f = f.merge(pos, on=["row", "item"], how="left")
    f["label"] = f["label"].fillna(0).astype(np.int8)
    return f


class Reranker:
    def __init__(self, **params):
        defaults = dict(objective="lambdarank", n_estimators=600, learning_rate=0.05,
                        num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.8, lambdarank_truncation_level=30, verbose=-1)
        defaults.update(params)
        self.model = lgb.LGBMRanker(**defaults)

    @staticmethod
    def _groups(f: pd.DataFrame) -> np.ndarray:
        return f.groupby("row", sort=False).size().to_numpy()

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame):
        def keep(f):
            # users with no positive candidate carry no ranking signal
            return f[f.groupby("row")["label"].transform("max") > 0].sort_values("row", kind="stable")

        train, valid = keep(train), keep(valid)
        self.model.fit(train[FEATURES], train["label"], group=self._groups(train),
                       eval_X=(valid[FEATURES],), eval_y=(valid["label"],), eval_group=[self._groups(valid)],
                       eval_at=[20], callbacks=[lgb.early_stopping(50, verbose=False)])
        return self

    def rank(self, f: pd.DataFrame, n_rows: int, k: int = 100) -> np.ndarray:
        """Top-k items per user row, as an (n_rows, k) array padded with -1."""
        f = f.assign(pred=self.model.predict(f[FEATURES]))
        f = f.sort_values(["row", "pred"], ascending=[True, False], kind="stable")
        f["pos"] = f.groupby("row").cumcount()
        f = f[f["pos"] < k]
        out = np.full((n_rows, k), -1, dtype=np.int64)
        out[f["row"].to_numpy(), f["pos"].to_numpy()] = f["item"].to_numpy()
        return out

    def importance(self) -> pd.Series:
        gain = self.model.booster_.feature_importance("gain")
        return pd.Series(gain / gain.sum(), index=FEATURES).sort_values(ascending=False)
