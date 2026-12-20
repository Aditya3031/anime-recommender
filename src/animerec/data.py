"""Loading, sampling and splitting the rating data.

The source has no timestamps, so the split is a random hold-out inside each
user's history. On top of that, a set of "cold" items is removed from training
completely, to measure how well the content model handles titles nobody has
rated yet.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

LIKED = 8  # a rating of 8/10 or more counts as "liked"


def parse_list(value) -> list[str]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.startswith("["):
        return []
    try:
        return [str(v) for v in ast.literal_eval(value)]
    except (ValueError, SyntaxError):
        return []


def load_items(path) -> pd.DataFrame:
    items = pd.read_csv(path)
    items = items.rename(columns={"animeID": "anime_id"})
    items["genres"] = items["genres"].map(parse_list)
    items["tags"] = items["genres_detailed"].map(parse_list)
    items["alternative_title"] = items["alternative_title"].fillna("")
    items["sequel"] = items["sequel"].astype(str).str.lower().eq("true")
    keep = ["anime_id", "title", "alternative_title", "type", "year", "score",
            "episodes", "sequel", "mal_url", "image_url", "genres", "tags"]
    return items[keep]


def sample_users(ratings: np.ndarray, fraction: float, seed: int = 0,
                 chunk: int = 10_000_000) -> pd.DataFrame:
    """Keep every rating of a pseudo-random subset of users.

    Users are chosen by hashing the id, so the same users come out of a
    memory-mapped array without ever loading all 148M rows at once.
    """
    threshold = np.uint64(int(fraction * 2**32))
    salt = np.uint64(seed * 7919 + 1)
    parts = []
    for start in range(0, len(ratings), chunk):
        block = np.asarray(ratings[start:start + chunk])
        h = (block[:, 0].astype(np.uint64) * np.uint64(2654435761) + salt) % np.uint64(2**32)
        parts.append(block[h < threshold])
    rows = np.concatenate(parts)
    return pd.DataFrame({"user": rows[:, 0], "anime_id": rows[:, 1], "rating": rows[:, 2]})


def filter_core(df: pd.DataFrame, min_user: int, min_item: int, rounds: int = 3) -> pd.DataFrame:
    """Drop rare users and items until both thresholds hold (k-core style)."""
    for _ in range(rounds):
        item_counts = df["anime_id"].map(df["anime_id"].value_counts())
        df = df[item_counts >= min_item]
        user_counts = df["user"].map(df["user"].value_counts())
        df = df[user_counts >= min_user]
    return df.reset_index(drop=True)


def assign_splits(df: pd.DataFrame, cold_fraction: float = 0.03, val: float = 0.1,
                  test: float = 0.2, seed: int = 0) -> pd.DataFrame:
    """Add a `split` column: train / val / test inside each user, plus `cold`.

    Cold items are drawn from the middle of the popularity range (the head is
    never cold in practice, the tail is too thin to evaluate). Every rating of a
    cold item goes to the `cold` split, so no model sees them in training.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()

    counts = df["anime_id"].value_counts()
    middle = counts[(counts.rank(pct=True) > 0.2) & (counts.rank(pct=True) < 0.9)].index.to_numpy()
    n_cold = int(round(cold_fraction * counts.size))
    cold = set(rng.choice(middle, size=min(n_cold, middle.size), replace=False).tolist())

    key = pd.Series(rng.random(len(df)), index=df.index)
    pct = key.groupby(df["user"]).rank(pct=True)
    split = np.where(pct <= 1 - val - test, "train", np.where(pct <= 1 - test, "val", "test"))
    split = np.where(df["anime_id"].isin(cold), "cold", split)
    df["split"] = split
    return df


@dataclass
class Encoded:
    """Integer ids for users and items, shared by every model."""

    users: np.ndarray       # position -> original user id
    items: np.ndarray       # position -> original anime id
    df: pd.DataFrame        # interactions with `u` and `i` columns added

    @classmethod
    def build(cls, df: pd.DataFrame) -> Encoded:
        users = np.sort(df["user"].unique())
        items = np.sort(df["anime_id"].unique())
        df = df.copy()
        df["u"] = np.searchsorted(users, df["user"].to_numpy())
        df["i"] = np.searchsorted(items, df["anime_id"].to_numpy())
        return cls(users, items, df)

    @property
    def n_users(self) -> int:
        return len(self.users)

    @property
    def n_items(self) -> int:
        return len(self.items)

    def matrix(self, splits, liked_only: bool = False, values: str | None = None) -> sp.csr_matrix:
        part = self.df[self.df["split"].isin(splits)]
        if liked_only:
            part = part[part["rating"] >= LIKED]
        data = np.ones(len(part), dtype=np.float32) if values is None else part[values].to_numpy(np.float32)
        return sp.csr_matrix((data, (part["u"].to_numpy(), part["i"].to_numpy())),
                             shape=(self.n_users, self.n_items))
