import numpy as np
import pandas as pd

from animerec.data import Encoded, assign_splits, filter_core, parse_list, sample_users


def test_parse_list_handles_strings_and_junk():
    assert parse_list("['Action', 'Drama']") == ["Action", "Drama"]
    assert parse_list(float("nan")) == []
    assert parse_list("[broken") == []


def test_sample_users_keeps_whole_histories_and_is_seeded():
    users = np.repeat(np.arange(1, 1001), 5)
    arr = np.column_stack([users, np.tile(np.arange(5), 1000), np.full(5000, 7)]).astype(np.int32)
    a = sample_users(arr, 0.2, seed=3, chunk=777)
    b = sample_users(arr, 0.2, seed=3, chunk=5000)
    pd.testing.assert_frame_equal(a, b)
    assert (a.groupby("user").size() == 5).all()
    assert 120 < a["user"].nunique() < 280


def test_filter_core_meets_both_thresholds(toy_ratings):
    extra = pd.DataFrame({"user": [999, 999], "anime_id": [555, 100], "rating": [9, 9]})
    df = filter_core(pd.concat([toy_ratings, extra]), min_user=3, min_item=5)
    assert df.groupby("user").size().min() >= 3
    assert df.groupby("anime_id").size().min() >= 5
    assert 555 not in set(df["anime_id"])


def test_splits_hide_cold_titles_and_respect_fractions(toy_ratings):
    big = pd.concat([toy_ratings.assign(anime_id=toy_ratings["anime_id"] + 100 * k) for k in range(10)])
    df = assign_splits(big, cold_fraction=0.1, seed=0)
    cold = set(df.loc[df["split"] == "cold", "anime_id"])
    assert cold
    assert not cold & set(df.loc[df["split"] != "cold", "anime_id"])
    warm = df[df["split"] != "cold"]["split"].value_counts(normalize=True)
    assert abs(warm["train"] - 0.7) < 0.05 and abs(warm["test"] - 0.2) < 0.05


def test_splits_are_reproducible(toy_ratings):
    a = assign_splits(toy_ratings, seed=5)
    b = assign_splits(toy_ratings, seed=5)
    assert (a["split"] == b["split"]).all()


def test_encoded_matrix_filters_splits_and_likes(toy_ratings):
    df = assign_splits(toy_ratings, cold_fraction=0.0, seed=0)
    enc = Encoded.build(df)
    X = enc.matrix(["train"])
    assert X.nnz == (df["split"] == "train").sum()
    liked = enc.matrix(["test"], liked_only=True)
    assert liked.nnz == ((df["split"] == "test") & (df["rating"] >= 8)).sum()
    R = enc.matrix(["train"], values="rating")
    assert R.data.min() >= 1
