import numpy as np
import pandas as pd

from animerec.data import Encoded, assign_splits
from animerec.models import EASE, ContentModel, ItemKNN
from animerec.rerank import FEATURES, FeatureBuilder, Reranker, add_labels


def setup(toy_ratings, toy_items):
    df = assign_splits(toy_ratings, cold_fraction=0.0, val=0.2, test=0.0, seed=0)
    enc = Encoded.build(df)
    items = toy_items.set_index("anime_id").loc[enc.items].reset_index()
    X, R = enc.matrix(["train"]), enc.matrix(["train"], values="rating")
    fb = FeatureBuilder(EASE(10).fit(X), ItemKNN(5).fit(X), ContentModel().fit(items), items, R)
    return enc, X, R, fb


def test_features_cover_unseen_candidates_only(toy_ratings, toy_items):
    enc, X, R, fb = setup(toy_ratings, toy_items)
    f = fb.build(X, R, n_ease=4, n_knn=2, batch=64)
    assert set(FEATURES) <= set(f.columns)
    assert not f[FEATURES].drop(columns=["year_gap"]).isna().any().any()
    seen = set(zip(*X.nonzero()))
    assert not seen & set(zip(f["row"], f["item"]))
    assert not f.duplicated(["row", "item"]).any()


def test_labels_mark_held_out_likes(toy_ratings, toy_items):
    enc, X, R, fb = setup(toy_ratings, toy_items)
    val = enc.matrix(["val"], liked_only=True)
    f = add_labels(fb.build(X, R, n_ease=9, n_knn=0), val)
    positives = set(zip(*val.nonzero()))
    labelled = set(zip(f.loc[f["label"] == 1, "row"], f.loc[f["label"] == 1, "item"]))
    assert labelled == positives & set(zip(f["row"], f["item"]))


def test_reranker_learns_a_simple_signal():
    rng = np.random.default_rng(0)
    rows = np.repeat(np.arange(400), 10)
    f = pd.DataFrame({c: rng.random(rows.size) for c in FEATURES})
    f["row"], f["item"] = rows, np.tile(np.arange(10), 400)
    f["label"] = (f["item_like_rate"] > 0.8).astype(int)
    model = Reranker(n_estimators=50, min_child_samples=5).fit(f[f.row < 300], f[f.row >= 300])
    top = model.rank(f[f.row >= 300].assign(row=lambda d: d.row - 300), 100, k=1)[:, 0]
    test = f[f.row >= 300].set_index(["row", "item"])["label"]
    hit = [test.get((r + 300, i), 0) for r, i in enumerate(top)]
    assert np.mean(hit) > 0.8
