"""Tune, train and evaluate every model; write artifacts/metrics.json.

Protocol (no timestamps in the source, so the hold-out is random per user):
  * each user's ratings are split 70 / 10 / 20 into train / val / test;
  * 3% of titles are "cold": all their ratings are hidden from training;
  * retrieval models are tuned on val, the re-ranker learns from val targets
    on one group of users, and everything is scored on test for a different
    group of users, after refitting retrieval on train + val.
A hit is a held-out title the user rated 8/10 or higher.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animerec import paths
from animerec.data import Encoded
from animerec.metrics import recall_at_k, summarize
from animerec.models import EASE, ContentModel, ItemKNN, Popularity, gram, recommend
from animerec.rerank import FeatureBuilder, Reranker, add_labels

SEED = 0
N_EVAL, N_RANK_TRAIN, N_RANK_VALID, N_TUNE = 20_000, 25_000, 5_000, 10_000  # disjoint groups


START = time.time()


def log(msg):
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


def main():
    df = pd.read_parquet(paths.INTERACTIONS)
    items = pd.read_parquet(paths.ITEMS)
    enc = Encoded.build(df)
    items = items.set_index("anime_id").loc[enc.items].reset_index()
    cold = np.zeros(enc.n_items, dtype=bool)
    cold[enc.df.loc[enc.df["split"] == "cold", "i"].unique()] = True
    warm = ~cold
    log(f"{enc.n_users:,} users, {enc.n_items:,} titles ({cold.sum()} cold), {len(df):,} ratings")

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(enc.n_users)
    eval_u = perm[:N_EVAL]
    rank_u = perm[N_EVAL:N_EVAL + N_RANK_TRAIN]
    rank_valid_u = perm[N_EVAL + N_RANK_TRAIN:N_EVAL + N_RANK_TRAIN + N_RANK_VALID]
    tune_u = perm[-N_TUNE:]

    X_tr = enc.matrix(["train"])
    X_trval = enc.matrix(["train", "val"])
    R_tr = enc.matrix(["train"], values="rating")
    R_trval = enc.matrix(["train", "val"], values="rating")
    val_liked = enc.matrix(["val"], liked_only=True)
    test_liked = enc.matrix(["test"], liked_only=True)
    cold_liked = enc.matrix(["cold"], liked_only=True)

    # ---- tune retrieval on val ------------------------------------------------
    G_tr = gram(X_tr)
    tuning = {"ease": {}, "item_knn": {}}
    has_val = np.diff(val_liked[tune_u].indptr) > 0

    def val_recall(model):
        recs = recommend(model, X_tr[tune_u], 20, allowed=warm)
        return float(recall_at_k(recs[has_val], val_liked[tune_u][has_val], 20).mean())

    for lam in (100, 300, 1000, 3000):
        tuning["ease"][lam] = val_recall(EASE(lam).fit(X_tr, G_tr))
        log(f"EASE lam={lam}: val recall@20 {tuning['ease'][lam]:.4f}")
    for k in (50, 200, 800):
        tuning["item_knn"][k] = val_recall(ItemKNN(k).fit(X_tr, G_tr))
        log(f"ItemKNN k={k}: val recall@20 {tuning['item_knn'][k]:.4f}")
    lam = max(tuning["ease"], key=tuning["ease"].get)
    knn_k = max(tuning["item_knn"], key=tuning["item_knn"].get)

    content = ContentModel().fit(items)

    # ---- re-ranker: features from train-only models, labels from val ----------
    ease_tr, knn_tr = EASE(lam).fit(X_tr, G_tr), ItemKNN(knn_k).fit(X_tr, G_tr)
    del G_tr
    L_tr = enc.matrix(["train"], liked_only=True)
    ease_liked_tr = EASE(lam).fit(L_tr)
    fb = FeatureBuilder(ease_tr, knn_tr, content, items, R_tr, ease_liked_tr)
    f_train = add_labels(fb.build(X_tr[rank_u], R_tr[rank_u], allowed=warm), val_liked[rank_u])
    f_valid = add_labels(fb.build(X_tr[rank_valid_u], R_tr[rank_valid_u], allowed=warm), val_liked[rank_valid_u])
    log(f"re-ranker rows: {len(f_train):,} train, {len(f_valid):,} valid")
    ranker = Reranker().fit(f_train, f_valid)
    log(f"re-ranker: {ranker.model.best_iteration_} trees")
    del f_train, f_valid

    # ---- final evaluation on test ---------------------------------------------
    G = gram(X_trval)
    pop = Popularity().fit(X_trval)
    ease = EASE(lam).fit(X_trval, G)
    knn = ItemKNN(knn_k).fit(X_trval, G)
    del G
    Xe, Re, te = X_trval[eval_u], R_trval[eval_u], test_liked[eval_u]

    results = {}
    for name, model in [("popularity", pop), ("content", content), ("item_knn", knn), ("ease", ease)]:
        recs = recommend(model, Xe, 100, allowed=warm)
        results[name] = summarize(recs, te, int(warm.sum()))
        log(f"{name:12s} recall@20 {results[name]['recall@20']:.4f}  ndcg@20 {results[name]['ndcg@20']:.4f}")

    ease_liked = EASE(lam).fit(enc.matrix(["train", "val"], liked_only=True))
    recs = recommend(ease_liked, (Re >= 8).astype(np.float32), 100, exclude=Xe, allowed=warm)
    results["ease_liked"] = summarize(recs, te, int(warm.sum()))
    r = results["ease_liked"]
    log(f"ease_liked   recall@20 {r['recall@20']:.4f}  ndcg@20 {r['ndcg@20']:.4f}")
    fb_final = FeatureBuilder(ease, knn, content, items, R_trval, ease_liked)
    f_eval = fb_final.build(Xe, Re, allowed=warm)
    f_eval = add_labels(f_eval, te)
    pool = f_eval.groupby("row")["label"].sum().reindex(range(len(eval_u)), fill_value=0).to_numpy()
    n_t = np.diff(te.indptr)
    cand_recall = float((pool[n_t > 0] / n_t[n_t > 0]).mean())
    recs = ranker.rank(f_eval, len(eval_u), k=100)
    results["two_stage"] = summarize(recs, te, int(warm.sum()))
    results["two_stage"]["candidate_recall"] = cand_recall
    log(f"two-stage    recall@20 {results['two_stage']['recall@20']:.4f}  ndcg@20 "
        f"{results['two_stage']['ndcg@20']:.4f}  (candidate recall {cand_recall:.3f})")

    # by how many titles the user has rated (input side)
    n_in = np.diff(Xe.indptr)
    buckets = pd.qcut(n_in, 4, labels=["light", "medium", "heavy", "very heavy"])
    has = n_t > 0
    ease_recs = recommend(ease, Xe, 20, allowed=warm)
    by_activity = {}
    for b in buckets.categories:
        m = (np.asarray(buckets) == b) & has
        by_activity[b] = {
            "users": int(m.sum()),
            "median_rated": int(np.median(n_in[m])),
            "ease": float(recall_at_k(ease_recs[m], te[m], 20).mean()),
            "two_stage": float(recall_at_k(recs[m], te[m], 20).mean()),
        }

    # ---- cold start: rank only the hidden titles --------------------------------
    ce = cold_liked[eval_u]
    rand = np.random.default_rng(SEED).random((len(eval_u), enc.n_items)).astype(np.float32)

    class Random:
        def score(self, X):
            return rand[: X.shape[0]]

    cold_results = {}
    for name, model in [("random", Random()), ("content", content)]:
        r = recommend(model, Xe, 20, allowed=cold, batch=len(eval_u))
        cold_results[name] = summarize(r, ce, int(cold.sum()), ks=(10, 20))
        log(f"cold {name:8s} recall@10 {cold_results[name]['recall@10']:.4f}")

    out = {
        "data": {"users": enc.n_users, "titles": enc.n_items, "cold_titles": int(cold.sum()),
                 "ratings": len(df), "eval_users": len(eval_u), "liked_threshold": 8},
        "tuning": {"ease_lambda": tuning["ease"], "item_knn_k": tuning["item_knn"],
                   "chosen": {"ease_lambda": lam, "item_knn_k": knn_k}},
        "test": results,
        "by_activity": by_activity,
        "cold_start": cold_results,
        "reranker": {"trees": int(ranker.model.best_iteration_),
                     "importance": ranker.importance().round(4).to_dict()},
    }
    paths.ARTIFACTS.mkdir(exist_ok=True)
    (paths.ARTIFACTS / "metrics.json").write_text(json.dumps(out, indent=2))
    log("wrote artifacts/metrics.json")


if __name__ == "__main__":
    main()
