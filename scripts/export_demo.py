"""Export a compact EASE model for the in-browser demo (docs/model.json).

EASE scores a user as  score = x @ B,  where x marks the titles they picked.
That is a sum of rows of B, so the browser only needs, for each title, its
strongest neighbours in B. We keep the most rated titles and their top
neighbours, fitted on every rating in the working sample.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animerec import paths
from animerec.data import Encoded
from animerec.models import EASE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles", type=int, default=4000)
    ap.add_argument("--neighbours", type=int, default=40)
    ap.add_argument("--lam", type=float, default=None, help="default: the value chosen in train.py")
    args = ap.parse_args()

    lam = args.lam
    if lam is None:
        lam = json.loads((paths.ARTIFACTS / "metrics.json").read_text())["tuning"]["chosen"]["ease_lambda"]

    df = pd.read_parquet(paths.INTERACTIONS)
    top = df["anime_id"].value_counts().index[: args.titles]
    df = df[df["anime_id"].isin(top)]
    enc = Encoded.build(df)
    X = enc.matrix(df["split"].unique())
    B = EASE(lam).fit(X).B_
    pop = np.asarray(X.sum(axis=0)).ravel()

    items = pd.read_parquet(paths.ITEMS).set_index("anime_id").loc[enc.items]
    order = np.argsort(-pop)                       # list titles most-rated first
    new_index = np.empty_like(order)
    new_index[order] = np.arange(order.size)

    titles, neighbours = [], []
    for i in order:
        row = items.iloc[i]
        nb = np.argsort(-B[i])[: args.neighbours]
        nb = nb[B[i, nb] > 0]
        titles.append({
            "t": row["title"], "a": row["alternative_title"], "y": None if pd.isna(row["year"]) else int(row["year"]),
            "k": row["type"], "img": row["image_url"], "url": row["mal_url"],
            "g": list(row["genres"])[:4], "n": int(pop[i]), "s": bool(row["sequel"]),
        })
        neighbours.append([[int(new_index[j]), round(float(B[i, j]), 4)] for j in nb])

    out = {"lambda": lam, "users": int(enc.n_users), "titles": titles, "neighbours": neighbours}
    target = paths.DOCS / "model.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB, {len(titles)} titles)")


if __name__ == "__main__":
    main()
