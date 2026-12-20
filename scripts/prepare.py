"""Sample users from the full 148M-rating file and write the working dataset.

    python scripts/prepare.py --fraction 0.06
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animerec import paths
from animerec.data import assign_splits, filter_core, load_items, sample_users


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, default=0.06, help="share of users to keep")
    ap.add_argument("--min-user", type=int, default=20)
    ap.add_argument("--min-item", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ratings = np.load(paths.RATINGS_NPY, mmap_mode="r")
    print(f"source: {len(ratings):,} ratings")
    df = sample_users(ratings, args.fraction, args.seed)
    print(f"sampled: {df['user'].nunique():,} users, {len(df):,} ratings")
    df = df[df["rating"] > 0]
    df = filter_core(df, args.min_user, args.min_item)
    df = assign_splits(df, seed=args.seed)
    print(f"after filtering: {df['user'].nunique():,} users, {df['anime_id'].nunique():,} titles, "
          f"{len(df):,} ratings")
    print(df["split"].value_counts().to_string())

    items = load_items(paths.ANIMES_CSV)
    items = items[items["anime_id"].isin(df["anime_id"].unique())]
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(paths.INTERACTIONS, index=False)
    items.to_parquet(paths.ITEMS, index=False)


if __name__ == "__main__":
    main()
