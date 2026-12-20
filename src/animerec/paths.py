from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
DOCS = ROOT / "docs"

ANIMES_CSV = RAW / "animes.csv"
RATINGS_NPY = RAW / "ratings.npy"
INTERACTIONS = PROCESSED / "interactions.parquet"
ITEMS = PROCESSED / "items.parquet"
