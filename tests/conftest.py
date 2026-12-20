import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_items():
    """Two clear clusters: mecha titles 0-4 and romance titles 5-9."""
    rows = []
    for i in range(10):
        mecha = i < 5
        rows.append({
            "anime_id": 100 + i, "title": f"Title {i}", "alternative_title": "",
            "type": "TV" if i % 3 else "MOVIE", "year": 2000 + i, "score": 7.0 + i / 10,
            "episodes": 12 + i, "sequel": i == 4, "mal_url": "", "image_url": "",
            "genres": ["Sci-Fi", "Action"] if mecha else ["Romance", "Drama"],
            "tags": ["mecha", "robots", "space"] if mecha else ["love", "school", "slice of life"],
        })
    return pd.DataFrame(rows)


@pytest.fixture
def toy_ratings():
    """300 users who each watch mostly one cluster."""
    rng = np.random.default_rng(1)
    rows = []
    for u in range(300):
        cluster = np.arange(5) if u % 2 == 0 else np.arange(5, 10)
        other = np.setdiff1d(np.arange(10), cluster)
        picked = list(rng.choice(cluster, 4, replace=False)) + list(rng.choice(other, 1))
        for i in picked:
            rating = int(rng.integers(8, 11)) if i in cluster else int(rng.integers(3, 7))
            rows.append((u + 1, 100 + int(i), rating))
    return pd.DataFrame(rows, columns=["user", "anime_id", "rating"])
