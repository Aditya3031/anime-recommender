# Anime Recommender

[![CI](https://github.com/Aditya3031/anime-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/Aditya3031/anime-recommender/actions/workflows/ci.yml)

A two-stage recommender trained on 8.3 million anime ratings, built the way production systems at e-commerce and content companies are built: fast candidate retrieval first, then a learned ranking model on top. It also covers the cold-start case of brand-new titles that nobody has rated yet.

**Live demo: https://aditya3031.github.io/anime-recommender/** — pick a few titles you like and get recommendations. It runs entirely in your browser.

[![Live demo](docs/img/demo.jpg)](https://aditya3031.github.io/anime-recommender/)

| Test set: 20,000 users, held-out titles rated 8+ | Recall@20 | NDCG@20 | Recall@10 | Catalog coverage |
|---|---|---|---|---|
| Most popular | 0.232 | 0.207 | 0.194 | 1.6% |
| Content model (genres and tags) | 0.163 | 0.150 | 0.133 | 47.6% |
| Item-KNN (cosine) | 0.381 | 0.353 | 0.335 | 47.1% |
| EASE | 0.534 | 0.505 | 0.488 | 50.0% |
| EASE on liked titles only | 0.544 | 0.531 | 0.511 | 40.0% |
| **Two-stage: retrieval + LightGBM LambdaRank** | **0.570** | **0.550** | **0.534** | **52.9%** |

Re-ranking improves on the best single model (EASE) by **+6.7% recall@20 and +9.0% NDCG@20**, and it recommends from a wider part of the catalog. For titles with no ratings at all, the content model finds **36% of the liked titles in its top 10, against 5% by chance**.

![Model comparison](docs/img/models.png)

## The problem

A user has rated some titles. Which 20 should we show them next?

A good answer must:

- rank titles they will **love**, not just titles they will click: a hit is a held-out title the user rated **8/10 or higher**;
- be fast enough to score thousands of titles per user;
- work for **new titles** that have no ratings yet (cold start);
- go beyond the same 50 hits for everyone (catalog coverage).

## Data

[User Animelist Dataset](https://huggingface.co/datasets/mramazan/User-Animelist-Dataset) (CC BY 4.0): 148M ratings from 1.77M MyAnimeList users, with metadata for 20k titles (type, year, episodes, genres and about 70 detailed tags per title).

`scripts/prepare.py` samples users by hashing their id. This reads the 1.8 GB file through a memory map without loading it all. It then keeps users with 20+ ratings and titles with 50+ ratings:

| | |
|---|---|
| Users | 63,422 |
| Titles | 7,035 (211 of them held out as "cold") |
| Ratings | 8.3M (median 72 per user) |

## Evaluation protocol

The data has no timestamps, so each user's ratings are split at random:

- **70% train / 10% validation / 20% test**, inside every user;
- **3% of titles are cold**: chosen from the middle of the popularity range, with every one of their ratings removed from training;
- users are divided into **disjoint groups**: 10k for tuning retrieval, 25k + 5k for training and early-stopping the re-ranker, and 20k for the final test;
- retrieval is tuned on validation, then refitted on train + validation before scoring the test set.

## How it works

```
                 ┌─ EASE (top 100) ───────────┐
user history ───>├─ Item-KNN (top 50) ────────┼─> ~170 candidates ─> LightGBM LambdaRank ─> top 20
                 └─ EASE on liked (top 50) ───┘        21 features
```

**Stage 1: retrieval** (`src/animerec/models.py`)

- **EASE** ([Steck, 2019](https://arxiv.org/abs/1905.03375)) is a linear item-to-item model with a closed-form solution: one 7k × 7k matrix inverse, no training loop. On dense data like this it beats Item-KNN by 40%.
- **EASE on liked titles** is the same model fitted only on 8+ ratings. Plain EASE answers "what will they watch"; this one answers "what will they love". It is the strongest re-ranking feature.
- **Item-KNN** (cosine, top 50 neighbours) is a simpler, more diverse source of candidates.
- **Content model**: TF-IDF over genres, detailed tags, type and decade. It needs no ratings for the title itself, so it is what handles cold start.
- Hyperparameters were tuned on validation: EASE λ ∈ {100, 300, 1000, 3000} gave λ = 300, and KNN k ∈ {50, 200, 800} gave k = 50.

Stage-one candidates contain **79% of the test titles each user liked**. That sets the ceiling for stage two.

**Stage 2: re-ranking** (`src/animerec/rerank.py`)

LightGBM `lambdarank` sees each (user, candidate) pair. Its features are:

- the score and rank from each retrieval model, plus the EASE score relative to the user's best candidate;
- smoothed statistics for the title: popularity, mean rating, like rate, MAL score, year, episode count, type, sequel flag;
- user statistics: number of ratings, mean rating, like rate;
- how far the title's year is from what the user usually watches.

It is trained on validation targets for its own group of users, with early stopping on another group.

<p align="center"><img src="docs/img/activity.png" width="68%"> <img src="docs/img/importance.png" width="30%"></p>

The gain is largest for the heaviest users (**+16%** for the top quarter, median 210 rated). Their histories are long and mixed, so EASE's raw "co-watched" signal is noisy, and knowing which titles they *loved* matters most.

## Cold start

<img align="right" src="docs/img/cold_start.png" width="30%">

To test cold start, the 211 hidden titles are ranked for each test user who liked at least one of them, using only the content model.

The content model gets **recall@10 = 0.36** (random: 0.05) and **recall@20 = 0.49** (random: 0.10). In production, a new title would be served this way until it collects enough ratings for EASE.

<br clear="right">

## Live demo

`docs/index.html` is a static page. On GitHub Pages it needs no server.

The Vercel copy adds one function, `api/lists.js`, which saves your picks to Postgres and gives you a short link to share. It uses the `DATABASE_URL` from the Prisma Postgres integration and creates its table on first use. Test it with `TEST_DATABASE_URL=… npm test`.

`scripts/export_demo.py` fits EASE on the 4,000 most-rated titles and keeps each title's 40 strongest neighbours (3 MB of JSON). Since EASE scores a user as `x · B`, the browser only adds up those neighbour rows for the titles you pick, and explains each result by the pick that contributed most.

You can search titles in English or Japanese romaji (*Shingeki no Kyojin*, *Kusuriya no Hitorigoto*).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

mkdir -p data/raw && cd data/raw
curl -LO https://huggingface.co/datasets/mramazan/User-Animelist-Dataset/resolve/main/animes.csv
curl -LO https://huggingface.co/datasets/mramazan/User-Animelist-Dataset/resolve/main/ratings.npy
cd ../..

python scripts/prepare.py        # sample users, filter, split          (~20 s)
python scripts/train.py          # tune, train, evaluate -> artifacts/  (~6 min on a laptop CPU)
python scripts/make_figures.py   # README figures
python scripts/export_demo.py    # docs/model.json for the demo
pytest -q                        # 18 tests
```

## Tests

`tests/` covers:

- the metrics against hand-computed values;
- that sampling keeps whole user histories and is reproducible;
- that cold titles never appear in training;
- that recommendations never include seen or disallowed titles;
- that EASE has a zero diagonal and recovers planted clusters;
- that the content model works with zero ratings;
- that re-ranker features never cover seen titles and labels match held-out likes.

CI runs `ruff` and `pytest` on every push.

## Limitations and next steps

- **No timestamps**, so the split is random rather than "predict the future from the past". A time-based split usually gives lower numbers, because tastes and the catalog drift over time.
- **Explicit ratings only.** Real services also have clicks, watch time and impressions, which this dataset does not include.
- The demo runs only stage one (EASE), because the re-ranker needs the full feature pipeline. A small API serving the full model would be the next step.
- Possible improvements: a two-tower neural retriever for more diverse candidates, and title synopsis embeddings for a stronger cold-start model.

## Project layout

```
src/animerec/   data.py (sampling, splits, encoding)  models.py (EASE, Item-KNN, content, popularity)
                rerank.py (features, LambdaRank)      metrics.py (recall, NDCG, coverage)
scripts/        prepare.py  train.py  make_figures.py  export_demo.py
artifacts/      metrics.json (every number in this README)
docs/           index.html (live demo)  model.json  img/
```

## License

MIT for the code. The ratings data is CC BY 4.0 from the [User Animelist Dataset](https://huggingface.co/datasets/mramazan/User-Animelist-Dataset).

## Behind the project

Why I built this, what I tried, what was hard and what I would improve next: [STORY.md](STORY.md).
