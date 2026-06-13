# Movie Recommendation System

A hybrid movie recommendation system built on the MovieLens dataset, combining
**collaborative filtering (SVD)** with **content-based filtering (TF-IDF)**,
served via a Flask REST API.

## Features

- **Personalized recommendations** — hybrid ranking that blends collaborative
  filtering (SVD on user-item interactions) with content similarity (TF-IDF on
  title + genres).
- **Cold-start handling** — new/unknown users automatically fall back to a
  popularity-based "trending" list (Bayesian-weighted rating), optionally
  filtered by preferred genre.
- **Trending section** — globally or per-genre popular movies, ranked using an
  IMDB-style weighted rating so low-vote-count movies don't dominate.
- **Similar movies** — "more like this" via content-based TF-IDF cosine
  similarity.
- **Recommendation explanations** — every personalized recommendation includes
  a "Because you watched X" explanation tracing it back to the most similar
  movie in the user's history.
- **Evaluation suite** — Precision@K, Recall@K, and NDCG@K computed on a
  proper per-user train/test split.

## Project structure

- `src/movie_recom/`
  - `svd_recommender.py` — collaborative filtering via TruncatedSVD
  - `content_recommender.py` — TF-IDF content-based similarity
  - `popularity_recommender.py` — trending / cold-start fallback
  - `hybrid_recommender.py` — combines all of the above
  - `evaluate.py` — Precision@K / Recall@K / NDCG@K evaluation
  - `server.py` — Flask API
  - `map_ids.py`, `create_user_item.py`, `paths.py` — data utilities
- `dataset/` — MovieLens CSVs (`movies.csv`, `ratings.csv`, generated `user_item.csv`)
- `models/` — cached trained models (gitignored)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e .
```

## Generate `user_item.csv` (if needed)

```bash
python -m movie_recom.create_user_item
```

## Run the API server

```bash
python -m movie_recom.server
```

Then open `http://127.0.0.1:5000/` for a simple test UI, or call the API directly.

### API endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/recommend` | POST | `{"user_id": 1, "topk": 10, "genres": ["Comedy"]}` — personalized (or cold-start) recommendations with explanations |
| `/recommend/<user_id>` | GET | Quick personalized recommendations |
| `/similar/<movie_id>?topk=10` | GET | Movies similar to a given movie |
| `/trending?topk=10&genre=Comedy` | GET | Trending movies, optionally by genre |

## Evaluate the model

```bash
python -m movie_recom.evaluate
```

Prints Precision@10, Recall@10, and NDCG@10 on a held-out test split.

## How the hybrid recommender works

1. For a known user, the SVD model produces a candidate pool of unseen movies
   ranked by predicted preference.
2. Each candidate is re-scored by its content similarity (TF-IDF cosine) to
   the user's top-rated movies.
3. The final score is `alpha * cf_score + (1 - alpha) * content_score`
   (both normalized to [0, 1]), giving recommendations that are both
   statistically likely *and* thematically relevant.
4. For unknown/new users, recommendations fall back to a popularity-weighted
   trending list, optionally filtered by genre — solving the cold-start problem.
5. Each recommendation includes a natural-language explanation referencing the
   most similar movie in the user's history.

## Possible next steps

- Replace TF-IDF with sentence embeddings (SBERT) + FAISS for richer content similarity
- Add a ratings/watchlist database (PostgreSQL) and user-facing endpoints
- Add mood-based filtering via sentiment/genre clustering
- Containerize and deploy behind a production WSGI server (gunicorn)
