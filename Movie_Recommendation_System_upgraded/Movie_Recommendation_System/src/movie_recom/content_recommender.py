from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .paths import dataset_dir, models_dir


class ContentRecommender:
    """Content-based recommender using TF-IDF over movie titles and genres.

    Provides:
      - similar(movie_id, N): movies most similar to a given movie
      - score_candidates(candidate_ids, liked_ids): similarity of candidates
        to a user's liked movies (used for hybrid re-ranking and cold start)
    """

    def __init__(self, movies_csv: str | None = None, model_path: str | None = None):
        movies_csv = movies_csv or str(dataset_dir() / "movies.csv")
        model_path = model_path or str(models_dir() / "content_tfidf.joblib")

        self.movies = pd.read_csv(movies_csv)
        self.movies["genres"] = self.movies["genres"].fillna("")
        self.movies["title"] = self.movies["title"].fillna("")

        # Replace separators so TF-IDF treats each genre/word as a token
        self.movies["meta"] = (
            self.movies["title"] + " " + self.movies["genres"].str.replace("|", " ", regex=False)
        )

        self.movie_ids = self.movies["movieId"].tolist()
        self.idx_map = {m: i for i, m in enumerate(self.movie_ids)}

        if os.path.exists(model_path):
            self.tfidf, self.tfidf_matrix = joblib.load(model_path)
        else:
            self.tfidf = TfidfVectorizer(stop_words="english", max_features=20000)
            self.tfidf_matrix = self.tfidf.fit_transform(self.movies["meta"])
            joblib.dump((self.tfidf, self.tfidf_matrix), model_path)

    def similar(self, movie_id: int, N: int = 10) -> list[tuple[int, float]]:
        """Return up to N movies most similar to movie_id, excluding itself."""
        if movie_id not in self.idx_map:
            return []

        idx = self.idx_map[movie_id]
        sims = linear_kernel(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        sims[idx] = -1  # exclude itself

        top_idx = np.argsort(-sims)[:N]
        return [(self.movie_ids[i], float(sims[i])) for i in top_idx if sims[i] > 0]

    def score_candidates(
        self, candidate_movie_ids: list[int], liked_movie_ids: list[int]
    ) -> dict[int, float]:
        """Score each candidate by similarity to the centroid of liked movies."""
        liked_idxs = [self.idx_map[m] for m in liked_movie_ids if m in self.idx_map]
        cand_idxs = [self.idx_map[m] for m in candidate_movie_ids if m in self.idx_map]

        if not liked_idxs or not cand_idxs:
            return {m: 0.0 for m in candidate_movie_ids}

        liked_vec = self.tfidf_matrix[liked_idxs].mean(axis=0)
        liked_vec = np.asarray(liked_vec)
        sims = linear_kernel(liked_vec, self.tfidf_matrix[cand_idxs]).flatten()

        result = {m: 0.0 for m in candidate_movie_ids}
        for i, cand_id in enumerate([self.movie_ids[j] for j in cand_idxs]):
            result[cand_id] = float(sims[i])
        return result

    def title(self, movie_id: int) -> str:
        if movie_id not in self.idx_map:
            return "Unknown Title"
        return str(self.movies.iloc[self.idx_map[movie_id]]["title"])


if __name__ == "__main__":
    rec = ContentRecommender()
    sample = rec.movie_ids[0]
    print("Sample movie:", rec.title(sample))
    for mid, score in rec.similar(sample, N=5):
        print(f"  {rec.title(mid)} (sim={score:.3f})")
