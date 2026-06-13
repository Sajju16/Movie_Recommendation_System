from __future__ import annotations

import pandas as pd

from .paths import dataset_dir


class PopularityRecommender:
    """Popularity-based ranking used for:
      - the "Trending" section
      - cold-start fallback for users/items with no interaction history

    Uses a Bayesian-average ("IMDB weighted rating") so movies with few
    ratings don't dominate just because they happen to be 5.0 average.
    """

    def __init__(self, ratings_csv: str | None = None, movies_csv: str | None = None, min_votes: int = 20):
        ratings_csv = ratings_csv or str(dataset_dir() / "ratings.csv")
        movies_csv = movies_csv or str(dataset_dir() / "movies.csv")

        ratings = pd.read_csv(ratings_csv)
        movies = pd.read_csv(movies_csv)

        stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"]).reset_index()
        stats.columns = ["movieId", "avg_rating", "num_ratings"]

        C = stats["avg_rating"].mean()  # overall mean rating
        m = min_votes  # minimum votes threshold

        stats["weighted_rating"] = (
            (stats["num_ratings"] / (stats["num_ratings"] + m)) * stats["avg_rating"]
            + (m / (stats["num_ratings"] + m)) * C
        )

        self.stats = stats.merge(movies, on="movieId", how="left")
        self.stats = self.stats.sort_values("weighted_rating", ascending=False).reset_index(drop=True)

    def trending(self, N: int = 10, genre: str | None = None) -> list[dict]:
        df = self.stats
        if genre:
            df = df[df["genres"].str.contains(genre, case=False, na=False)]

        top = df.head(N)
        return [
            {
                "movie_id": int(row["movieId"]),
                "title": row["title"],
                "avg_rating": round(float(row["avg_rating"]), 2),
                "num_ratings": int(row["num_ratings"]),
                "weighted_rating": round(float(row["weighted_rating"]), 3),
            }
            for _, row in top.iterrows()
        ]

    def top_movie_ids(self, N: int = 50) -> list[int]:
        """Used internally as a candidate pool for cold-start users."""
        return self.stats.head(N)["movieId"].astype(int).tolist()


if __name__ == "__main__":
    rec = PopularityRecommender()
    for item in rec.trending(N=10):
        print(item)
