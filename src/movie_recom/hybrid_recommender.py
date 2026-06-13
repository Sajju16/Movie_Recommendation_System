from __future__ import annotations

from .content_recommender import ContentRecommender
from .map_ids import load_movie_map
from .popularity_recommender import PopularityRecommender
from .svd_recommender import SVDRecommender


class HybridRecommender:
    """Combines collaborative filtering (SVD) with content-based filtering.

    Strategy:
      - Warm users (have rating history): take a candidate pool from the SVD
        model, then re-rank it by blending the SVD score with a content
        similarity score (similarity to the user's previously liked movies).
      - Cold-start users (no history) or unknown users: fall back to the
        popularity-based "trending" list, optionally filtered/boosted by
        genre if the user provided preferred genres.
      - For every recommendation, also produce a human-readable explanation
        ("Because you watched X, Y") by finding which liked movie the
        recommendation is most similar to.

    alpha controls the blend: final_score = alpha * cf_score_norm + (1-alpha) * content_score
    """

    def __init__(self, alpha: float = 0.6, candidate_pool_size: int = 50):
        self.svd = SVDRecommender()
        self.content = ContentRecommender()
        self.popularity = PopularityRecommender()
        self.movie_map = load_movie_map()
        self.alpha = alpha
        self.candidate_pool_size = candidate_pool_size

    def _title(self, movie_id: int) -> str:
        return self.movie_map.get(int(movie_id), "Unknown Title")

    @staticmethod
    def _normalize(scores: dict[int, float]) -> dict[int, float]:
        if not scores:
            return scores
        values = list(scores.values())
        lo, hi = min(values), max(values)
        if hi - lo < 1e-9:
            return {k: 0.5 for k in scores}
        return {k: (v - lo) / (hi - lo) for k, v in scores.items()}

    def _explain(self, movie_id: int, liked_ids: list[int]) -> str:
        if not liked_ids:
            return "Popular with other users"

        best_title = None
        best_sim = -1.0
        for liked_id in liked_ids:
            sims = self.content.score_candidates([movie_id], [liked_id])
            sim = sims.get(movie_id, 0.0)
            if sim > best_sim:
                best_sim = sim
                best_title = self._title(liked_id)

        if best_title and best_sim > 0:
            return f"Because you watched {best_title}"
        return "Recommended for you"

    def recommend(self, user_id, N: int = 10, genres: list[str] | None = None) -> list[dict]:
        # --- Cold start: unknown user, fall back to popularity ---
        if not self.svd.is_known_user(user_id):
            return self._cold_start(N=N, genres=genres)

        # --- Warm user: SVD candidates re-ranked with content similarity ---
        liked_ids = self.svd.liked_movies(user_id, N=5)
        cf_candidates = self.svd.recommend(user_id, N=self.candidate_pool_size)

        if not cf_candidates:
            return self._cold_start(N=N, genres=genres)

        cand_ids = [int(mid) for mid, _ in cf_candidates]
        cf_scores = {int(mid): score for mid, score in cf_candidates}
        content_scores = self.content.score_candidates(cand_ids, liked_ids)

        cf_norm = self._normalize(cf_scores)
        content_norm = self._normalize(content_scores)

        final_scores = {
            mid: self.alpha * cf_norm.get(mid, 0.0) + (1 - self.alpha) * content_norm.get(mid, 0.0)
            for mid in cand_ids
        }

        ranked = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)[:N]

        results = []
        for mid, score in ranked:
            results.append(
                {
                    "movie_id": mid,
                    "title": self._title(mid),
                    "score": round(float(score), 4),
                    "explanation": self._explain(mid, liked_ids),
                }
            )
        return results

    def _cold_start(self, N: int = 10, genres: list[str] | None = None) -> list[dict]:
        genre_filter = genres[0] if genres else None
        top = self.popularity.trending(N=N, genre=genre_filter)

        if len(top) < N and genre_filter:
            # not enough genre matches, pad with overall trending
            extra = self.popularity.trending(N=N)
            seen = {t["movie_id"] for t in top}
            for t in extra:
                if t["movie_id"] not in seen:
                    top.append(t)
                if len(top) >= N:
                    break

        results = []
        for item in top[:N]:
            results.append(
                {
                    "movie_id": item["movie_id"],
                    "title": item["title"],
                    "score": item["weighted_rating"],
                    "explanation": "Popular with other users"
                    + (f" in {genre_filter}" if genre_filter else ""),
                }
            )
        return results

    def similar_movies(self, movie_id: int, N: int = 10) -> list[dict]:
        sims = self.content.similar(movie_id, N=N)
        return [
            {"movie_id": mid, "title": self._title(mid), "score": round(score, 4)}
            for mid, score in sims
        ]


if __name__ == "__main__":
    rec = HybridRecommender()

    print("Warm user (id=1):")
    for r in rec.recommend(1, N=5):
        print(" ", r)

    print("\nCold-start user (id=999999):")
    for r in rec.recommend(999999, N=5):
        print(" ", r)

    print("\nSimilar to movie 1 (Toy Story):")
    for r in rec.similar_movies(1, N=5):
        print(" ", r)
