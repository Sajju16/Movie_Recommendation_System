from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD

from .paths import dataset_dir


def rating_to_play(r: float) -> int:
    if r >= 4.0:
        return 3
    if r >= 3.0:
        return 1
    return 0


def train_test_split_by_user(ratings: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Hold out a fraction of each user's interactions for testing.

    This is the standard split for recommender evaluation: every user
    appears in both train and test, so we can evaluate "did we recommend
    something the user actually liked" for every user.
    """
    rng = np.random.default_rng(seed)
    train_rows, test_rows = [], []

    for _, group in ratings.groupby("userId"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * test_size)) if len(idx) > 4 else 0
        test_idx = idx[:n_test]
        train_idx = idx[n_test:]
        train_rows.append(ratings.loc[train_idx])
        test_rows.append(ratings.loc[test_idx])

    return pd.concat(train_rows), pd.concat(test_rows)


def build_svd_from_ratings(train: pd.DataFrame, n_factors: int = 64):
    df = train.copy()
    df["plays"] = df["rating"].apply(rating_to_play)
    df = df[df["plays"] > 0]

    user_ids = list(pd.Categorical(df["userId"]).categories)
    item_ids = list(pd.Categorical(df["movieId"]).categories)
    user_codes = pd.Categorical(df["userId"]).codes
    item_codes = pd.Categorical(df["movieId"]).codes
    data = df["plays"].astype(float).values

    user_item = coo_matrix(
        (data, (user_codes, item_codes)), shape=(len(user_ids), len(item_ids))
    ).tocsr()

    n_comp = min(n_factors, max(1, len(item_ids) - 1))
    svd = TruncatedSVD(n_components=n_comp, n_iter=10, random_state=42)
    item_factors = svd.fit_transform(user_item.T.tocsc())
    user_factors = user_item.dot(item_factors)

    return {
        "user_ids": user_ids,
        "item_ids": item_ids,
        "user_factors": user_factors,
        "item_factors": item_factors,
        "user_item": user_item,
    }


def recommend_for_eval(model, user_id, N=10):
    if user_id not in model["user_ids"]:
        return []

    uidx = model["user_ids"].index(user_id)
    uvec = model["user_factors"][uidx]
    scores = model["item_factors"].dot(uvec)

    user_row = model["user_item"][uidx].toarray().flatten()
    seen_idx = user_row.nonzero()[0]
    if seen_idx.size > 0:
        scores[seen_idx] = -np.inf

    k = min(N, len(scores))
    top_idx = np.argsort(-scores)[:k]
    return [model["item_ids"][i] for i in top_idx]


def precision_recall_at_k(recommended: list[int], relevant: set[int], k: int):
    rec_k = recommended[:k]
    if not rec_k:
        return 0.0, 0.0
    hits = len(set(rec_k) & relevant)
    precision = hits / len(rec_k)
    recall = hits / len(relevant) if relevant else 0.0
    return precision, recall


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int):
    rec_k = recommended[:k]
    dcg = 0.0
    for i, item in enumerate(rec_k):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 2)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(k: int = 10, relevance_threshold: float = 4.0, n_factors: int = 64):
    ratings_path = dataset_dir() / "ratings.csv"
    ratings = pd.read_csv(ratings_path)

    train, test = train_test_split_by_user(ratings, test_size=0.2)
    model = build_svd_from_ratings(train, n_factors=n_factors)

    # Build per-user relevant-item sets from the held-out test data
    relevant_items = (
        test[test["rating"] >= relevance_threshold]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    precisions, recalls, ndcgs = [], [], []
    for user_id, relevant in relevant_items.items():
        if not relevant:
            continue
        recs = recommend_for_eval(model, user_id, N=k)
        if not recs:
            continue
        p, r = precision_recall_at_k(recs, relevant, k)
        ndcg = ndcg_at_k(recs, relevant, k)
        precisions.append(p)
        recalls.append(r)
        ndcgs.append(ndcg)

    print(f"Evaluated on {len(precisions)} users")
    print(f"Precision@{k}: {np.mean(precisions):.4f}")
    print(f"Recall@{k}:    {np.mean(recalls):.4f}")
    print(f"NDCG@{k}:      {np.mean(ndcgs):.4f}")

    return {
        "precision_at_k": float(np.mean(precisions)),
        "recall_at_k": float(np.mean(recalls)),
        "ndcg_at_k": float(np.mean(ndcgs)),
        "k": k,
        "n_users_evaluated": len(precisions),
    }


if __name__ == "__main__":
    evaluate(k=10)
