# Evaluating recommenders on chronological data.
#
# Validation: evaluate(train, validation)
# Test:       evaluate(train + validation, test)
#
# Models are always fitted on the supplied history. Do not pass test-period
# ratings as history when reporting final test results.
import numpy as np
import pandas as pd

from recsys.models import MODELS, POSITIVE

K = 10
N_PROFILE = 5
SEED = 42


def user_metrics(recommended, relevant, k=K):
    """Return Recall@k, NDCG@k and Hit Rate@k for one user."""
    relevant = set(relevant)
    if k < 1:
        raise ValueError("k must be at least 1")
    if not relevant:
        return 0.0, 0.0, 0

    hits = [int(movie_id in relevant) for movie_id in recommended[:k]]
    n_hits = sum(hits)
    dcg = sum(hit / np.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal_dcg = sum(
        1 / np.log2(rank + 2) for rank in range(min(len(relevant), k))
    )
    return (
        n_hits / len(relevant),
        dcg / ideal_dcg if ideal_dcg else 0.0,
        int(n_hits > 0),
    )


def evaluate(history, target, models=None, k=K, n_profile=N_PROFILE):
    """Return one row per (user, model), including reachable-item recall.

    For existing users, recommendations use their ratings in ``history``.
    For new users, the first ``n_profile`` target-period ratings (ordered by
    timestamp, then movieId) form a simulated preference profile. Remaining
    positive ratings are the relevant items.

    ``models`` is an optional {name: zero-argument model factory} dictionary.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if n_profile < 0:
        raise ValueError("n_profile cannot be negative")

    required = {"userId", "movieId", "rating", "timestamp"}
    for name, frame in (("history", history), ("target", target)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")

    if models is None:
        models = MODELS
    fitted = {name: make().fit(history) for name, make in models.items()}

    history_users = set(history["userId"])
    history_movies = set(history["movieId"])
    liked_in_history = (
        history[history["rating"] >= POSITIVE].groupby("userId").size()
    )
    rows = []

    for user, group in target.groupby("userId"):
        group = group.sort_values(["timestamp", "movieId"])

        if user in history_users:
            kind = "existing"
            future = group
            profile = None
            n_liked = int(liked_in_history.get(user, 0))
        else:
            kind = "new"
            first = group.head(n_profile)
            profile = dict(zip(first["movieId"], first["rating"]))
            future = group.iloc[n_profile:]
            n_liked = int((first["rating"] >= POSITIVE).sum())

        relevant = set(
            future.loc[future["rating"] >= POSITIVE, "movieId"].astype(int)
        )
        if not relevant:
            continue

        reachable = relevant & history_movies
        share_unreachable = 1.0 - len(reachable) / len(relevant)

        for name, model in fitted.items():
            recs = (
                model.recommend_user(user, k)
                if kind == "existing"
                else model.recommend(profile, k)
            )
            ids = [int(rec["movieId"]) for rec in recs]
            recall, ndcg, hit = user_metrics(ids, relevant, k)
            reachable_hits = len(set(ids[:k]) & reachable)

            rows.append({
                "userId": user,
                "group": kind,
                "model": name,
                "n_liked_profile": n_liked,
                "n_relevant": len(relevant),
                "n_relevant_reachable": len(reachable),
                "share_unreachable": share_unreachable,
                "recall": recall,
                "recall_reachable": (
                    reachable_hits / len(reachable) if reachable else np.nan
                ),
                "ndcg": ndcg,
                "hit_rate": hit,
                "recommended": ids,
            })

    return pd.DataFrame(rows)


def summarize(per_user, n_boot=1000, seed=SEED):
    """Mean user metrics with 95% percentile-bootstrap intervals."""
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if per_user.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    rows = []
    groups = [
        ("existing", per_user[per_user["group"] == "existing"]),
        ("new", per_user[per_user["group"] == "new"]),
        ("all", per_user),
    ]
    metrics = ["recall", "recall_reachable", "ndcg", "hit_rate"]

    for group_name, frame in groups:
        for model_name in frame["model"].unique():
            data = frame[frame["model"] == model_name]
            row = {
                "group": group_name,
                "model": model_name,
                "n_users": len(data),
            }
            for metric in metrics:
                if metric not in data.columns:
                    continue
                values = data[metric].dropna().to_numpy(dtype=float)
                if len(values) == 0:
                    row[metric] = np.nan
                    row[f"{metric}_low"] = np.nan
                    row[f"{metric}_high"] = np.nan
                    continue

                samples = rng.choice(
                    values, size=(n_boot, len(values)), replace=True
                ).mean(axis=1)
                row[metric] = float(values.mean())
                row[f"{metric}_low"] = float(np.percentile(samples, 2.5))
                row[f"{metric}_high"] = float(np.percentile(samples, 97.5))
            rows.append(row)

    return pd.DataFrame(rows)


def catalog_metrics(history, per_user, movies, k=K):
    """Return catalog coverage, novelty, genre diversity and popularity bias.

    Coverage denominator: distinct movies present in the training history.
    Novelty: mean self-information, -log2(movie interaction share), in bits.
    Diversity: mean pairwise genre Jaccard distance within recommendation lists.
    Popularity bias diagnostic: mean training interaction count per recommendation.

    ``movies`` must contain ``movieId`` and either ``genres`` (pipe-separated)
    or ``genre_list`` (a list of genre strings).
    """
    columns = [
        "model", "n_recommended_unique", "catalog_coverage",
        "novelty_bits", "intra_list_diversity", "mean_training_ratings",
    ]
    if k < 1:
        raise ValueError("k must be at least 1")
    if per_user.empty:
        return pd.DataFrame(columns=columns)

    counts = history.groupby("movieId").size()
    eligible = set(counts.index.astype(int))
    total_interactions = int(counts.sum())

    genre_column = (
        "genre_list" if "genre_list" in movies.columns
        else "genres" if "genres" in movies.columns
        else None
    )
    if genre_column is None:
        raise ValueError("movies must contain a 'genres' or 'genre_list' column")

    genre_map = {}
    for movie_id, raw in movies[["movieId", genre_column]].itertuples(
        index=False, name=None
    ):
        if isinstance(raw, (list, tuple, set)):
            genres = {
                str(g) for g in raw
                if g and str(g) != "(no genres listed)"
            }
        elif isinstance(raw, str):
            genres = {
                g for g in raw.split("|")
                if g and g != "(no genres listed)"
            }
        else:
            genres = set()
        genre_map[int(movie_id)] = genres

    rows = []
    for model_name in per_user["model"].unique():
        model_rows = per_user[per_user["model"] == model_name]
        lists = [
            [int(movie_id) for movie_id in recs[:k] if int(movie_id) in eligible]
            for recs in model_rows["recommended"]
        ]
        flattened = [movie_id for recs in lists for movie_id in recs]
        unique = set(flattened)

        novelty = [
            -np.log2(float(counts[movie_id]) / total_interactions)
            for movie_id in flattened
        ] if total_interactions else []
        popularity = [int(counts[movie_id]) for movie_id in flattened]

        pairwise_distances = []
        for recs in lists:
            for i in range(len(recs)):
                for j in range(i + 1, len(recs)):
                    left = genre_map.get(recs[i], set())
                    right = genre_map.get(recs[j], set())
                    union = left | right
                    # Pairs without genre metadata do not contribute.
                    if union:
                        pairwise_distances.append(
                            1.0 - len(left & right) / len(union)
                        )

        rows.append({
            "model": model_name,
            "n_recommended_unique": len(unique),
            "catalog_coverage": len(unique) / len(eligible) if eligible else 0.0,
            "novelty_bits": float(np.mean(novelty)) if novelty else np.nan,
            "intra_list_diversity": (
                float(np.mean(pairwise_distances))
                if pairwise_distances else np.nan
            ),
            "mean_training_ratings": (
                float(np.mean(popularity)) if popularity else np.nan
            ),
        })

    return pd.DataFrame(rows, columns=columns)


def paired_bootstrap(
    per_user, model_a, model_b, metric="ndcg", group="all",
    n_boot=5000, seed=SEED,
):
    """Bootstrap paired per-user differences (model_a minus model_b).

    Only users with a score for both models are included. The interval is a
    percentile 95% confidence interval; it is not a multiple-comparison correction.
    """
    if metric not in per_user.columns:
        raise ValueError(f"Unknown metric: {metric}")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")

    data = per_user if group == "all" else per_user[per_user["group"] == group]
    paired = data[data["model"].isin([model_a, model_b])].pivot(
        index="userId", columns="model", values=metric
    )
    if model_a not in paired.columns or model_b not in paired.columns:
        raise ValueError("Both requested models must have observations in this group")

    paired = paired[[model_a, model_b]].dropna()
    if paired.empty:
        raise ValueError("No users have paired observations for both models")

    differences = (
        paired[model_a].to_numpy(dtype=float)
        - paired[model_b].to_numpy(dtype=float)
    )
    rng = np.random.default_rng(seed)
    samples = rng.choice(
        differences, size=(n_boot, len(differences)), replace=True
    ).mean(axis=1)

    return {
        "model_a": model_a,
        "model_b": model_b,
        "metric": metric,
        "group": group,
        "n_users": len(differences),
        "mean_difference": float(differences.mean()),
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
    }
