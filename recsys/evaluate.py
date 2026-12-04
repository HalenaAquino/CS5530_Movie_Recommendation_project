# Evaluating the recommenders on a time split.
#
# evaluate(history, target) fits each model on `history` (the ratings before the
# target period) and scores its recommendations against the ratings in `target`.
#   validation: history = train,         target = val
#   test:       history = train + val,   target = test
#
# The users in the target period are in two groups:
#   existing: the user has ratings in the history. The model gets their history.
#   new:      the user has no ratings in the history. We give the model their first
#             N_PROFILE ratings (by time) as their profile, like a new user filling in
#             the preference screen of the app, and test on the rest of their ratings.
import numpy as np
import pandas as pd

from recsys.models import MODELS, POSITIVE

K = 10
N_PROFILE = 5
SEED = 42


def user_metrics(recommended, relevant, k=K):
    """Recall@k, NDCG@k and hit rate for one user. `relevant` is a set of movie ids."""
    hits = [1 if m in relevant else 0 for m in recommended[:k]]
    n_hits = sum(hits)
    recall = n_hits / len(relevant)
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return recall, dcg / ideal, int(n_hits > 0)


def evaluate(history, target, models=None, k=K, n_profile=N_PROFILE):
    """Returns one row per (user, model) with the metrics.

    `models` is a dict {name: function that returns a new, unfitted model}.
    The default is every model in recsys.models.MODELS.
    """
    if models is None:
        models = MODELS
    fitted = {name: make().fit(history) for name, make in models.items()}

    history_users = set(history["userId"])
    history_movies = set(history["movieId"])
    liked_in_history = history[history["rating"] >= POSITIVE].groupby("userId").size()
    rows = []

    for user, group in target.groupby("userId"):
        group = group.sort_values(["timestamp", "movieId"])

        if user in history_users:
            kind = "existing"
            future = group
            n_liked = int(liked_in_history.get(user, 0))
        else:
            kind = "new"
            first = group.head(n_profile)
            profile = dict(zip(first["movieId"], first["rating"]))
            future = group.iloc[n_profile:]
            n_liked = int((first["rating"] >= POSITIVE).sum())

        relevant = set(future[future["rating"] >= POSITIVE]["movieId"])
        if len(relevant) == 0:
            continue   # nothing to find for this user

        # relevant movies that nobody can recommend because they have no ratings in the history
        unreachable = np.mean([m not in history_movies for m in relevant])

        for name, model in fitted.items():
            if kind == "existing":
                recs = model.recommend_user(user, k)   # uses the user's ratings from the history
            else:
                recs = model.recommend(profile, k)
            ids = [r["movieId"] for r in recs]
            recall, ndcg, hit = user_metrics(ids, relevant, k)
            rows.append({
                "userId": user, "group": kind, "model": name,
                "n_liked_profile": n_liked, "n_relevant": len(relevant),
                "share_unreachable": unreachable,
                "recall": recall, "ndcg": ndcg, "hit_rate": hit,
                "recommended": ids,
            })

    return pd.DataFrame(rows)


def summarize(per_user, n_boot=1000, seed=SEED):
    """Mean of each metric per group and model, with a 95% bootstrap interval over users."""
    rng = np.random.default_rng(seed)
    rows = []
    groups = [("existing", per_user[per_user["group"] == "existing"]),
              ("new", per_user[per_user["group"] == "new"]),
              ("all", per_user)]

    for group_name, df in groups:
        for model_name in df["model"].unique():
            d = df[df["model"] == model_name]
            row = {"group": group_name, "model": model_name, "n_users": len(d)}
            for metric in ["recall", "ndcg", "hit_rate"]:
                values = d[metric].values
                means = [rng.choice(values, size=len(values)).mean() for _ in range(n_boot)]
                row[metric] = values.mean()
                row[metric + "_low"] = np.percentile(means, 2.5)
                row[metric + "_high"] = np.percentile(means, 97.5)
            rows.append(row)
    return pd.DataFrame(rows)
