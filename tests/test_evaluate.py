# evaluate() must fit models on the history only, build new-user profiles from the
# first target ratings, and never score a movie that was given to the model.
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recsys.evaluate import evaluate
from recsys.models import MODELS, BaseRecommender
from recsys.split import time_split

DATA = os.path.join(os.path.dirname(__file__), "..", "data_raw")


class Spy(BaseRecommender):
    """Records what evaluate() gives it. Recommends a fixed order of movies."""

    name = "spy"
    calls = []          # shared log, cleared before each test
    ORDER = [100, 106, 107, 101, 102, 103, 104, 105, 108, 112]

    def fit(self, train):
        self._prepare(train)
        Spy.calls.append(("fit", train.copy()))
        return self

    def recommend(self, profile, k=10):
        Spy.calls.append(("recommend", dict(profile)))
        return self._fixed(profile, k)

    def recommend_user(self, user_id, k=10):
        Spy.calls.append(("recommend_user", user_id))
        return self._fixed(self.user_profiles.get(user_id, {}), k)

    def _fixed(self, profile, k):
        seen = {int(m) for m in profile}
        ids = [m for m in self.ORDER if m not in seen][:k]
        return [{"movieId": m, "score": 1.0, "reasons": []} for m in ids]


@pytest.fixture(autouse=True)
def clear_log():
    Spy.calls.clear()


def frame(rows):
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


# history: users 1 and 2, movies 100-105, timestamps 1-10
HISTORY = frame([
    (1, 100, 4.0, 1), (1, 101, 5.0, 2), (1, 102, 2.0, 3),
    (2, 100, 5.0, 4), (2, 103, 4.5, 5), (2, 104, 3.0, 6), (2, 105, 4.0, 10),
])

# target period, timestamps from 20
TARGET = frame([
    # user 1, existing: liked 106 and 107 (both new movies), disliked 108
    (1, 106, 5.0, 20), (1, 107, 4.0, 21), (1, 108, 2.0, 22),
    # user 3, new: the first 3 ratings are the profile. 113 and 111 share the timestamp
    # at the edge of the profile, so movieId decides which one is in it (111).
    # Liked afterwards: 100 (known) and 106 (new movie)
    (3, 110, 5.0, 31), (3, 109, 1.0, 30), (3, 113, 3.0, 32), (3, 111, 4.0, 32),
    (3, 100, 5.0, 40), (3, 106, 4.5, 41), (3, 112, 3.0, 42),
    # user 4, new: nothing liked after the profile, so skipped
    (4, 100, 5.0, 50), (4, 101, 5.0, 51), (4, 102, 5.0, 52), (4, 103, 2.0, 53),
    # user 5, new: fewer ratings than the profile size, nothing left to test, so skipped
    (5, 100, 5.0, 60), (5, 101, 5.0, 61),
])


def run(**kw):
    return evaluate(HISTORY, TARGET, models={"spy": Spy}, k=10, n_profile=3, **kw).set_index("userId")


def test_model_is_fitted_on_the_history_only():
    run()
    fits = [data for kind, data in Spy.calls if kind == "fit"]
    assert len(fits) == 1
    fitted = fits[0]
    pd.testing.assert_frame_equal(fitted.reset_index(drop=True), HISTORY.reset_index(drop=True))
    assert fitted["timestamp"].max() < TARGET["timestamp"].min()


def test_users_without_relevant_movies_are_skipped():
    res = run()
    assert set(res.index) == {1, 3}


def test_existing_user_uses_history_and_new_user_uses_profile():
    res = run()
    assert res.loc[1, "group"] == "existing"
    assert res.loc[3, "group"] == "new"
    assert ("recommend_user", 1) in Spy.calls
    profiles = [p for kind, p in Spy.calls if kind == "recommend"]
    assert profiles == [{109: 1.0, 110: 5.0, 111: 4.0}]   # first 3 by (timestamp, movieId)


def test_profile_movies_are_not_scored():
    res = run()
    # user 3 liked 110 and 111 in the profile, but only 100 and 106 are relevant
    assert res.loc[3, "n_relevant"] == 2
    assert res.loc[3, "n_liked_profile"] == 2
    assert res.loc[3, "recall"] == 1.0                     # spy recommends 100 and 106 first
    for user, row in res.iterrows():
        if row["group"] == "new":
            assert not set(row["recommended"]) & {109, 110, 111}


def test_existing_user_relevant_movies_come_from_the_target_period():
    res = run()
    assert res.loc[1, "n_relevant"] == 2                   # 106 and 107, not 108 (rated 2)
    assert res.loc[1, "n_liked_profile"] == 2              # 100 and 101 in the history
    assert not set(res.loc[1, "recommended"]) & {100, 101, 102}   # already rated


def test_movies_missing_from_the_history_are_counted_as_unreachable():
    res = run()
    assert res.loc[1, "share_unreachable"] == 1.0          # 106 and 107 are new movies
    assert np.isnan(res.loc[1, "recall_reachable"])
    assert res.loc[3, "share_unreachable"] == 0.5          # 106 is new, 100 is known
    assert res.loc[3, "recall_reachable"] == 1.0


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        evaluate(HISTORY, TARGET, models={"spy": Spy}, k=0)
    with pytest.raises(ValueError):
        evaluate(HISTORY, TARGET, models={"spy": Spy}, n_profile=-1)
    with pytest.raises(ValueError):
        evaluate(HISTORY.drop(columns="timestamp"), TARGET, models={"spy": Spy})


# ---------------------------------------------------------------- real data

@pytest.fixture(scope="module")
def real_split():
    ratings = pd.read_csv(os.path.join(DATA, "ratings.csv"))
    train, val, test, _, _ = time_split(ratings)
    return train, val, test


def test_real_split_fit_never_sees_the_target_period(real_split):
    train, val, test = real_split
    history = pd.concat([train, val])
    evaluate(history, test, models={"spy": Spy})
    fitted = [data for kind, data in Spy.calls if kind == "fit"][0]
    assert len(fitted) == len(history)
    assert fitted["timestamp"].max() < test["timestamp"].min()


def test_real_models_only_recommend_unseen_movies_from_the_history(real_split):
    train, val, _ = real_split
    res = evaluate(train, val)                              # all four models, validation period
    history_movies = set(train["movieId"])
    seen = train.groupby("userId")["movieId"].agg(set).to_dict()

    first = (val.sort_values(["timestamp", "movieId"])
                .groupby("userId").head(5)
                .groupby("userId")["movieId"].agg(set).to_dict())

    assert set(res["model"]) == set(MODELS)
    for row in res.itertuples():
        recs = set(row.recommended)
        assert recs <= history_movies
        given = seen.get(row.userId, set()) if row.group == "existing" else first[row.userId]
        assert not recs & given
