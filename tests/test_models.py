import numpy as np
import pandas as pd
import pytest

from recsys.models import MODELS


@pytest.fixture
def training_ratings():
    # Small, deterministic data fixture; tests do not depend on a downloaded CSV.
    rows = [
        (1, 10, 5.0), (1, 11, 4.5), (1, 12, 2.0),
        (2, 10, 4.5), (2, 11, 5.0), (2, 13, 4.0),
        (3, 10, 4.0), (3, 13, 5.0), (3, 14, 4.5),
        (4, 11, 4.0), (4, 12, 4.5), (4, 14, 5.0),
        (5, 12, 4.0), (5, 13, 4.5), (5, 14, 4.0),
    ]
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating"])


@pytest.fixture(params=list(MODELS))
def model(request, training_ratings):
    return MODELS[request.param]().fit(training_ratings)


def test_recommendations_are_unique_and_exclude_seen_movies(model):
    profile = {10: 5.0, 11: 4.5}
    recs = model.recommend(profile, 10)
    ids = [r["movieId"] for r in recs]
    assert len(ids) == len(set(ids))
    assert not set(ids) & set(profile)
    assert len(recs) <= 10


def test_existing_user_recommendations_exclude_their_history(model):
    user_id = 1
    seen = set(model.user_profiles[user_id])
    recs = model.recommend_user(user_id, 10)
    assert not seen.intersection(r["movieId"] for r in recs)


def test_empty_profile_has_popularity_fallback(model):
    recs = model.recommend({}, 5)
    assert len(recs) == 5
    assert len({r["movieId"] for r in recs}) == 5


def test_recommendations_only_use_items_in_training_catalog(model, training_ratings):
    known = set(training_ratings.movieId)
    recs = model.recommend({10: 5.0}, 10)
    assert all(r["movieId"] in known for r in recs)


def test_reasons_refer_to_profile_movies(model):
    profile = {10: 5.0, 11: 4.5}
    recs = model.recommend(profile, 10)
    for recommendation in recs:
        assert all(reason["movieId"] in profile for reason in recommendation.get("reasons", []))

