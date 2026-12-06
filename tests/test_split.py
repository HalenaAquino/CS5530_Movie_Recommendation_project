# The time split must never let a later rating into an earlier part.
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recsys.split import TRAIN_FRAC, VAL_FRAC, time_split

RATINGS = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data_raw", "ratings.csv"))


@pytest.fixture(scope="module")
def parts():
    return time_split(RATINGS)


def test_parts_are_in_time_order(parts):
    train, val, test, cut1, cut2 = parts
    assert cut1 < cut2
    assert train["timestamp"].max() <= cut1 < val["timestamp"].min()
    assert val["timestamp"].max() <= cut2 < test["timestamp"].min()


def test_every_rating_is_in_exactly_one_part(parts):
    train, val, test, _, _ = parts
    assert len(train) + len(val) + len(test) == len(RATINGS)

    combined = pd.concat([train, val, test])
    assert not combined.index.duplicated().any()
    assert set(combined.index) == set(RATINGS.index)


def test_no_user_movie_pair_in_two_parts(parts):
    train, val, test, _, _ = parts
    pairs = [set(zip(p["userId"], p["movieId"])) for p in (train, val, test)]
    assert not pairs[0] & pairs[1]
    assert not pairs[0] & pairs[2]
    assert not pairs[1] & pairs[2]


def test_part_sizes_match_the_fractions(parts):
    train, val, test, _, _ = parts
    n = len(RATINGS)
    # quantile cuts can move a few tied timestamps, so allow 1 percentage point
    assert abs(len(train) / n - TRAIN_FRAC) < 0.01
    assert abs(len(val) / n - VAL_FRAC) < 0.01
    assert abs(len(test) / n - (1 - TRAIN_FRAC - VAL_FRAC)) < 0.01


def test_ratings_with_the_same_timestamp_stay_together():
    # 10 ratings, timestamps 1..5 twice each: a cut may not separate equal timestamps
    ratings = pd.DataFrame({
        "userId": range(10),
        "movieId": range(10),
        "rating": [4.0] * 10,
        "timestamp": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
    })
    train, val, test, _, _ = time_split(ratings, train_frac=0.5, val_frac=0.2)
    for a, b in [(train, val), (train, test), (val, test)]:
        assert not set(a["timestamp"]) & set(b["timestamp"])


def test_split_does_not_change_the_input():
    copy = RATINGS.copy()
    time_split(RATINGS)
    pd.testing.assert_frame_equal(RATINGS, copy)
