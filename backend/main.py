import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

sys.path.append(str(Path(__file__).resolve().parent.parent))
from recsys.explain import build_tag_index, shared_tags, top_tags
from recsys.models import MODELS, POSITIVE

SEED = 42
np.random.seed(SEED)

DATA = Path(__file__).resolve().parent.parent / "data_raw"
movies = pd.read_csv(DATA / "movies.csv")
ratings = pd.read_csv(DATA / "ratings.csv")
tags = pd.read_csv(DATA / "tags.csv")
links = pd.read_csv(DATA / "links.csv")

ratings["ts"] = pd.to_datetime(ratings["timestamp"], unit="s")
tags["ts"] = pd.to_datetime(tags["timestamp"], unit="s")
tags["tag"] = tags["tag"].fillna("").str.lower().str.strip()
movies["genres_list"] = movies["genres"].fillna("").str.split("|")

TITLE = dict(zip(movies.movieId.astype(int), movies.title))
GENRES = dict(zip(movies.movieId.astype(int), movies.genres.fillna("(no genres listed)")))
GENRE_SETS = {
    int(row.movieId): {g for g in str(row.genres).split("|") if g and g != "(no genres listed)"}
    for row in movies[["movieId", "genres"]].itertuples(index=False)
}
N_CATALOG = movies.movieId.nunique()
MOVIE_IDS = set(TITLE)

<<<<<<< HEAD
MOVIE_TAGS = (
    tags.groupby("movieId")["tag"]
    .agg(lambda s: [x for x in s.value_counts().head(3).index.tolist() if x])
    .to_dict()
)
RATING_COUNTS = ratings.groupby("movieId").size().to_dict()


def decorate(recs: list):
    """Attach display metadata to raw recommendations."""
    for r in recs:
        m = int(r["movieId"])
        r["title"] = TITLE.get(m, f"Movie {m}")
        r["genres"] = GENRES.get(m, "(no genres listed)")
        r["tags"] = MOVIE_TAGS.get(m, [])
        for why in r.get("reasons", []):
            why["title"] = TITLE.get(int(why["movieId"]), f"Movie {why['movieId']}")
=======
# {movieId: {tag: number of users who applied it}}, without tags that describe
# the tagger's own list (such as "in netflix queue")
TAG_INDEX = build_tag_index(tags)


def decorate(recs: list, liked: list):
    """Attach title, genres and tags to raw recommendations.

    tags:        the movie's most common tags
    shared_tags: tags the movie shares with the liked movies, and which liked
                 movies have them. Tags are not used by the models, so these
                 explain the match but did not change the score.
    """
    for r in recs:
        m = r["movieId"]
        r["title"] = TITLE.get(m)
        r["genres"] = GENRES.get(m)
        r["tags"] = top_tags(m, TAG_INDEX)
        for why in r["reasons"]:
            why["title"] = TITLE.get(why["movieId"])
        r["shared_tags"] = shared_tags(
            m, liked, TAG_INDEX, TITLE,
            prefer=[why["movieId"] for why in r["reasons"]],
        )
>>>>>>> eaad5476b40646029f8660b4dcd1b291e2ab9628
    return recs


REASON_LABEL = {
    "popularity": "Most rated movies overall, same list for everyone",
    "item_knn": "Because you liked (similarity of audiences)",
    "user_knn": "Because people with similar taste liked it, and also liked",
    "mf": "Because you liked (share of the match score from that movie)",
}

# Serving models use all available ratings. The offline evaluation notebook
# separately fits models only on each historical training split.
serving_models = {name: cls().fit(ratings) for name, cls in MODELS.items()}


def _content_fallback(profile: dict, already_recommended: set, count: int):
    """Fill short lists from the full movie catalog using genre similarity.

    This deliberately includes catalog movies with no ratings. It is a serving
    fallback, not part of the time-split collaborative-filtering evaluation.
    """
    if count <= 0:
        return []

    liked = [int(mid) for mid, score in profile.items()
             if float(score) >= POSITIVE and int(mid) in GENRE_SETS]
    liked_genres = set().union(*(GENRE_SETS[mid] for mid in liked)) if liked else set()
    candidates = []

    for movie_id in MOVIE_IDS - already_recommended - {int(x) for x in profile}:
        genres = GENRE_SETS.get(movie_id, set())
        if liked_genres and genres:
            similarity = len(liked_genres & genres) / len(liked_genres | genres)
        else:
            similarity = 0.0

        # Genre match is the primary signal. A small popularity term breaks ties
        # without preventing a never-rated catalog title from being considered.
        popularity_tiebreak = np.log1p(RATING_COUNTS.get(movie_id, 0)) / 1000.0
        score = float(similarity + popularity_tiebreak)
        reasons = []
        if similarity > 0 and liked:
            best = sorted(
                liked,
                key=lambda mid: (
                    len(genres & GENRE_SETS.get(mid, set()))
                    / max(1, len(genres | GENRE_SETS.get(mid, set()))),
                    -mid,
                ),
                reverse=True,
            )[:3]
            for mid in best:
                overlap = genres & GENRE_SETS.get(mid, set())
                union = genres | GENRE_SETS.get(mid, set())
                value = len(overlap) / len(union) if union else 0.0
                if value > 0:
                    reasons.append({"movieId": mid, "similarity": round(value, 3)})

        candidates.append({
            "movieId": int(movie_id),
            "score": score,
            "reasons": reasons,
            "source": "content_fallback",
        })

    candidates.sort(key=lambda x: (-x["score"], x["movieId"]))
    return candidates[:count]


def build_recommendations(model_name: str, profile: dict, k: int):
    model = serving_models[model_name]
    recs = model.recommend(profile, k)

    # Reserve up to two positions for genre-based recommendations when the
    # profile contains a positive preference. This makes catalog cold-start
    # items visible even when collaborative filtering can fill the whole list.
    has_positive_preference = any(float(value) >= POSITIVE for value in profile.values())
    reserve = min(2, k) if has_positive_preference else 0
    recs = recs[: max(0, k - reserve)]

    seen = {int(x) for x in profile}
    seen.update(int(r["movieId"]) for r in recs)
    missing = max(0, k - len(recs))
    fallback = _content_fallback(profile, seen, missing)
    recs.extend(fallback)
    return recs[:k], len(fallback)


app = FastAPI(title="MovieLens Recommender")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health():
    return {"status": "ok", "seed": SEED}


@app.get("/summary")
def summary():
    per_user = ratings.groupby("userId").size()
    per_movie = ratings.groupby("movieId").size()
    top = per_movie.sort_values(ascending=False).head(10)
    return {
        "n_users": int(ratings.userId.nunique()),
        "n_movies_rated": int(ratings.movieId.nunique()),
        "n_movies_catalog": int(N_CATALOG),
        "n_ratings": int(len(ratings)),
        "n_tags": int(len(tags)),
        "time_range": [str(ratings.ts.min()), str(ratings.ts.max())],
        "missing_values": {
            "ratings": int(ratings[["userId", "movieId", "rating"]].isna().sum().sum()),
            "movies": int(movies[["title", "genres"]].isna().sum().sum()),
        },
        "ratings_per_user": per_user.describe().round(2).to_dict(),
        "ratings_per_movie": per_movie.describe().round(2).to_dict(),
        "share_movies_under_5_ratings": round(float((per_movie < 5).mean()), 4),
        "rating_distribution": ratings.rating.value_counts().sort_index().to_dict(),
        "top_movies": [
            {"movieId": int(m), "title": TITLE.get(int(m)), "n_ratings": int(c)}
            for m, c in top.items()
        ],
        "top_tags": tags.tag.value_counts().head(15).to_dict(),
    }


@app.get("/search")
def search(q: str = Query(min_length=1, max_length=100), limit: int = Query(default=20, ge=1, le=50)):
    hits = movies[movies.title.str.contains(q, case=False, regex=False, na=False)].head(limit)
    return [
        {
            "movieId": int(r.movieId),
            "title": r.title,
            "genres": r.genres,
            "n_ratings": int(RATING_COUNTS.get(int(r.movieId), 0)),
        }
        for r in hits.itertuples()
    ]


class RatingIn(BaseModel):
    movieId: int = Field(gt=0)
    rating: float = Field(ge=0.5, le=5.0)

    @field_validator("rating")
    @classmethod
    def rating_uses_half_star_steps(cls, value):
        if round(value * 2) != value * 2:
            raise ValueError("Ratings must use half-star increments.")
        return value


class RecommendRequest(BaseModel):
    ratings: list[RatingIn] = Field(default_factory=list, max_length=500)
    user_id: Optional[int] = Field(default=None, gt=0)
    k: int = Field(default=10, ge=1, le=50)
    model: str = "item_knn"

    @field_validator("ratings")
    @classmethod
    def no_duplicate_movie_ids(cls, value):
        ids = [rating.movieId for rating in value]
        if len(ids) != len(set(ids)):
            raise ValueError("A movie can only appear once in the preference profile.")
        return value


@app.get("/models")
def list_models():
    return [{"id": name, "label": REASON_LABEL[name]} for name in serving_models]


@app.post("/recommend")
def recommend(req: RecommendRequest):
    if req.model not in serving_models:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{req.model}'. Use one of {list(serving_models)}",
        )

    if req.user_id is not None:
        if req.user_id not in serving_models[req.model].user_profiles:
            raise HTTPException(status_code=404, detail=f"MovieLens user {req.user_id} was not found.")
        profile = serving_models[req.model].user_profiles[req.user_id]
    else:
        profile = {r.movieId: r.rating for r in req.ratings}
        unknown = sorted(set(profile) - MOVIE_IDS)
        if unknown:
            raise HTTPException(status_code=422, detail=f"Unknown movie ID(s): {unknown[:10]}")

<<<<<<< HEAD
    recs, fallback_count = build_recommendations(req.model, profile, req.k)
    n_liked = sum(1 for value in profile.values() if value >= POSITIVE)
    return {
        "model": req.model,
        "reason_label": REASON_LABEL[req.model],
        "n_liked_used": int(n_liked),
        "n_content_fallback": int(fallback_count),
        "recommendations": decorate(recs),
    }
=======
    liked = [int(m) for m, r in profile.items() if r >= POSITIVE]
    return {
        "model": req.model,
        "reason_label": REASON_LABEL[req.model],
        "n_liked_used": len(liked),
        "recommendations": decorate(recs, liked),
    }
>>>>>>> eaad5476b40646029f8660b4dcd1b291e2ab9628
