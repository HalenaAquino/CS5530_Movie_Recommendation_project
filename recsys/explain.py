# Tag-based explanations for the preference screen.
#
# The recommenders use ratings only. Tags do not change the scores; they are used
# here to explain a recommendation: which tags the recommended movie shares with
# the movies the user liked.

# Tags that describe the tagger's own list rather than the movie.
NON_DESCRIPTIVE_TAGS = {"in netflix queue"}


def build_tag_index(tags):
    """Return {movieId: {tag: number of distinct users who applied it}}.

    ``tags`` needs the columns userId, movieId and tag. Tags are lowercased and
    stripped here, so raw or already normalized tags both work.
    """
    clean = tags[["userId", "movieId", "tag"]].dropna().copy()
    clean["tag"] = clean["tag"].astype(str).str.lower().str.strip()
    clean = clean[(clean["tag"] != "") & ~clean["tag"].isin(NON_DESCRIPTIVE_TAGS)]
    counts = clean.groupby(["movieId", "tag"])["userId"].nunique()

    index = {}
    for (movie_id, tag), n_users in counts.items():
        index.setdefault(int(movie_id), {})[tag] = int(n_users)
    return index


def top_tags(movie_id, tag_index, n=3):
    """The n tags applied to a movie by the most users (ties broken alphabetically)."""
    movie_tags = tag_index.get(int(movie_id), {})
    return [t for t, _ in sorted(movie_tags.items(), key=lambda x: (-x[1], x[0]))[:n]]


def shared_tags(movie_id, liked_ids, tag_index, titles=None,
                prefer=(), max_tags=3, max_movies=2):
    """Tags that ``movie_id`` shares with the liked movies.

    Returns up to ``max_tags`` items like
    {"tag": "atmospheric", "movies": [{"movieId": 2571, "title": "Matrix, The (1999)"}]}.
    Tags shared with more liked movies come first, then tags applied to the
    recommended movie by more users. Within a tag, liked movies listed in
    ``prefer`` (for example the model's reasons) are shown first.
    """
    titles = titles or {}
    movie_id = int(movie_id)
    rec_tags = tag_index.get(movie_id, {})
    if not rec_tags:
        return []

    prefer = [int(m) for m in prefer]
    rank = {m: i for i, m in enumerate(prefer)}
    matches = {}
    for liked in dict.fromkeys(int(m) for m in liked_ids):
        if liked == movie_id:
            continue
        for tag in tag_index.get(liked, {}):
            if tag in rec_tags:
                matches.setdefault(tag, []).append(liked)

    ordered = sorted(matches, key=lambda t: (-len(matches[t]), -rec_tags[t], t))
    out = []
    for tag in ordered[:max_tags]:
        movies = sorted(matches[tag], key=lambda m: (rank.get(m, len(rank)), m))
        out.append({
            "tag": tag,
            "n_liked_movies": len(matches[tag]),
            "movies": [{"movieId": m, "title": titles.get(m)} for m in movies[:max_movies]],
        })
    return out
