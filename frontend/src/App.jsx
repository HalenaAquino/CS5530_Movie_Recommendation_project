import { useEffect, useState } from "react";
import "./App.css";

const API = "http://localhost:8000";

async function api(path, options) {
  const res = await fetch(API + path, options);
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = payload.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${res.status})`);
  }
  return payload;
}

/* ---------- icons (inline SVG, no extra dependencies) ---------- */

const paths = {
  film: "M4 4h16v16H4zM4 9h16M4 15h16M9 4v16M15 4v16",
  search: "M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16zM21 21l-4.3-4.3",
  users: "M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM22 21v-2a4 4 0 0 0-3-3.9M16 3.1a4 4 0 0 1 0 7.8",
  star: "M12 2l3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.8 5.8 21l1.2-6.8-5-4.9 6.9-1z",
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  tag: "M20.6 13.4l-7.2 7.2a2 2 0 0 1-2.8 0L2 12V2h10l8.6 8.6a2 2 0 0 1 0 2.8zM7 7h.01",
  sparkle: "M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9zM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z",
};

function Icon({ name, fill = "none" }) {
  return (
    <svg viewBox="0 0 24 24" fill={fill} stroke="currentColor" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={paths[name]} />
    </svg>
  );
}

/* ---------- small helpers ---------- */

function splitTitle(raw = "") {
  const m = raw.match(/^(.*?)\s*\((\d{4})\)\s*$/);
  return m ? { name: m[1], year: m[2] } : { name: raw, year: null };
}

function genreList(genres = "") {
  return genres.split("|").filter((g) => g && g !== "(no genres listed)");
}

function MovieTitle({ title, className = "movie-title" }) {
  const { name, year } = splitTitle(title);
  return (
    <span className={className}>
      {name}
      {year && <span className="movie-year">{year}</span>}
    </span>
  );
}

function Genres({ genres }) {
  const list = genreList(genres);
  if (!list.length) return null;
  return <div className="chips">{list.map((g) => <span className="chip" key={g}>{g}</span>)}</div>;
}

function Empty({ icon = "film", title, children, compact }) {
  return (
    <div className={compact ? "empty compact" : "empty"}>
      <Icon name={icon} />
      {title && <strong>{title}</strong>}
      <p>{children}</p>
    </div>
  );
}

function StarRating({ value, onChange }) {
  return (
    <span className="stars" role="group" aria-label={`Rating: ${value} out of 5`}>
      <span className="stars-track">
        {[1, 2, 3, 4, 5].map((n) => {
          const fillPct = Math.max(0, Math.min(1, value - (n - 1))) * 100;
          return (
            <span className="star" key={n}>
              <Icon name="star" />
              <span className="fill" style={{ width: `${fillPct}%` }}>
                <span style={{ display: "block", width: 20, height: 20 }}>
                  <Icon name="star" fill="currentColor" />
                </span>
              </span>
              <button type="button" className="hit left" aria-label={`${n - 0.5} stars`}
                onClick={() => onChange(n - 0.5)} />
              <button type="button" className="hit right" aria-label={`${n} stars`}
                onClick={() => onChange(n)} />
            </span>
          );
        })}
      </span>
      <span className="rating-num">{value.toFixed(1)}</span>
    </span>
  );
}

function BarList({ data, labelKey, valueKey }) {
  if (!data?.length) return <p className="muted">No data available.</p>;
  const max = Math.max(...data.map((d) => Number(d[valueKey]) || 0), 1);
  return (
    <ul className="bars">
      {data.map((d) => (
        <li key={d[labelKey]}>
          <span className="bar-label" title={d[labelKey]}>{d[labelKey]}</span>
          <span className="bar-track">
            <span className="bar-fill" style={{ width: `${((Number(d[valueKey]) || 0) / max) * 100}%` }} />
          </span>
          <span className="bar-value">{Number(d[valueKey]).toLocaleString()}</span>
        </li>
      ))}
    </ul>
  );
}

function Status({ loading, error }) {
  if (error) return <p className="error">{error}. Is the backend running on {API}?</p>;
  if (loading) {
    return (
      <div className="skeleton" aria-busy="true" aria-label="Loading">
        <div className="sk" /><div className="sk" /><div className="sk" />
      </div>
    );
  }
  return null;
}

function useFetch(path) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    let active = true;
    api(path).then((value) => { if (active) setData(value); })
      .catch((e) => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [path]);
  return { data, error, loading: !data && !error };
}

/* ---------- data overview ---------- */

function Overview() {
  const { data, error, loading } = useFetch("/summary");
  if (!data) return <Status loading={loading} error={error} />;

  const ratingDist = Object.entries(data.rating_distribution || {}).map(([rating, count]) => ({ rating, count }));
  const tagList = Object.entries(data.top_tags || {}).map(([tag, count]) => ({ tag, count }));

  const stats = [
    ["users", data.n_users, "Users"],
    ["film", data.n_movies_rated, "Movies rated"],
    ["grid", data.n_movies_catalog, "Movies in catalog"],
    ["star", data.n_ratings, "Ratings"],
    ["tag", data.n_tags, "Tags"],
  ];

  return (
    <>
      <section className="stats">
        {stats.map(([icon, value, label]) => (
          <div className="stat" key={label}>
            <span className="stat-icon"><Icon name={icon} /></span>
            <strong>{Number(value).toLocaleString()}</strong>
            <span className="label">{label}</span>
          </div>
        ))}
      </section>
      <p className="overview-note">
        Ratings span <b>{data.time_range[0].slice(0, 10)}</b> to <b>{data.time_range[1].slice(0, 10)}</b>.
        {" "}<b>{(data.share_movies_under_5_ratings * 100).toFixed(0)}%</b> of rated movies have fewer than 5 ratings.
        {" "}Median ratings per user: <b>{data.ratings_per_user["50%"]}</b>; per movie: <b>{data.ratings_per_movie["50%"]}</b>.
      </p>
      <div className="grid">
        <section className="card">
          <div className="card-head"><h3>Rating distribution</h3></div>
          <BarList data={ratingDist} labelKey="rating" valueKey="count" />
        </section>
        <section className="card">
          <div className="card-head"><h3>Most-rated movies</h3></div>
          <BarList data={data.top_movies} labelKey="title" valueKey="n_ratings" />
        </section>
        <section className="card">
          <div className="card-head"><h3>Most common tags</h3></div>
          <BarList data={tagList} labelKey="tag" valueKey="count" />
        </section>
      </div>
    </>
  );
}

/* ---------- recommendation workflows ---------- */

const MODEL_OPTIONS = [
  ["item_knn", "Item-to-item", "Movies similar to what you liked"],
  ["user_knn", "User-to-user", "What similar people enjoyed"],
  ["mf", "Matrix factorization", "Learned latent taste factors"],
  ["popularity", "Popularity", "Most-rated movies overall"],
];

function Recommend() {
  const [mode, setMode] = useState("new");
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [searched, setSearched] = useState(false);
  const [myRatings, setMyRatings] = useState([]);
  const [userId, setUserId] = useState("");
  const [recs, setRecs] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const [model, setModel] = useState("item_knn");

  async function search(e) {
    e.preventDefault();
    if (!query.trim()) return;
    try {
      setResults(await api(`/search?q=${encodeURIComponent(query)}&limit=20`));
      setSearched(true);
      setError(null);
    } catch (err) { setError(err.message); }
  }

  function addRating(movie) {
    setMyRatings((prev) =>
      prev.some((r) => r.movieId === movie.movieId) ? prev : [...prev, { ...movie, rating: 5 }]
    );
  }
  function setRating(id, rating) {
    setMyRatings((prev) => prev.map((r) => (r.movieId === id ? { ...r, rating } : r)));
  }
  function removeRating(id) {
    setMyRatings((prev) => prev.filter((r) => r.movieId !== id));
  }

  async function getRecs(e) {
    e?.preventDefault();
    if (mode === "new" && myRatings.length === 0) {
      setError("Add at least one movie rating first.");
      return;
    }
    if (mode === "existing" && (!userId.trim() || !/^\d+$/.test(userId.trim()))) {
      setError("Enter a valid numeric MovieLens user ID.");
      return;
    }
    const body = mode === "existing"
      ? { user_id: Number(userId), k: 10, model }
      : {
          k: 10,
          model,
          ratings: myRatings.map((r) => ({ movieId: r.movieId, rating: r.rating })),
        };
    setLoading(true);
    setError(null);
    setRecs(null);
    try {
      setRecs(await api("/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const switchMode = (m) => { setMode(m); setRecs(null); setError(null); };

  return (
    <div>
      <div className="grid two">
        {/* ---------- input column ---------- */}
        <section className="card">
          <div className="segmented" role="tablist" aria-label="Recommendation target">
            <button type="button" role="tab" aria-selected={mode === "new"}
              className={mode === "new" ? "tab active" : "tab"} onClick={() => switchMode("new")}>
              New user
            </button>
            <button type="button" role="tab" aria-selected={mode === "existing"}
              className={mode === "existing" ? "tab active" : "tab"} onClick={() => switchMode("existing")}>
              Existing MovieLens user
            </button>
          </div>

          {mode === "new" ? (
            <>
              <div className="card-head"><h3>Tell us what you like</h3></div>
              <form onSubmit={search} className="row">
                <label className="field">
                  <Icon name="search" />
                  <input value={query} onChange={(e) => setQuery(e.target.value)}
                    placeholder="Search a title, e.g. Matrix" aria-label="Search movies" />
                </label>
                <button type="submit">Search</button>
              </form>

              {searched && results.length === 0 && (
                <div style={{ marginTop: 12 }}>
                  <Empty compact icon="search" title="No matches">Try a shorter or different title.</Empty>
                </div>
              )}
              {results.length > 0 && (
                <ul className="list scroll" style={{ marginTop: 10 }}>
                  {results.map((m) => {
                    const added = myRatings.some((r) => r.movieId === m.movieId);
                    return (
                      <li key={m.movieId}>
                        <span className="movie-main">
                          <MovieTitle title={m.title} />
                          <Genres genres={m.genres} />
                        </span>
                        <button type="button" className={added ? "ghost added" : "ghost"}
                          disabled={added} onClick={() => addRating(m)}>
                          {added ? "✓ Added" : "+ Add"}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}

              <div className="sub-head">
                <h3>Your ratings</h3>
                {myRatings.length > 0 && <span className="count-pill">{myRatings.length}</span>}
              </div>
              {myRatings.length === 0 ? (
                <Empty compact icon="star">Search and add movies you have seen.</Empty>
              ) : (
                <ul className="list">
                  {myRatings.map((r) => (
                    <li key={r.movieId}>
                      <MovieTitle title={r.title} />
                      <span className="row">
                        <StarRating value={r.rating} onChange={(v) => setRating(r.movieId, v)} />
                        <button type="button" className="ghost danger" aria-label={`Remove ${r.title}`}
                          onClick={() => removeRating(r.movieId)}>✕</button>
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </>
          ) : (
            <>
              <div className="card-head"><h3>Look up an existing user</h3></div>
              <p className="muted" style={{ marginBottom: 14 }}>
                Enter a MovieLens user ID from the dataset. The recommender uses that user's
                historical ratings; you do not need to enter a new preference profile.
              </p>
              <form onSubmit={getRecs} className="row">
                <input inputMode="numeric" value={userId} aria-label="MovieLens user ID"
                  onChange={(e) => setUserId(e.target.value)} placeholder="MovieLens user ID" />
                <button type="submit" disabled={loading}>Use user</button>
              </form>
            </>
          )}

          <div className="sub-head"><h3>Model</h3></div>
          <div className="model-picker" role="radiogroup" aria-label="Recommendation model">
            {MODEL_OPTIONS.map(([id, label, desc]) => (
              <button type="button" key={id} role="radio" aria-checked={model === id}
                className={model === id ? "model-option selected" : "model-option"}
                onClick={() => setModel(id)}>
                <strong>{label}</strong>
                <span>{desc}</span>
              </button>
            ))}
          </div>

          {mode === "new" && (
            <button type="button" className="cta" disabled={loading || myRatings.length === 0} onClick={getRecs}>
              {loading ? <><span className="spinner" />Generating…</> : "Recommend movies"}
            </button>
          )}
          {error && <p className="error" role="alert">{error}</p>}
        </section>

        {/* ---------- results column ---------- */}
        <section className="card">
          <div className="card-head">
            <h3>Now showing</h3>
            {recs && <span className="count-pill">{recs.recommendations.length}</span>}
          </div>

          {loading && <Status loading />}
          {!recs && !loading && (
            <Empty icon="film" title="The screen is dark">
              Your picks will appear here with the reasons behind each one.
            </Empty>
          )}
          {recs && (
            <>
              <p className="summary-note">
                {mode === "existing" ? `MovieLens user ${userId}. ` : ""}
                Based on {recs.n_liked_used} movie(s) rated 4 or higher.
                {recs.n_content_fallback > 0 &&
                  ` ${recs.n_content_fallback} recommendation(s) were added using movie-genre similarity to handle sparse history or catalog cold-start.`}
              </p>
              <ol className="recs">
                {recs.recommendations.map((r, i) => (
                  <li key={r.movieId} className="rec-card" style={{ animationDelay: `${i * 40}ms` }}>
                    <span className="rank"><small>No.</small>{i + 1}</span>
                    <div className="rec-body">
                      <div className="rec-top">
                        <MovieTitle title={r.title} className="rec-title" />
                        {r.source === "content_fallback" && <span className="badge">Genre-based</span>}
                      </div>
                      <Genres genres={r.genres} />
                      {r.tags?.length > 0 && (
                        <div className="chips">{r.tags.map((t) => <span className="chip tag" key={t}>#{t}</span>)}</div>
                      )}
                      {r.reasons?.length > 0 && (
                        <div className="why">
                          <span className="why-label">
                            {r.source === "content_fallback" ? "Genre match with" : recs.reason_label}
                          </span>
                          <span className="why-list">
                            {r.reasons.map((x) => (
                              <span className="why-item" key={x.movieId}>
                                {splitTitle(x.title).name} <em>{x.similarity}</em>
                              </span>
                            ))}
                          </span>
                        </div>
                      )}
                    </div>
                  </li>
                ))}
              </ol>
            </>
          )}
        </section>
      </div>
    </div>
  );
}

/* ---------- app shell ---------- */

const TABS = [
  ["recommend", "Recommend", Recommend],
  ["overview", "Data overview", Overview],
];

export default function App() {
  const [tab, setTab] = useState("recommend");
  const Active = TABS.find((t) => t[0] === tab)[2];

  return (
    <main>
      <header className="site-header">
        <div className="brand">
          <span className="brand-mark"><Icon name="film" /></span>
          <div>
            <h1>CineMatch</h1>
            <p>Now showing</p>
          </div>
        </div>
        <nav className="tabs" aria-label="Sections">
          {TABS.map(([id, label]) => (
            <button type="button" key={id}
              className={tab === id ? "tab active" : "tab"} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
      </header>

      {tab === "recommend" && (
        <section className="hero">
          <span className="hero-eyebrow">Tonight's feature</span>
          <h2>Find your next <span>favorite movie</span></h2>
          <p>
            Rate a few films you've watched, or look up an existing MovieLens user,
            and compare four recommendation models side by side.
          </p>
          <div className="filmstrip" aria-hidden="true" />
        </section>
      )}
      {tab === "overview" && (
        <section className="hero">
          <span className="hero-eyebrow">Behind the scenes</span>
          <h2>The data behind <span>the picks</span></h2>
          <p>A snapshot of the MovieLens ratings, movies and tags that power the recommenders.</p>
          <div className="filmstrip" aria-hidden="true" />
        </section>
      )}

      <Active />

      <footer className="site-footer">CS5530 Movie Recommendation Project</footer>
    </main>
  );
}
