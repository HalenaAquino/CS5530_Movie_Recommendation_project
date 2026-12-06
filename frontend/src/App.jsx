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

/* ---------- small helpers ---------- */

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
          <span className="bar-value">{d[valueKey]}</span>
        </li>
      ))}
    </ul>
  );
}

function Status({ loading, error }) {
  if (error) return <p className="error">{error}. Is the backend running on {API}?</p>;
  if (loading) return <p className="muted">Loading…</p>;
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

  return (
    <>
      <section className="stats">
        <div><strong>{data.n_users}</strong> users</div>
        <div><strong>{data.n_movies_rated}</strong> movies rated</div>
        <div><strong>{data.n_movies_catalog}</strong> movies in catalog</div>
        <div><strong>{data.n_ratings.toLocaleString()}</strong> ratings</div>
        <div><strong>{data.n_tags.toLocaleString()}</strong> tags</div>
      </section>
      <p className="muted">
        Ratings span {data.time_range[0].slice(0, 10)} to {data.time_range[1].slice(0, 10)}.
        {" "}{(data.share_movies_under_5_ratings * 100).toFixed(0)}% of rated movies have fewer than 5 ratings.
        {" "}Median ratings per user: {data.ratings_per_user["50%"]}; per movie: {data.ratings_per_movie["50%"]}.
      </p>
      <div className="grid">
        <section>
          <h3>Rating distribution</h3>
          <BarList data={ratingDist} labelKey="rating" valueKey="count" />
        </section>
        <section>
          <h3>Most-rated movies</h3>
          <BarList data={data.top_movies} labelKey="title" valueKey="n_ratings" />
        </section>
        <section>
          <h3>Most common tags</h3>
          <BarList data={tagList} labelKey="tag" valueKey="count" />
        </section>
      </div>
    </>
  );
}

/* ---------- recommendation workflows ---------- */

function Recommend() {
  const [mode, setMode] = useState("new");
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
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

  return (
    <div>
      <section>
        <h3>Who are we recommending for?</h3>
        <div className="row">
          <button type="button" className={mode === "new" ? "tab active" : "tab"}
            onClick={() => { setMode("new"); setRecs(null); setError(null); }}>
            New user
          </button>
          <button type="button" className={mode === "existing" ? "tab active" : "tab"}
            onClick={() => { setMode("existing"); setRecs(null); setError(null); }}>
            Existing MovieLens user
          </button>
        </div>
      </section>

      <div className="grid two">
        <section>
          {mode === "new" ? (
            <>
              <h3>Tell us what you like</h3>
              <form onSubmit={search} className="row">
                <input value={query} onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search a title, e.g. Matrix" />
                <button type="submit">Search</button>
              </form>
              <ul className="list">
                {results.map((m) => (
                  <li key={m.movieId}>
                    <span>{m.title} <small>{m.genres}</small></span>
                    <button type="button" className="ghost" onClick={() => addRating(m)}>Add</button>
                  </li>
                ))}
              </ul>
              <h3>Your ratings</h3>
              {myRatings.length === 0 && <p className="muted">Search and add movies you have seen.</p>}
              <ul className="list">
                {myRatings.map((r) => (
                  <li key={r.movieId}>
                    <span>{r.title}</span>
                    <span className="row">
                      <select value={r.rating} onChange={(e) => setRating(r.movieId, Number(e.target.value))}>
                        {[0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5].map((v) => <option key={v} value={v}>{v}</option>)}
                      </select>
                      <button type="button" className="ghost" onClick={() => removeRating(r.movieId)}>Remove</button>
                    </span>
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <>
              <h3>Look up an existing user</h3>
              <p className="muted">
                Enter a MovieLens user ID from the dataset. The recommender uses that user's
                historical ratings; you do not need to enter a new preference profile.
              </p>
              <form onSubmit={getRecs} className="row">
                <input inputMode="numeric" value={userId}
                  onChange={(e) => setUserId(e.target.value)} placeholder="MovieLens user ID" />
                <button type="submit" disabled={loading}>Use user</button>
              </form>
            </>
          )}

          <label className="row">
            Model{" "}
            <select value={model} onChange={(e) => setModel(e.target.value)}>
              <option value="item_knn">Item-to-item (similar movies)</option>
              <option value="user_knn">User-to-user (similar people)</option>
              <option value="mf">Matrix factorization</option>
              <option value="popularity">Popularity baseline</option>
            </select>
          </label>
          {mode === "new" && (
            <button type="button" disabled={loading || myRatings.length === 0} onClick={getRecs}>
              Recommend movies
            </button>
          )}
          {loading && <p className="muted">Generating recommendations…</p>}
          {error && <p className="error">{error}</p>}
        </section>

        <section>
          <h3>Recommendations</h3>
          {!recs && <p className="muted">Results appear here with the reasons behind each one.</p>}
          {recs && (
            <>
              <p className="muted">
                {mode === "existing" ? `MovieLens user ${userId}. ` : ""}
                Based on {recs.n_liked_used} movie(s) rated 4 or higher.
                {recs.n_content_fallback > 0 &&
                  ` ${recs.n_content_fallback} recommendation(s) were added using movie-genre similarity to handle sparse history or catalog cold-start.`}
              </p>
              <ol className="recs">
                {recs.recommendations.map((r) => (
                  <li key={r.movieId}>
                    <strong>{r.title}</strong>
                    <small>{r.genres}</small>
                    {r.source === "content_fallback" && <small>Genre-based fallback</small>}
                    {r.tags?.length > 0 && <div className="tags">{r.tags.map((t) => <span key={t}>{t}</span>)}</div>}
                    {r.reasons?.length > 0 && (
                      <div className="why">
                        {r.source === "content_fallback" ? "Genre match with" : `${recs.reason_label}: `}
                        {r.reasons.map((x) => `${x.title} (${x.similarity})`).join(", ")}
                      </div>
                    )}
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
      <header>
        <h1>Movie recommender</h1>
        <nav>
          {TABS.map(([id, label]) => (
            <button type="button" key={id}
              className={tab === id ? "tab active" : "tab"} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
      </header>
      <Active />
    </main>
  );
}
