# Movie Recommendations for New and Existing Users

CS5530 Graduate Principles of Data Science, Project 16.

**Main question:** can a recommender suggest relevant and varied movies without showing only popular titles, and without failing for new users?

The project compares a popularity baseline with three collaborative models on MovieLens Latest Small:

| Model | Code | Role |
|---|---|---|
| Popularity | `Popularity` | Baseline: the most rated movies in the training data, the same list for everyone |
| Item-to-item kNN | `ItemKNN` | Cosine similarity between movies, based on which users liked both |
| User-to-user kNN | `UserKNN` | Finds the 50 users whose liked movies overlap most with the profile and recommends what they liked |
| Matrix factorization | `MatrixFactorization` | Implicit-feedback ALS on "liked" ratings, with fold-in for new users |

A rating of 4.0 or higher counts as "liked". All models are in `recsys/models.py`. Each model returns its recommendations together with the user's ratings that influenced each one, and the web app shows those ratings.

---

## Repository layout

```
scripts/get_data.py        Downloads MovieLens Latest Small into data_raw/ and records the access date
data_raw/                  movies.csv, ratings.csv, tags.csv, links.csv and DATA_SOURCE.json
backend/data.py            load_data(): reads the CSVs and adds date, year, genre_list and normalized tags
backend/main.py            FastAPI app that serves the recommendations
recsys/models.py           Popularity, ItemKNN, UserKNN, MatrixFactorization
recsys/split.py            Time-based train / validation / test split
recsys/evaluate.py         Recall, NDCG, hit rate, catalog metrics and bootstrap intervals
recsys/generate_report.py  Data-quality checks (written to reports/data_quality.json)
notebooks/01_eda.ipynb     Data dictionary, usage terms, quality checks, first look at the data, leakage rules
notebooks/02_evaluation.ipynb   Split, validation, test, tuning
notebooks/03_cold_start_and_catalog_analysis.ipynb   New users and movies, coverage, novelty, diversity, paired comparisons
frontend/                  React (Vite) preference screen
tests/test_models.py       pytest checks on the models
reports/                   Figures and tables produced by the notebooks
```

---

## Setup

### Requirements
- Python 3.10 or newer (the project was developed on 3.14)
- Node.js `^20.19.0` or `>=22.12.0` (required by Vite 8), only for the web app

### 1. Python environment
From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Data
The CSV files are already in `data_raw/`. To download them again and check the row counts:

```bash
python scripts/get_data.py          # downloads only if a file is missing
python scripts/get_data.py --force  # always downloads again and updates the access date
```

The script writes `data_raw/DATA_SOURCE.json` with the URL, the access date and the row counts. The expected counts are 9,742 movies, 100,836 ratings and 3,683 tags.

### 3. Notebooks
Run them in order, each from top to bottom. They work from the repository root or from `notebooks/`.

```bash
jupyter notebook
```

1. `01_eda.ipynb`: data dictionary, usage terms, quality checks and the first look at the data. Writes `reports/data_quality.json` and `reports/figures/*.png`.
2. `02_evaluation.ipynb`: time split, validation and test results, and tuning. Tuning runs 27 matrix factorization settings and takes about a minute.
3. `03_cold_start_and_catalog_analysis.ipynb`: new users and new movies, catalog metrics and paired comparisons. Writes the CSV tables in `reports/`.

### 4. Tests
```bash
pytest
```
The tests check that no model recommends a movie the user has already rated, that lists contain no duplicates, that new-user profiles and empty profiles work, that models only recommend movies from their training data, and that every explanation comes from the user's own ratings.

### 5. Web app
Start the API from the repository root:

```bash
uvicorn backend.main:app --reload --port 8000
```

All four models are fitted when the API starts, which takes a few seconds. Then, in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The API only accepts browser requests from that address (see the CORS setting in `backend/main.py`).

**Using it:** search for movies you have seen, add them, set a rating for each and choose a model. Each recommendation shows its genres, its most common tags, and the movies you rated that had the most influence on it. With no movie rated 4 or higher, every model falls back to the popularity list.

**API endpoints:** `GET /health`, `GET /summary`, `GET /search?q=...`, `GET /models`, `POST /recommend`. `/recommend` takes either `ratings` (a new user's preference screen) or `user_id` (an existing MovieLens user), plus `model` and `k`.

## Data and license

**Data:** MovieLens Latest Small from GroupLens Research, University of Minnesota: https://grouplens.org/datasets/movielens/latest/. It contains 100,836 ratings and 3,683 tags from 610 users, covering 9,742 movies, collected between 1996 and 2018. The full data dictionary is in `notebooks/01_eda.ipynb`.

**Usage terms.** This is a short summary; the binding text is in the [dataset README](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html).
- Research use only. Commercial use needs permission from GroupLens.
- No claim of endorsement by the University of Minnesota or GroupLens.
- The data may be redistributed, including transformed versions, only under the same license. This repository includes the CSVs in `data_raw/`, so that license applies to them.
- Cite: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872

