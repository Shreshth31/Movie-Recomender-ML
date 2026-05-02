# Movie Recommender ML

A Streamlit app that recommends movies using a content-based similarity model built from the TMDB 5000 dataset. Pick one or more movies and the app returns the most similar titles, with posters fetched from TMDB.

## Features

- Multi-movie selection (averages similarity vectors across picks)
- Sidebar filters for genre, release year, and minimum rating
- Poster art via TMDB API

## Running the app

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install streamlit scikit-learn pandas numpy joblib requests
```

You need a TMDB API key. Get one at https://www.themoviedb.org/settings/api and set it before launch:

```bash
# PowerShell
$env:TMDB_API_KEY = "your_key_here"
streamlit run App.py
```

```bash
# bash
export TMDB_API_KEY="your_key_here"
streamlit run App.py
```

## Files

- `App.py` — Streamlit UI and recommendation logic
- `movie.ipynb` — data prep, vectorization, and similarity computation
- `tmdb_5000_movies.csv`, `tmdb_5000_credits.csv` — source data (Git LFS)
- `movies.pkl`, `similarity.pkl`, `tfidf.pkl`, `reduced_vectors.pkl` — artifacts (Git LFS)

## Note on large files

`similarity.pkl` is ~175 MB. The dataset and all artifacts are stored via Git LFS. After cloning:

```bash
git lfs install
git lfs pull
```
