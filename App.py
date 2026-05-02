# app.py
import os
import logging
import joblib
import requests
import numpy as np
import pandas as pd
import streamlit as st
from typing import List, Tuple

logging.basicConfig(level=logging.INFO)

# -------------------------------
# Helpers
# -------------------------------
def safe_joblib_load(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Regenerate artifacts (see notebook).")
    return joblib.load(path)

def safe_list_to_str(x):
    if isinstance(x, list):
        return ", ".join([str(i) for i in x])
    return str(x)

# -------------------------------
# Load data (cached)
# -------------------------------
@st.cache_data
def load_data() -> Tuple[pd.DataFrame, np.ndarray]:
    movies = safe_joblib_load("movies.pkl")
    similarity = safe_joblib_load("similarity.pkl")
    # Ensure expected columns exist
    if 'id' not in movies.columns:
        # try common alternatives
        if 'movie_id' in movies.columns:
            movies = movies.rename(columns={'movie_id': 'id'})
        else:
            raise KeyError("movies.pkl missing 'id' column")
    if 'title' not in movies.columns:
        # try title variants
        for c in ['title_movie', 'title_x', 'title_y']:
            if c in movies.columns:
                movies = movies.rename(columns={c: 'title'})
                break
        if 'title' not in movies.columns:
            raise KeyError("movies.pkl missing 'title' column")
    # Ensure genres column exists and is list-like
    if 'genres' not in movies.columns:
        movies['genres'] = [[] for _ in range(len(movies))]
    # Ensure release_year exists
    if 'release_year' not in movies.columns:
        movies['release_year'] = pd.to_datetime(movies.get('release_date', None), errors='coerce').dt.year
    return movies, similarity

try:
    movies, similarity = load_data()
except Exception as e:
    st.error(f"Failed to load artifacts: {e}")
    st.stop()

# -------------------------------
# TMDb Poster fetch (cached)
# -------------------------------
API_KEY = os.getenv("TMDB_API_KEY", "")

@st.cache_data
def fetch_poster(movie_id: int) -> str:
    try:
        movie_id = int(movie_id)
    except Exception:
        return "https://via.placeholder.com/500x750?text=No+Image"
    if not API_KEY:
        return "https://via.placeholder.com/500x750?text=No+API+Key"
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"
    try:
        resp = requests.get(url, timeout=6)
        resp.raise_for_status()
        data = resp.json()
        poster = data.get("poster_path")
        if poster:
            return f"https://image.tmdb.org/t/p/w500{poster}"
    except requests.RequestException:
        pass
    return "https://via.placeholder.com/500x750?text=No+Image"

# -------------------------------
# Recommendation logic
# -------------------------------
def recommend(movies_selected: List[str], top_n: int = 5):
    if not movies_selected:
        st.warning("Select at least one movie.")
        return [], [], []
    # map titles to indices safely
    title_to_idx = {t: idx for idx, t in enumerate(movies['title'].values)}
    indices = []
    for t in movies_selected:
        if t in title_to_idx:
            indices.append(title_to_idx[t])
    if not indices:
        st.warning("Selected titles not found in dataset.")
        return [], [], []
    combined = np.mean([similarity[idx] for idx in indices], axis=0)
    ranked = sorted(list(enumerate(combined)), key=lambda x: x[1], reverse=True)
    exclude = set(indices)
    recs = [r for r in ranked if r[0] not in exclude][:top_n]
    names, posters, metas = [], [], []
    for idx_score in recs:
        idx = idx_score[0]
        row = movies.iloc[idx]
        names.append(row['title'])
        # prefer 'id' column for TMDb poster; fallback to 'movie_id'
        movie_id = row.get('id') or row.get('movie_id') or None
        posters.append(fetch_poster(movie_id) if movie_id is not None else "https://via.placeholder.com/500x750?text=No+Image")
        genres = row['genres'] if isinstance(row.get('genres', []), list) else []
        metas.append({
            "year": int(row['release_year']) if pd.notna(row.get('release_year')) else "N/A",
            "rating": row.get('rating', "N/A"),
            "genres": safe_list_to_str(genres)
        })
    return names, posters, metas

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("🎬 Advanced Multi-Movie Recommender")

# Sidebar filters (safe defaults)
st.sidebar.header("Filters")
all_genres = []
for g in movies['genres'].tolist():
    if isinstance(g, list):
        all_genres.extend(g)
genre_options = sorted(set(all_genres))
genre_filter = st.sidebar.multiselect("Genre", genre_options)

min_year = int(movies['release_year'].dropna().min()) if movies['release_year'].dropna().size else 1900
max_year = int(movies['release_year'].dropna().max()) if movies['release_year'].dropna().size else 2025
year_filter = st.sidebar.slider("Release Year", min_year, max_year, (min_year, max_year))

rating_present = 'rating' in movies.columns
rating_min = float(movies['rating'].dropna().min()) if rating_present and movies['rating'].dropna().size else 0.0
rating_max = float(movies['rating'].dropna().max()) if rating_present and movies['rating'].dropna().size else 10.0
rating_filter = st.sidebar.slider("Minimum Rating", 0.0, 10.0, 0.0 if not rating_present else rating_min)

selected = st.multiselect("Select one or more movies", movies['title'].values)

if st.button("Recommend"):
    names, posters, metas = recommend(selected, top_n=6)
    # apply filters to recommendations
    filtered = []
    for n, p, m in zip(names, posters, metas):
        ok_genre = (not genre_filter) or any(g in m['genres'].split(", ") for g in genre_filter)
        ok_year = (year_filter[0] <= (m['year'] if isinstance(m['year'], int) else year_filter[1]) <= year_filter[1])
        ok_rating = (not rating_present) or (m['rating'] == "N/A") or (float(m['rating']) >= rating_filter)
        if ok_genre and ok_year and ok_rating:
            filtered.append((n, p, m))
    if not filtered:
        st.info("No recommendations passed the filters. Try relaxing filters.")
    else:
        # display in rows of up to 3
        for i in range(0, len(filtered), 3):
            cols = st.columns(3)
            for j, col in enumerate(cols):
                if i + j < len(filtered):
                    n, p, m = filtered[i + j]
                    with col:
                        st.image(p, width=200)
                        st.markdown(f"**{n}**")
                        st.caption(f"Year: {m['year']} | Rating: {m['rating']} | Genres: {m['genres']}")
