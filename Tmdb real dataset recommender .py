"""
Content-Based Movie Recommender — Real TMDB 5000 Dataset
=============================================================
Run this in the SAME folder as:
    tmdb_5000_movies.csv
    tmdb_5000_credits.csv

(Get them from: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

Pipeline is identical to the earlier sample-data version — the only new
part is parsing TMDB's stringified-JSON columns (genres, keywords, cast, crew)
into plain text before building the "tags" column.
"""

import ast
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. LOAD & MERGE
# ---------------------------------------------------------------------------
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

# credits.csv uses "movie_id" + "title"; movies.csv uses "id" + "title".
# Merge on title (standard approach for this dataset) — drop the duplicate
# title column credits brings along.
credits = credits.rename(columns={"movie_id": "id"})
movies = movies.merge(credits[["id", "cast", "crew"]], on="id", how="left")

# Keep only what we need
movies = movies[["id", "title", "genres", "keywords", "overview", "cast", "crew"]].copy()
movies = movies.dropna(subset=["overview"]).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 2. PARSE THE STRINGIFIED-JSON COLUMNS
# ---------------------------------------------------------------------------
def safe_literal_eval(x):
    try:
        return ast.literal_eval(x) if isinstance(x, str) else []
    except (ValueError, SyntaxError):
        return []


def extract_names(json_list, limit=None):
    """Pulls out the 'name' field from a list of dicts like [{'id':.., 'name':'Action'}, ...]"""
    parsed = safe_literal_eval(json_list)
    names = [d.get("name", "") for d in parsed if isinstance(d, dict)]
    if limit:
        names = names[:limit]
    return [n.replace(" ", "") for n in names]  # collapse multi-word names into single tokens


def extract_director(crew_json):
    parsed = safe_literal_eval(crew_json)
    for member in parsed:
        if isinstance(member, dict) and member.get("job") == "Director":
            return member.get("name", "").replace(" ", "")
    return ""


movies["genre_tokens"] = movies["genres"].apply(lambda x: extract_names(x))
movies["keyword_tokens"] = movies["keywords"].apply(lambda x: extract_names(x))
movies["cast_tokens"] = movies["cast"].apply(lambda x: extract_names(x, limit=5))  # top 5 billed actors
movies["director_token"] = movies["crew"].apply(extract_director)

# ---------------------------------------------------------------------------
# 3. BUILD THE "tags" COLUMN
# ---------------------------------------------------------------------------
def build_tags(row):
    parts = (
        row["genre_tokens"]
        + row["keyword_tokens"]
        + row["cast_tokens"]
        + [row["director_token"]] * 2   # weight director a bit more, same trick as before
        + row["overview"].split()
    )
    return " ".join(parts)

movies["tags"] = movies.apply(build_tags, axis=1).str.lower()

# ---------------------------------------------------------------------------
# 4. TF-IDF + COSINE SIMILARITY
# ---------------------------------------------------------------------------
tfidf = TfidfVectorizer(stop_words="english", max_features=10000)
tag_vectors = tfidf.fit_transform(movies["tags"])
similarity_matrix = cosine_similarity(tag_vectors)

# Handle duplicate titles by keeping the first occurrence's index
title_to_index = pd.Series(movies.index, index=movies["title"].str.lower())
title_to_index = title_to_index[~title_to_index.index.duplicated(keep="first")]


# ---------------------------------------------------------------------------
# 5. RECOMMEND FUNCTION
# ---------------------------------------------------------------------------
def recommend(title: str, top_n: int = 5):
    key = title.lower().strip()
    if key not in title_to_index:
        print(f"'{title}' not found.")
        close = movies[movies["title"].str.lower().str.contains(key, na=False)]["title"].tolist()
        if close:
            print(f"Did you mean: {', '.join(close[:5])}?")
        return []

    idx = title_to_index[key]
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]
    return movies.iloc[[i for i, _ in scores]]["title"].tolist()


# ---------------------------------------------------------------------------
# 6. TEST
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Loaded {len(movies)} movies.\n")
    for t in ["The Dark Knight", "Inception", "Avatar", "The Avengers", "Titanic"]:
        print(f"Because you watched '{t}':")
        for i, r in enumerate(recommend(t, top_n=5), start=1):
            print(f"  {i}. {r}")
        print()