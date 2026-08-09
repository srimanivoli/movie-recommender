"""
Streamlit App — Content-Based Movie Recommender (TMDB 5000 Dataset)
=======================================================================
Run with:
    streamlit run app.py

Must be in the SAME folder as:
    tmdb_5000_movies.csv
    tmdb_5000_credits.csv

Tabs:
  1. Recommend           - original TF-IDF + cosine similarity engine (unchanged logic)
  2. Time-Based Finder    - "I have only X minutes"
  3. Mood / Situation     - genre mapped to a mood/situation
  4. Group Picker         - 2-5 people, compatibility scoring
  5. Surprise Me          - random high-quality pick, session-deduped
  6. Movie Roulette       - filtered random spin with animation
  7. Movie Challenge      - a daily-style challenge + matching movie
  8. I'm Too Tired        - zero-effort easy-watch picks
"""

import ast
import random
import time

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# ---------------------------------------------------------------------------
# THEME SYSTEM (Dark Mode / Light Mode)
# ---------------------------------------------------------------------------
# Nothing below touches the recommendation logic — it only controls colors.
THEMES = {
    "dark": {
        "bg": "#0e1117",
        "secondary_bg": "#1c1f26",
        "sidebar_bg": "#12151c",
        "card_bg": "#1a1d24",
        "text": "#f5f5f7",
        "secondary_text": "#a3a8b8",
        "accent": "#ff4b6e",
        "accent_hover": "#ff6b87",
        "border": "#2b2f3a",
        "input_bg": "#1c1f26",
        "shadow": "rgba(0, 0, 0, 0.45)",
    },
    "light": {
        "bg": "#f7f8fa",
        "secondary_bg": "#ffffff",
        "sidebar_bg": "#ffffff",
        "card_bg": "#ffffff",
        "text": "#1a1c22",
        "secondary_text": "#5f6470",
        "accent": "#ff4b6e",
        "accent_hover": "#e63e5f",
        "border": "#e3e5ea",
        "input_bg": "#ffffff",
        "shadow": "rgba(0, 0, 0, 0.08)",
    },
}


def inject_theme_css(theme_name: str):
    t = THEMES[theme_name]
    st.markdown(
        f"""
        <style>
        :root {{
            --primary-color: {t['accent']};
            --background-color: {t['bg']};
            --secondary-background-color: {t['secondary_bg']};
            --text-color: {t['text']};
        }}

        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: {t['bg']};
            color: {t['text']};
        }}
        [data-testid="stHeader"] {{ background-color: transparent; }}

        [data-testid="stSidebar"] {{
            background-color: {t['sidebar_bg']};
            border-right: 1px solid {t['border']};
        }}
        [data-testid="stSidebar"] * {{ color: {t['text']} !important; }}

        h1, h2, h3, h4, h5, h6, p, span, label, .stMarkdown {{ color: {t['text']}; }}
        [data-testid="stCaptionContainer"], .stCaption {{ color: {t['secondary_text']} !important; }}

        /* Movie cards -> st.container(border=True) */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {t['card_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 10px {t['shadow']};
        }}

        /* Buttons */
        .stButton > button {{
            background-color: {t['accent']};
            color: #ffffff;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            transition: background-color 0.15s ease-in-out;
        }}
        .stButton > button:hover {{
            background-color: {t['accent_hover']};
            color: #ffffff;
        }}

        /* Select / multiselect */
        div[data-baseweb="select"] > div {{
            background-color: {t['input_bg']} !important;
            border-color: {t['border']} !important;
            color: {t['text']} !important;
        }}
        div[data-baseweb="select"] * {{ color: {t['text']} !important; }}
        div[data-baseweb="popover"] {{ background-color: {t['input_bg']} !important; }}

        /* Text / number inputs */
        input[type="text"], input[type="number"], textarea {{
            background-color: {t['input_bg']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border']} !important;
        }}

        /* Sliders */
        [data-testid="stSlider"] div[role="slider"] {{ background-color: {t['accent']} !important; }}
        [data-testid="stSlider"] div[data-testid="stTickBar"] {{ color: {t['secondary_text']}; }}
        [data-testid="stSlider"] > div > div > div > div {{ background-color: {t['accent']} !important; }}

        /* Radio / checkbox labels */
        [data-testid="stRadio"] label, [data-testid="stCheckbox"] label {{ color: {t['text']} !important; }}

        /* Progress bar */
        [data-testid="stProgress"] > div > div > div {{ background-color: {t['accent']} !important; }}
        [data-testid="stProgress"] > div {{ background-color: {t['border']} !important; }}

        /* Tabs */
        [data-testid="stTabs"] button {{ color: {t['secondary_text']}; }}
        [data-testid="stTabs"] button[aria-selected="true"] {{
            color: {t['accent']} !important;
            border-bottom-color: {t['accent']} !important;
        }}

        /* Expander */
        [data-testid="stExpander"] {{
            background-color: {t['card_bg']};
            border: 1px solid {t['border']};
            border-radius: 8px;
        }}

        /* Theme toggle, styled as a compact pill */
        div[data-testid="stRadio"][aria-label="theme_toggle"] > div,
        .theme-toggle div[data-testid="stRadio"] > div {{
            background-color: {t['secondary_bg']};
            border-radius: 999px;
            padding: 2px 6px;
            border: 1px solid {t['border']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
MOOD_GENRE_MAP = {
    "🌧️ Rainy Day": ["Drama", "Romance", "Mystery"],
    "🌙 Late Night": ["Thriller", "Mystery", "Horror"],
    "☀️ Afternoon": ["Comedy", "Family", "Adventure"],
    "🛌 Before Sleep": ["Animation", "Family", "Comedy"],
    "🎉 Party": ["Comedy", "Music", "Action"],
    "☕ Relaxing": ["Comedy", "Family", "Romance"],
    "📚 Study Break": ["Comedy", "Animation", "Adventure"],
    "🍿 Movie Night": ["Action", "Adventure", "Science Fiction"],
}

EASY_GENRES = {"Comedy", "Family", "Animation", "Adventure", "Romance", "Music"}
COMPLEX_GENRES = {"War", "History", "Documentary"}

DURATION_OPTIONS = {
    "30 minutes": 30,
    "60 minutes": 60,
    "90 minutes": 90,
    "120 minutes": 120,
    "180+ minutes": 999,
}

CHALLENGES = [
    {
        "title": "Watch a movie from a genre you rarely watch",
        "desc": "Step outside your comfort zone with something you don't usually pick.",
        "filter": lambda df, seen_genres: df[
            df["genre_list"].apply(lambda gl: len(set(gl) - seen_genres) > 0 if gl else False)
        ],
    },
    {
        "title": "Watch a highly rated movie you haven't discovered",
        "desc": "A critically loved film that might have flown under your radar.",
        "filter": lambda df, seen_genres: df[(df["vote_average"] >= 7.5)],
    },
    {
        "title": "Watch a movie under 90 minutes",
        "desc": "Short, sharp, and easy to fit into your evening.",
        "filter": lambda df, seen_genres: df[(df["runtime"] > 0) & (df["runtime"] <= 90)],
    },
    {
        "title": "Try a movie outside your usual genre",
        "desc": "Pick something from a genre far from your usual taste.",
        "filter": lambda df, seen_genres: df[
            df["genre_list"].apply(lambda gl: len(set(gl) & seen_genres) == 0 if gl else True)
        ],
    },
    {
        "title": "Watch a movie rated above 8",
        "desc": "Only the best of the best today.",
        "filter": lambda df, seen_genres: df[(df["vote_average"] >= 8.0)],
    },
]

# ---------------------------------------------------------------------------
# DATA LOADING + MODEL BUILDING (cached so it only runs once per session)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and processing movie data...")
def load_data():
    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.csv")

    credits = credits.rename(columns={"movie_id": "id"})
    movies = movies.merge(credits[["id", "cast", "crew"]], on="id", how="left")

    keep_cols = ["id", "title", "genres", "keywords", "overview", "cast", "crew"]
    optional_cols = ["vote_average", "vote_count", "release_date", "poster_path",
                      "runtime", "original_language", "popularity"]
    for c in optional_cols:
        if c in movies.columns:
            keep_cols.append(c)

    movies = movies[keep_cols].copy()
    movies = movies.dropna(subset=["overview"]).reset_index(drop=True)

    # Ensure optional columns exist even if the CSV lacked them, so downstream
    # code never has to special-case a missing column.
    if "vote_average" not in movies.columns:
        movies["vote_average"] = np.nan
    if "runtime" not in movies.columns:
        movies["runtime"] = np.nan
    if "original_language" not in movies.columns:
        movies["original_language"] = np.nan
    if "poster_path" not in movies.columns:
        movies["poster_path"] = np.nan

    # Treat runtime of 0 as "unknown" too
    movies["runtime"] = movies["runtime"].apply(lambda x: x if pd.notna(x) and x > 0 else np.nan)

    def safe_eval(x):
        try:
            return ast.literal_eval(x) if isinstance(x, str) else []
        except (ValueError, SyntaxError):
            return []

    def extract_names(json_list, limit=None, collapse=False):
        parsed = safe_eval(json_list)
        names = [d.get("name", "") for d in parsed if isinstance(d, dict)]
        if limit:
            names = names[:limit]
        if collapse:
            names = [n.replace(" ", "") for n in names]
        return names

    def extract_director(crew_json):
        for member in safe_eval(crew_json):
            if isinstance(member, dict) and member.get("job") == "Director":
                return member.get("name", "").replace(" ", "")
        return ""

    # Raw (readable) genre names, used for display + all the new filters
    movies["genre_list"] = movies["genres"].apply(lambda x: extract_names(x))
    # Collapsed tokens for the TF-IDF "tags" text
    movies["keyword_tokens"] = movies["keywords"].apply(lambda x: extract_names(x, collapse=True))
    movies["cast_tokens"] = movies["cast"].apply(lambda x: extract_names(x, limit=5, collapse=True))
    movies["director_token"] = movies["crew"].apply(extract_director)
    movies["genre_tokens"] = movies["genre_list"].apply(lambda gl: [g.replace(" ", "") for g in gl])

    def build_tags(row):
        parts = (
            row["genre_tokens"] + row["keyword_tokens"] + row["cast_tokens"]
            + [row["director_token"]] * 2 + row["overview"].split()
        )
        return " ".join(parts)

    movies["tags"] = movies.apply(build_tags, axis=1).str.lower()

    tfidf = TfidfVectorizer(stop_words="english", max_features=10000)
    tag_vectors = tfidf.fit_transform(movies["tags"])
    similarity_matrix = cosine_similarity(tag_vectors)

    title_to_index = pd.Series(movies.index, index=movies["title"].str.lower())
    title_to_index = title_to_index[~title_to_index.index.duplicated(keep="first")]

    return movies, similarity_matrix, title_to_index


def recommend(title, movies, similarity_matrix, title_to_index, top_n=5):
    """Original content-based recommender — unchanged."""
    key = title.lower().strip()
    if key not in title_to_index:
        return pd.DataFrame()
    idx = title_to_index[key]
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]
    result_idx = [i for i, _ in scores]
    result_scores = [s for _, s in scores]
    out = movies.iloc[result_idx].copy()
    out["similarity"] = result_scores
    return out


# ---------------------------------------------------------------------------
# SHARED UI HELPERS
# ---------------------------------------------------------------------------
def poster_url(row):
    p = row.get("poster_path")
    if pd.notna(p) and p:
        return f"https://image.tmdb.org/t/p/w200{p}"
    return None


def movie_card(row, extra_lines=None, similarity=None):
    """Renders one movie as a bordered card. Reused by every tab."""
    with st.container(border=True):
        c1, c2 = st.columns([1, 4])
        with c1:
            url = poster_url(row)
            if url:
                st.image(url)
            else:
                st.markdown("### 🎞️")
        with c2:
            st.markdown(f"**{row['title']}**")
            genres = ", ".join(row["genre_list"]) if row.get("genre_list") else "—"
            st.caption(f"Genres: {genres}")

            meta_bits = []
            if pd.notna(row.get("vote_average")):
                meta_bits.append(f"⭐ {row['vote_average']:.1f}")
            if pd.notna(row.get("runtime")):
                meta_bits.append(f"⏱ {int(row['runtime'])} min")
            if pd.notna(row.get("original_language")):
                meta_bits.append(f"🌐 {str(row['original_language']).upper()}")
            if meta_bits:
                st.caption(" · ".join(meta_bits))

            if extra_lines:
                for line in extra_lines:
                    st.caption(line)

            if similarity is not None:
                st.progress(min(float(similarity), 1.0), text=f"Similarity: {similarity:.2f}")


def mark_seen(titles):
    if isinstance(titles, str):
        titles = [titles]
    st.session_state.seen_titles.update(titles)


def unseen(df):
    """Filter out movies already shown this session (Surprise Me / Roulette / Tired)."""
    out = df[~df["title"].isin(st.session_state.seen_titles)]
    return out if not out.empty else df  # reset once everything has been seen


# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------
# --- Theme state must exist before we inject CSS or draw the header ---
if "theme_choice" not in st.session_state:
    st.session_state.theme_choice = "🌙 Dark Mode"

# Streamlit updates session_state for a widget's key BEFORE the script
# reruns, so reading it here already reflects the click that triggered
# this rerun -> the whole page restyles in the same rerun, no reload,
# no one-click delay.
current_theme = "dark" if st.session_state.theme_choice.startswith("🌙") else "light"
inject_theme_css(current_theme)

header_col1, header_col2 = st.columns([5, 2])
with header_col1:
    st.title("🎬 Content-Based Movie Recommender")
    st.caption("TF-IDF + Cosine Similarity over genre, keywords, cast, director, and overview — TMDB 5000 dataset")
with header_col2:
    st.write("")
    st.write("")
    st.radio(
        "Theme",
        ["🌙 Dark Mode", "☀️ Light Mode"],
        horizontal=True,
        label_visibility="collapsed",
        key="theme_choice",
    )

try:
    movies, similarity_matrix, title_to_index = load_data()
except FileNotFoundError:
    st.error(
        "Couldn't find `tmdb_5000_movies.csv` / `tmdb_5000_credits.csv` in this folder. "
        "Place both files next to `app.py` and refresh."
    )
    st.stop()

ALL_GENRES = sorted({g for gl in movies["genre_list"] for g in gl})

if "seen_titles" not in st.session_state:
    st.session_state.seen_titles = set()
if "watched_genres" not in st.session_state:
    st.session_state.watched_genres = set()  # updated whenever the user gets a "Recommend" result
if "challenge" not in st.session_state:
    st.session_state.challenge = None
if "challenge_movie" not in st.session_state:
    st.session_state.challenge_movie = None

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab_recommend, tab_time, tab_mood, tab_group, tab_surprise, tab_roulette, tab_challenge, tab_tired = st.tabs(
    ["🎯 Recommend", "⏱ Time-Based", "🎭 Mood", "👥 Group Picker",
     "🎲 Surprise Me", "🎰 Roulette", "🧩 Challenge", "😴 Too Tired"]
)

# ============================= TAB 1: RECOMMEND =============================
with tab_recommend:
    col1, col2 = st.columns([3, 1])
    with col1:
        all_titles = sorted(movies["title"].unique())
        default_idx = all_titles.index("Avatar") if "Avatar" in all_titles else 0
        selected_title = st.selectbox("Pick a movie you like:", all_titles, index=default_idx)
    with col2:
        top_n = st.slider("Number of recommendations", min_value=3, max_value=15, value=5)

    if st.button("🔍 Recommend", type="primary"):
        results = recommend(selected_title, movies, similarity_matrix, title_to_index, top_n=top_n)
        if results.empty:
            st.warning("No recommendations found for that title.")
        else:
            st.subheader(f"Because you liked *{selected_title}*:")
            src_row = movies.iloc[title_to_index[selected_title.lower()]]
            st.session_state.watched_genres.update(src_row["genre_list"])
            for _, row in results.iterrows():
                st.session_state.watched_genres.update(row["genre_list"])
                movie_card(row, similarity=row["similarity"])

# ============================ TAB 2: TIME-BASED =============================
with tab_time:
    st.subheader("⏱ I Have Only...")
    duration_label = st.radio("How much time do you have?", list(DURATION_OPTIONS.keys()), horizontal=True)
    max_minutes = DURATION_OPTIONS[duration_label]

    if movies["runtime"].isna().all():
        st.info("Runtime data isn't available in this dataset, so this feature can't filter by duration.")
    else:
        candidates = movies[movies["runtime"].notna() & (movies["runtime"] <= max_minutes)]
        candidates = candidates.sort_values(["vote_average", "runtime"], ascending=[False, True]).head(10)
        if candidates.empty:
            st.warning(f"No movies found under {duration_label}. Try a longer duration.")
        else:
            st.write(f"**{len(candidates)} movies** that fit in {duration_label}:")
            for _, row in candidates.iterrows():
                movie_card(row)

# =========================== TAB 3: MOOD/SITUATION ===========================
with tab_mood:
    st.subheader("🎭 What are you doing right now?")
    mood = st.selectbox("Pick your current situation:", list(MOOD_GENRE_MAP.keys()))
    target_genres = set(MOOD_GENRE_MAP[mood])

    scored = movies.copy()
    scored["mood_match"] = scored["genre_list"].apply(lambda gl: len(set(gl) & target_genres))
    filtered = scored[scored["mood_match"] > 0].sort_values(
        ["mood_match", "vote_average"], ascending=[False, False]
    ).head(10)

    if filtered.empty:
        st.warning("No matches for this mood yet — try another one.")
    else:
        st.write(f"Recommended because it matches your **{mood}** mood, blended with genre similarity:")
        for _, row in filtered.iterrows():
            explanation = [f"🎯 Matches your {mood} mood ({row['mood_match']} genre overlap)"]
            movie_card(row, extra_lines=explanation)

# ============================ TAB 4: GROUP PICKER ============================
with tab_group:
    st.subheader("👥 Choose a Movie for Everyone")
    n_people = st.slider("How many people in the group?", min_value=2, max_value=5, value=3)

    prefs = []
    cols = st.columns(n_people)
    for i, col in enumerate(cols):
        with col:
            st.markdown(f"**Person {i + 1}**")
            genres = st.multiselect("Genres", ALL_GENRES, key=f"grp_genre_{i}")
            p_mood = st.selectbox("Mood", list(MOOD_GENRE_MAP.keys()), key=f"grp_mood_{i}")
            min_rating = st.slider("Min rating", 0.0, 10.0, 6.0, 0.5, key=f"grp_rating_{i}")
            max_runtime = st.slider("Max runtime (min)", 30, 240, 150, 10, key=f"grp_runtime_{i}")
            prefs.append({"genres": set(genres), "mood_genres": set(MOOD_GENRE_MAP[p_mood]),
                           "min_rating": min_rating, "max_runtime": max_runtime})

    if st.button("🎯 Find Group Movie", type="primary"):
        def compatibility(row):
            per_person_scores = []
            matched, unmatched = [], []
            for i, p in enumerate(prefs, start=1):
                criteria_total = 0
                criteria_hit = 0
                movie_genres = set(row["genre_list"])

                if p["genres"]:
                    criteria_total += 1
                    if movie_genres & p["genres"]:
                        criteria_hit += 1
                        matched.append(f"Person {i}: genre")
                    else:
                        unmatched.append(f"Person {i}: genre")

                criteria_total += 1
                if movie_genres & p["mood_genres"]:
                    criteria_hit += 1
                    matched.append(f"Person {i}: mood")
                else:
                    unmatched.append(f"Person {i}: mood")

                if pd.notna(row.get("vote_average")):
                    criteria_total += 1
                    if row["vote_average"] >= p["min_rating"]:
                        criteria_hit += 1
                        matched.append(f"Person {i}: rating")
                    else:
                        unmatched.append(f"Person {i}: rating")

                if pd.notna(row.get("runtime")):
                    criteria_total += 1
                    if row["runtime"] <= p["max_runtime"]:
                        criteria_hit += 1
                        matched.append(f"Person {i}: runtime")
                    else:
                        unmatched.append(f"Person {i}: runtime")

                per_person_scores.append(criteria_hit / criteria_total if criteria_total else 0)

            return float(np.mean(per_person_scores)), matched, unmatched

        results = []
        for _, row in movies.iterrows():
            score, matched, unmatched = compatibility(row)
            results.append((score, row, matched, unmatched))

        results.sort(key=lambda x: (x[0], x[1].get("vote_average", 0) if pd.notna(x[1].get("vote_average")) else 0),
                      reverse=True)
        top_score, top_row, top_matched, top_unmatched = results[0]

        st.markdown("### 🎯 Best Movie for Your Group")
        st.markdown(f"**Group Compatibility: {top_score * 100:.0f}%**")
        movie_card(top_row)
        with st.expander("See which preferences matched"):
            st.write("✅ Matched:", ", ".join(top_matched) if top_matched else "None")
            st.write("❌ Not matched:", ", ".join(top_unmatched) if top_unmatched else "None")

# ============================= TAB 5: SURPRISE ME =============================
with tab_surprise:
    st.subheader("🎲 Don't want to choose? Let us pick.")
    genre_filter = st.selectbox("Optional: bias toward a genre", ["Any"] + ALL_GENRES, key="surprise_genre")

    if st.button("🎲 SURPRISE ME", type="primary"):
        pool = movies[movies["vote_average"] >= 7.0]
        if genre_filter != "Any":
            pool = pool[pool["genre_list"].apply(lambda gl: genre_filter in gl)]
        pool = unseen(pool)

        if pool.empty:
            st.warning("No movies matched — try a different genre.")
        else:
            weights = pool["vote_average"].fillna(pool["vote_average"].mean())
            weights = weights / weights.sum()
            pick = pool.sample(n=1, weights=weights).iloc[0]
            mark_seen(pick["title"])

            st.success("You didn't choose a movie. We chose one for you!")
            reason = f"High rating ({pick['vote_average']:.1f}/10)"
            if genre_filter != "Any":
                reason += f" and matches your requested genre ({genre_filter})"
            movie_card(pick, extra_lines=[f"💡 Why this pick: {reason}"])
            with st.expander("Overview"):
                st.write(pick["overview"])

# ============================= TAB 6: ROULETTE =============================
with tab_roulette:
    st.subheader("🎰 Movie Roulette")
    r1, r2, r3 = st.columns(3)
    with r1:
        rl_genres = st.multiselect("Genre(s)", ALL_GENRES, key="roulette_genres")
    with r2:
        rl_min_rating = st.slider("Minimum rating", 0.0, 10.0, 6.0, 0.5, key="roulette_rating")
    with r3:
        rl_max_runtime = st.slider("Maximum runtime (min)", 30, 240, 180, 10, key="roulette_runtime")

    r4, r5 = st.columns(2)
    with r4:
        rl_mood = st.selectbox("Mood (optional)", ["Any"] + list(MOOD_GENRE_MAP.keys()), key="roulette_mood")
    with r5:
        lang_options = ["Any"] + sorted(movies["original_language"].dropna().unique().tolist()) \
            if movies["original_language"].notna().any() else ["Any"]
        rl_lang = st.selectbox("Language (optional)", lang_options, key="roulette_lang")

    if st.button("🎰 SPIN THE MOVIE ROULETTE", type="primary"):
        pool = movies[movies["vote_average"].fillna(0) >= rl_min_rating]
        pool = pool[pool["runtime"].isna() | (pool["runtime"] <= rl_max_runtime)]
        if rl_genres:
            pool = pool[pool["genre_list"].apply(lambda gl: bool(set(gl) & set(rl_genres)))]
        if rl_mood != "Any":
            mood_genres = set(MOOD_GENRE_MAP[rl_mood])
            pool = pool[pool["genre_list"].apply(lambda gl: bool(set(gl) & mood_genres))]
        if rl_lang != "Any":
            pool = pool[pool["original_language"] == rl_lang]
        pool = unseen(pool)

        if pool.empty:
            st.warning("No movies match those filters — loosen them and spin again.")
        else:
            spin_placeholder = st.empty()
            spin_pool_titles = pool["title"].sample(min(20, len(pool))).tolist()
            for i in range(12):
                spin_placeholder.markdown(f"### 🎰 {random.choice(spin_pool_titles)}")
                time.sleep(0.05 + i * 0.01)

            pick = pool.sample(n=1).iloc[0]
            mark_seen(pick["title"])
            spin_placeholder.markdown(f"## 🎬 {pick['title']}")

            match_criteria = 1 + bool(rl_genres) + (rl_mood != "Any") + (rl_lang != "Any")
            match_hits = 1
            if rl_genres:
                match_hits += bool(set(pick["genre_list"]) & set(rl_genres))
            if rl_mood != "Any":
                match_hits += bool(set(pick["genre_list"]) & set(MOOD_GENRE_MAP[rl_mood]))
            if rl_lang != "Any":
                match_hits += (pick["original_language"] == rl_lang)
            match_pct = match_hits / match_criteria * 100

            st.balloons()
            movie_card(pick, extra_lines=[f"🎯 Match: {match_pct:.0f}%"])
            with st.expander("Overview"):
                st.write(pick["overview"])

# ============================ TAB 7: MOVIE CHALLENGE ============================
with tab_challenge:
    st.subheader("🧩 Today's Movie Challenge")

    def new_challenge():
        challenge = random.choice(CHALLENGES)
        seen_genres = st.session_state.watched_genres or set(random.sample(ALL_GENRES, 3))
        candidates = challenge["filter"](movies, seen_genres)
        candidates = candidates[candidates["vote_average"].notna()]
        if candidates.empty:
            candidates = movies[movies["vote_average"].notna()]
        pick = candidates.sort_values("vote_average", ascending=False).head(20).sample(1).iloc[0]
        st.session_state.challenge = challenge
        st.session_state.challenge_movie = pick

    if st.button("🧩 New Challenge", type="primary") or st.session_state.challenge is None:
        new_challenge()

    challenge = st.session_state.challenge
    pick = st.session_state.challenge_movie
    st.markdown(f"**Challenge:** {challenge['title']}")
    st.caption(challenge["desc"])
    st.markdown("### 🎬 Recommended Movie")
    movie_card(pick, extra_lines=[f"💡 Why: satisfies \"{challenge['title']}\""])

# ============================= TAB 8: TOO TIRED =============================
with tab_tired:
    st.subheader("😴 I'm Too Tired to Choose")
    if st.button("😴 I'M TOO TIRED", type="primary"):
        pool = movies[
            movies["vote_average"].fillna(0) >= 6.5
            ].copy()
        pool = pool[pool["genre_list"].apply(
            lambda gl: bool(set(gl) & EASY_GENRES) and not bool(set(gl) & COMPLEX_GENRES)
        )]
        pool = pool[pool["runtime"].isna() | (pool["runtime"] <= 130)]
        pool = unseen(pool)
        pool = pool.sort_values("vote_average", ascending=False).head(5)

        if pool.empty:
            st.warning("Couldn't find an easy pick — try again.")
        else:
            st.info("Don't worry, I'll choose for you 😴🍿")
            mark_seen(pool["title"].tolist())
            for _, row in pool.iterrows():
                movie_card(row)

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.caption(f"Theme: {'🌙 Dark Mode' if current_theme == 'dark' else '☀️ Light Mode'}")
    st.header("About")
    st.write(
        "This app recommends movies using **content-based filtering**: "
        "genre, keywords, top-billed cast, director, and plot overview are "
        "combined into a text profile per movie, vectorized with TF-IDF, "
        "and compared using cosine similarity."
    )
    st.write(f"Dataset size: **{len(movies)}** movies")
    st.markdown("---")
    st.write("**New in this version:**")
    st.caption("⏱ Time-based finder · 🎭 Mood matcher · 👥 Group picker · 🎲 Surprise Me · 🎰 Roulette · 🧩 Challenge · 😴 Too Tired mode")
    st.markdown("---")
    st.caption(
        "⚠️ Limitation: cold-start problem — brand-new movies with no "
        "metadata, or new users with no history, can't be handled well by "
        "this approach alone. Collaborative filtering (see the companion "
        "script) helps address that."
    )
    if st.button("🔄 Reset session (clear seen movies)"):
        st.session_state.seen_titles = set()
        st.session_state.watched_genres = set()
        st.session_state.challenge = None
        st.session_state.challenge_movie = None
        st.rerun()