"""
Hybrid Recommender: Content-Based + Collaborative Filtering
==============================================================
Combines the two previous systems:
  - Content-based similarity  (movie_recommender.py)      -> good for cold-start
  - Collaborative filtering   (collaborative_filtering.py) -> good for personalization

Final score = weighted blend of both, so a user gets recommendations that
are BOTH textually similar to what they've liked AND favored by
similar-taste users.

Libraries: pandas, numpy, scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

# ---------------------------------------------------------------------------
# 1. CONTENT DATA (same as movie_recommender.py, trimmed for brevity)
# ---------------------------------------------------------------------------
data = {
    "title": [
        "The Dark Knight", "Batman Begins", "Man of Steel", "Inception",
        "Interstellar", "The Prestige", "Iron Man", "The Avengers",
        "Avengers: Endgame", "Guardians of the Galaxy", "The Matrix",
        "John Wick", "Toy Story", "Finding Nemo", "Up",
        "The Notebook", "La La Land", "Titanic", "Gladiator", "300"
    ],
    "genre": [
        "Action Crime Drama Thriller", "Action Adventure Crime",
        "Action Adventure Fantasy Sci-Fi", "Action Adventure Sci-Fi Thriller",
        "Adventure Drama Sci-Fi", "Drama Mystery Sci-Fi",
        "Action Adventure Sci-Fi", "Action Adventure Sci-Fi",
        "Action Adventure Sci-Fi Drama", "Action Adventure Comedy Sci-Fi",
        "Action Sci-Fi", "Action Crime Thriller",
        "Animation Adventure Comedy Family", "Animation Adventure Comedy Family",
        "Animation Adventure Comedy Family", "Drama Romance",
        "Comedy Drama Music Romance", "Drama Romance",
        "Action Adventure Drama", "Action Drama Fantasy War"
    ],
    "overview": [
        "Batman raises the stakes in his war on crime with Gordon and Dent against the Joker.",
        "Batman begins his fight to free crime-ridden Gotham City from corruption.",
        "An alien from a doomed planet must decide whether to save humanity as Superman.",
        "A thief who steals secrets through dream-sharing technology gets his last job.",
        "Explorers travel through a wormhole in space to ensure humanity's survival.",
        "Two magicians engage in a bitter rivalry involving deadly illusions.",
        "Tony Stark builds a powered suit of armor to fight evil as Iron Man.",
        "Earth's mightiest heroes unite to stop a villain enslaving humanity.",
        "The surviving Avengers assemble to reverse the damage caused by Thanos.",
        "Intergalactic misfits must save the galaxy from a powerful villain.",
        "A hacker learns the truth about reality and joins a rebellion against machines.",
        "An ex-hitman comes out of retirement to track down the gangsters who wronged him.",
        "A cowboy toy is threatened when a spaceman action figure takes his place.",
        "A clownfish father searches the ocean for his lost son.",
        "A retired balloon salesman flies his house to South America.",
        "A poor young man falls in love with a rich young woman.",
        "A jazz pianist and an actress fall in love pursuing their dreams in LA.",
        "A young couple falls in love aboard the doomed Titanic.",
        "A betrayed Roman general seeks revenge against a corrupt emperor.",
        "300 Spartans fight the massive Persian army at Thermopylae."
    ],
    "cast": [
        "Christian Bale Heath Ledger", "Christian Bale Michael Caine",
        "Henry Cavill Amy Adams", "Leonardo DiCaprio Joseph Gordon-Levitt",
        "Matthew McConaughey Anne Hathaway", "Christian Bale Hugh Jackman",
        "Robert Downey Jr Gwyneth Paltrow", "Robert Downey Jr Chris Evans",
        "Robert Downey Jr Chris Evans", "Chris Pratt Zoe Saldana",
        "Keanu Reeves Laurence Fishburne", "Keanu Reeves Michael Nyqvist",
        "Tom Hanks Tim Allen", "Albert Brooks Ellen DeGeneres",
        "Edward Asner Jordan Nagai", "Ryan Gosling Rachel McAdams",
        "Ryan Gosling Emma Stone", "Leonardo DiCaprio Kate Winslet",
        "Russell Crowe Joaquin Phoenix", "Gerard Butler Lena Headey"
    ],
    "director": [
        "Christopher Nolan", "Christopher Nolan", "Zack Snyder", "Christopher Nolan",
        "Christopher Nolan", "Christopher Nolan", "Jon Favreau", "Joss Whedon",
        "Anthony Russo", "James Gunn", "Lana Wachowski", "Chad Stahelski",
        "John Lasseter", "Andrew Stanton", "Pete Docter", "Nick Cassavetes",
        "Damien Chazelle", "James Cameron", "Ridley Scott", "Zack Snyder"
    ]
}
movies = pd.DataFrame(data)
MOVIE_TITLES = movies["title"].tolist()

movies["tags"] = (
    movies["genre"] + " " + movies["overview"] + " " +
    movies["cast"].str.replace(" ", "", regex=False) + " " +
    movies["director"].str.replace(" ", "", regex=False)
).str.lower()

tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
content_vectors = tfidf.fit_transform(movies["tags"])
content_similarity = cosine_similarity(content_vectors)
content_sim_df = pd.DataFrame(content_similarity, index=MOVIE_TITLES, columns=MOVIE_TITLES)

# ---------------------------------------------------------------------------
# 2. COLLABORATIVE DATA (same synthetic setup as collaborative_filtering.py)
# ---------------------------------------------------------------------------
np.random.seed(42)
n_users = 30
action_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19]
family_idx = [12, 13, 14]
romance_idx = [15, 16, 17]

ratings = np.zeros((n_users, len(MOVIE_TITLES)))
for u in range(n_users):
    cluster = np.random.choice(["action", "family", "romance"], p=[0.5, 0.25, 0.25])
    liked, other = {
        "action": (action_idx, family_idx + romance_idx),
        "family": (family_idx, action_idx + romance_idx),
        "romance": (romance_idx, action_idx + family_idx),
    }[cluster]
    for m in liked:
        if np.random.rand() < 0.8:
            ratings[u, m] = np.random.choice([4, 5])
    for m in np.random.choice(other, size=3, replace=False):
        if np.random.rand() < 0.5:
            ratings[u, m] = np.random.choice([1, 2, 3])

ratings_df = pd.DataFrame(ratings, columns=MOVIE_TITLES, index=[f"user_{i}" for i in range(n_users)])

svd = TruncatedSVD(n_components=5, random_state=42)
user_factors = svd.fit_transform(ratings_df.values)
item_factors = svd.components_.T
predicted_ratings = pd.DataFrame(np.dot(user_factors, item_factors.T),
                                  columns=MOVIE_TITLES, index=ratings_df.index)
cf_item_similarity = cosine_similarity(item_factors)
cf_sim_df = pd.DataFrame(cf_item_similarity, index=MOVIE_TITLES, columns=MOVIE_TITLES)


# ---------------------------------------------------------------------------
# 3. HYBRID SCORING
# ---------------------------------------------------------------------------
def normalize(series: pd.Series) -> pd.Series:
    """Min-max scale a score series to 0-1 so content and CF scores are comparable."""
    span = series.max() - series.min()
    return (series - series.min()) / span if span > 0 else series * 0


def hybrid_recommend(title: str, user_id: str = None, top_n: int = 5,
                      content_weight: float = 0.5, cf_weight: float = 0.5):
    """
    Recommend movies similar to `title`, blending:
      - content_similarity[title]   (text/metadata based)
      - cf_item_similarity[title]   (behavior based)
    If a user_id is supplied and they've rated some movies, their predicted
    ratings gently re-rank the results too (personalization on top of item similarity).
    """
    if title not in content_sim_df.columns:
        print(f"'{title}' not found.")
        return []

    content_scores = normalize(content_sim_df[title].drop(title))
    cf_scores = normalize(cf_sim_df[title].drop(title))

    blended = content_weight * content_scores + cf_weight * cf_scores

    if user_id is not None and user_id in predicted_df_safe(predicted_ratings):
        user_pref = normalize(predicted_ratings.loc[user_id].drop(title, errors="ignore"))
        blended = 0.7 * blended + 0.3 * user_pref.reindex(blended.index).fillna(0)

    return blended.sort_values(ascending=False).head(top_n).index.tolist()


def predicted_df_safe(df):
    return df.index  # small helper so the membership check reads cleanly above


# ---------------------------------------------------------------------------
# 4. TEST
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Pure hybrid (no specific user, 50/50 blend) ===")
    for title in ["The Dark Knight", "Toy Story", "Titanic"]:
        print(f"\nBecause you liked '{title}':")
        for i, rec in enumerate(hybrid_recommend(title, top_n=5), start=1):
            print(f"  {i}. {rec}")

    print("\n=== Hybrid personalized for a specific user ===")
    for user in ["user_0", "user_2"]:
        print(f"\n{user} + 'The Dark Knight' -> "
              f"{hybrid_recommend('The Dark Knight', user_id=user, top_n=5)}")

    print("\n=== Weight comparison: content-heavy vs CF-heavy ===")
    print("Content-heavy (0.9/0.1):",
          hybrid_recommend("Titanic", content_weight=0.9, cf_weight=0.1, top_n=5))
    print("CF-heavy      (0.1/0.9):",
          hybrid_recommend("Titanic", content_weight=0.1, cf_weight=0.9, top_n=5))