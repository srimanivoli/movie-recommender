"""
Collaborative Filtering Recommender (User-Item Matrix Factorization)
======================================================================
This is the natural next step after content-based filtering: instead of
looking at what a movie IS (genre/overview/cast), we look at how USERS
behave — which movies they rated highly — and recommend movies liked by
people with similar taste.

Technique: Matrix Factorization via Truncated SVD (a lightweight
stand-in for the kind of latent-factor model Netflix-style systems use).

Libraries: pandas, numpy, scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# Reuse the same movie titles from the content-based script so the two
# systems can eventually be combined into a hybrid recommender.
MOVIE_TITLES = [
    "The Dark Knight", "Batman Begins", "Man of Steel", "Inception",
    "Interstellar", "The Prestige", "Iron Man", "The Avengers",
    "Avengers: Endgame", "Guardians of the Galaxy", "The Matrix",
    "John Wick", "Toy Story", "Finding Nemo", "Up",
    "The Notebook", "La La Land", "Titanic", "Gladiator", "300"
]

# ---------------------------------------------------------------------------
# 1. SYNTHETIC USER-ITEM RATINGS MATRIX
# ---------------------------------------------------------------------------
# Rows = users, columns = movies, values = ratings (1-5), 0 = not rated.
# In a real project this comes from a ratings.csv (userId, movieId, rating),
# pivoted into a matrix with pandas.pivot_table().
np.random.seed(42)
n_users = 30
n_movies = len(MOVIE_TITLES)

# Simulate "taste clusters" so the data has real signal to learn from:
# action fans, animation/family fans, and romance/drama fans.
ratings = np.zeros((n_users, n_movies))
action_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19]
family_idx = [12, 13, 14]
romance_idx = [15, 16, 17]

for u in range(n_users):
    cluster = np.random.choice(["action", "family", "romance"], p=[0.5, 0.25, 0.25])
    if cluster == "action":
        liked, other = action_idx, family_idx + romance_idx
    elif cluster == "family":
        liked, other = family_idx, action_idx + romance_idx
    else:
        liked, other = romance_idx, action_idx + family_idx

    # Rate most of the "liked" cluster highly, a few "other" movies randomly
    for m in liked:
        if np.random.rand() < 0.8:
            ratings[u, m] = np.random.choice([4, 5])
    for m in np.random.choice(other, size=3, replace=False):
        if np.random.rand() < 0.5:
            ratings[u, m] = np.random.choice([1, 2, 3])

ratings_df = pd.DataFrame(ratings, columns=MOVIE_TITLES,
                           index=[f"user_{i}" for i in range(n_users)])

# ---------------------------------------------------------------------------
# 2. MATRIX FACTORIZATION (TruncatedSVD)
# ---------------------------------------------------------------------------
# Decompose the user-item matrix into latent factors (e.g. "likes action",
# "likes animation") without those factors being explicitly labeled.
n_factors = 5
svd = TruncatedSVD(n_components=n_factors, random_state=42)
user_factors = svd.fit_transform(ratings_df.values)      # users -> latent space
item_factors = svd.components_.T                          # movies -> latent space

# Reconstructed (predicted) ratings matrix: fills in the zeros with estimates
predicted_ratings = np.dot(user_factors, item_factors.T)
predicted_df = pd.DataFrame(predicted_ratings, columns=MOVIE_TITLES,
                             index=ratings_df.index)

# Item-item similarity from the latent factors (movies liked by similar
# users end up close together in this space)
item_similarity = cosine_similarity(item_factors)
item_sim_df = pd.DataFrame(item_similarity, index=MOVIE_TITLES, columns=MOVIE_TITLES)


# ---------------------------------------------------------------------------
# 3. RECOMMENDATION FUNCTIONS
# ---------------------------------------------------------------------------
def recommend_for_user(user_id: str, top_n: int = 5):
    """Recommend movies a given user hasn't rated yet, ranked by predicted rating."""
    if user_id not in ratings_df.index:
        print(f"'{user_id}' not found.")
        return []

    already_rated = ratings_df.loc[user_id]
    unrated = already_rated[already_rated == 0].index
    predictions = predicted_df.loc[user_id, unrated].sort_values(ascending=False)
    return predictions.head(top_n).index.tolist()


def recommend_similar_items(title: str, top_n: int = 5):
    """Item-based CF: movies most similar in the latent (behavioral) space."""
    if title not in item_sim_df.columns:
        print(f"'{title}' not found.")
        return []
    scores = item_sim_df[title].sort_values(ascending=False)
    scores = scores.drop(title)
    return scores.head(top_n).index.tolist()


# ---------------------------------------------------------------------------
# 4. TEST
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== User-based recommendations ===")
    for user in ["user_0", "user_1", "user_2"]:
        cluster_hint = ratings_df.loc[user][ratings_df.loc[user] > 0].index.tolist()[:2]
        print(f"\n{user} rated highly (sample): {cluster_hint}")
        print(f"Recommended next: {recommend_for_user(user, top_n=5)}")

    print("\n=== Item-based recommendations (behavioral similarity) ===")
    for title in ["The Dark Knight", "Toy Story", "Titanic"]:
        print(f"\nUsers who liked '{title}' also liked:")
        for i, rec in enumerate(recommend_similar_items(title, top_n=5), start=1):
            print(f"  {i}. {rec}")