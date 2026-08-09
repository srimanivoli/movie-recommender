"""
Content-Based Movie Recommendation System
============================================
Approach: Combine each movie's genre, overview, and cast/director into a
single "tags" string, convert those tags into numeric vectors (TF-IDF),
then use cosine similarity between vectors to find movies whose *content*
is most similar to a given title.

Libraries: pandas, numpy, scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. DATASET
# ---------------------------------------------------------------------------
# In a real project you would load the TMDB 5000 Movies dataset, e.g.:
#     movies = pd.read_csv("tmdb_5000_movies.csv")
#     credits = pd.read_csv("tmdb_5000_credits.csv")
#     movies = movies.merge(credits, on="title")
# and then use columns like: title, genres, overview, cast, crew (director).
#
# Since that CSV isn't available in this environment, a small sample dataset
# with the SAME column structure (title, genre, overview, cast, director) is
# used below. The rest of the pipeline is identical — just point `movies`
# at the real TMDB CSV to scale this up to 5,000+ titles.

data = {
    "title": [
        "The Dark Knight", "Batman Begins", "Man of Steel", "Inception",
        "Interstellar", "The Prestige", "Iron Man", "The Avengers",
        "Avengers: Endgame", "Guardians of the Galaxy", "The Matrix",
        "John Wick", "Toy Story", "Finding Nemo", "Up",
        "The Notebook", "La La Land", "Titanic", "Gladiator",
        "300"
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
        "Batman raises the stakes in his war on crime with the help of Lt. Jim Gordon and District Attorney Harvey Dent against a criminal mastermind known as the Joker.",
        "After training with his mentor, Batman begins his fight to free crime-ridden Gotham City from corruption.",
        "A young alien from a doomed planet crash-lands on Earth and must decide whether to save humanity as Superman.",
        "A thief who steals corporate secrets through dream-sharing technology is given a chance to have his criminal history erased.",
        "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
        "Two stage magicians engage in a bitter and escalating rivalry involving deadly illusions and secrets.",
        "Billionaire industrialist Tony Stark builds a powered suit of armor to fight evil as Iron Man.",
        "Earth's mightiest heroes must come together to stop a mischievous villain from enslaving humanity.",
        "The surviving Avengers assemble once more to reverse the damage caused by Thanos.",
        "A group of intergalactic misfits must save the galaxy from a powerful villain.",
        "A computer hacker learns the shocking truth about his reality and joins a rebellion against machines.",
        "An ex-hitman comes out of retirement to track down the gangsters who took everything from him.",
        "A cowboy toy is threatened when a new spaceman action figure supplants him as top toy in a boy's room.",
        "A clownfish father searches the ocean for his lost son with the help of a forgetful blue tang.",
        "A retired balloon salesman ties thousands of balloons to his house to fly to South America.",
        "A poor young man falls in love with a rich young woman in the pre-World War II South.",
        "A jazz pianist and an aspiring actress fall in love while pursuing their dreams in Los Angeles.",
        "A young couple falls in love aboard the doomed R.M.S. Titanic during its maiden voyage.",
        "A betrayed Roman general seeks revenge against the corrupt emperor who murdered his family.",
        "King Leonidas and 300 Spartan warriors fight the massive Persian army at the Battle of Thermopylae."
    ],
    "cast": [
        "Christian Bale Heath Ledger Aaron Eckhart",
        "Christian Bale Michael Caine Liam Neeson",
        "Henry Cavill Amy Adams Michael Shannon",
        "Leonardo DiCaprio Joseph Gordon-Levitt Ellen Page",
        "Matthew McConaughey Anne Hathaway Jessica Chastain",
        "Christian Bale Hugh Jackman Scarlett Johansson",
        "Robert Downey Jr Gwyneth Paltrow Jeff Bridges",
        "Robert Downey Jr Chris Evans Scarlett Johansson",
        "Robert Downey Jr Chris Evans Chris Hemsworth",
        "Chris Pratt Zoe Saldana Dave Bautista",
        "Keanu Reeves Laurence Fishburne Carrie-Anne Moss",
        "Keanu Reeves Michael Nyqvist Alfie Allen",
        "Tom Hanks Tim Allen Don Rickles",
        "Albert Brooks Ellen DeGeneres Alexander Gould",
        "Edward Asner Jordan Nagai Christopher Plummer",
        "Ryan Gosling Rachel McAdams James Garner",
        "Ryan Gosling Emma Stone John Legend",
        "Leonardo DiCaprio Kate Winslet Billy Zane",
        "Russell Crowe Joaquin Phoenix Connie Nielsen",
        "Gerard Butler Lena Headey David Wenham"
    ],
    "director": [
        "Christopher Nolan", "Christopher Nolan", "Zack Snyder", "Christopher Nolan",
        "Christopher Nolan", "Christopher Nolan", "Jon Favreau", "Joss Whedon",
        "Anthony Russo Joe Russo", "James Gunn", "Lana Wachowski Lilly Wachowski",
        "Chad Stahelski", "John Lasseter", "Andrew Stanton", "Pete Docter",
        "Nick Cassavetes", "Damien Chazelle", "James Cameron", "Ridley Scott",
        "Zack Snyder"
    ]
}

movies = pd.DataFrame(data)

# ---------------------------------------------------------------------------
# 2. BUILD THE "tags" COLUMN
# ---------------------------------------------------------------------------
# Combine genre + overview + cast + director into one text blob per movie.
# Spaces inside names are removed (e.g. "Christian Bale" -> "ChristianBale")
# so the vectorizer treats each person/genre as a single token, preventing
# common first names from creating false similarity between unrelated movies.

def collapse_names(text: str) -> str:
    return text.replace(" ", "")

def build_tags(row):
    genre_tokens = row["genre"]  # genre words are already generic, keep as-is
    overview_tokens = row["overview"]
    cast_tokens = " ".join(collapse_names(name) for name in row["cast"].split("  ")) \
        if "  " in row["cast"] else collapse_names(row["cast"])
    director_tokens = collapse_names(row["director"])
    return f"{genre_tokens} {overview_tokens} {cast_tokens} {director_tokens} {director_tokens}"
    # director repeated once to give it slightly more weight (optional trick)

movies["tags"] = movies.apply(build_tags, axis=1)
movies["tags"] = movies["tags"].str.lower()

# ---------------------------------------------------------------------------
# 3. VECTORIZE WITH TF-IDF
# ---------------------------------------------------------------------------
tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
tag_vectors = tfidf.fit_transform(movies["tags"])

# ---------------------------------------------------------------------------
# 4. COSINE SIMILARITY MATRIX
# ---------------------------------------------------------------------------
similarity_matrix = cosine_similarity(tag_vectors)

# Map title -> row index for fast lookup
title_to_index = pd.Series(movies.index, index=movies["title"].str.lower())


# ---------------------------------------------------------------------------
# 5. RECOMMENDATION FUNCTION
# ---------------------------------------------------------------------------
def recommend(title: str, top_n: int = 5):
    """
    Return the top_n movies most similar (by content) to `title`.
    """
    key = title.lower().strip()
    if key not in title_to_index:
        print(f"'{title}' not found in the dataset.")
        close_matches = [t for t in movies["title"] if key in t.lower()]
        if close_matches:
            print(f"Did you mean: {', '.join(close_matches)}?")
        return []

    idx = title_to_index[key]
    scores = list(enumerate(similarity_matrix[idx]))
    # sort by similarity score, excluding the movie itself (index == idx)
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]

    recommendations = movies.iloc[[i for i, _ in scores]]["title"].tolist()
    return recommendations


# ---------------------------------------------------------------------------
# 6. TEST THE SYSTEM
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_titles = ["The Dark Knight", "Inception", "Toy Story", "Titanic", "John Wick"]

    for t in test_titles:
        print(f"\nBecause you watched '{t}', you might also like:")
        recs = recommend(t, top_n=5)
        for i, r in enumerate(recs, start=1):
            print(f"  {i}. {r}")

    # Cold-start example: a title not in the dataset
    print("\n--- Cold-start example ---")
    recommend("Some Random New Movie Not In Dataset")