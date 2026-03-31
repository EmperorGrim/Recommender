import streamlit as st
import pandas as pd
from src.hybrid import get_top, hybrid

# Load data
df1 = pd.read_csv("data/movies.csv")

st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("🎬 Hybrid Movie Recommendation System")

st.sidebar.header("User Input")

user_id = st.sidebar.number_input("Enter User ID", min_value=0)

if st.sidebar.button("Recommend"):

    with st.spinner("Finding best movies for you... 🍿"):
        recs = get_top(user_id, k=10)

    if len(recs) == 0:
        st.warning("No recommendations found")
    
    else:
        st.subheader("Top Picks For You 🎯")

        for movie_id in recs:

            movie_row = df1[df1['movieId'] == movie_id]

            if movie_row.empty:
                continue

            title = str(movie_row.iloc[0]['title'])
            genres = str(movie_row.iloc[0]['genres'])

            try:
                score = hybrid(user_id, movie_id)
            except:
                score = 0

            st.markdown(f"### 🎥 {title}")
            st.write(f"**Genres:** {genres}")
            st.write(f"⭐ Score: {round(score, 2)}")

            st.caption(
                "💡 Recommended because it matches your preferences and similar users liked it."
            )

            st.divider()