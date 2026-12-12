import numpy as np
import pandas as pd
import streamlit as st
import requests
import os

API_URL = os.getenv("RECOMMENDER_API_URL", "http://localhost:8000/recommend")
st.set_page_config(page_title="Semantic Movie Recommender", layout="wide")

@st.cache_resource
def load_data():
    df = pd.read_parquet("movies_clean.parquet")
    embeddings = np.load("movie_embeddings.npy")
    # Map lowercase title -> row index
    title_to_idx = pd.Series(df.index, index=df["title"].str.lower()).drop_duplicates()
    return df, embeddings, title_to_idx
df, embeddings, title_to_idx = load_data()

def recommend_for_user_profile(
    liked_titles: list[str],
    top_n: int = 10,
    min_votes: int = 200,
    quality_weight: float = 0.25,
    lang_filter: list[str] | None = None,
):
    # 1. Resolve valid indices for the user's liked movies
    liked_indices = [
        title_to_idx[t.lower()]
        for t in liked_titles
        if t.lower() in title_to_idx
    ]
    if not liked_indices:
        return pd.DataFrame()

    # 2. Build User Profile Vector (mean of liked embeddings, re-normalized to unit length)
    user_vec = embeddings[liked_indices].mean(axis=0)
    norm = np.linalg.norm(user_vec)
    if norm > 0:
        user_vec = user_vec / norm

    # 3. Cosine similarity via fast matrix-vector dot product
    sim_scores = embeddings @ user_vec

    # 4. Filter out already-liked movies and apply constraints
    candidates = df[
        ["title", "original_language", "release_year", "vote_average", "vote_count", "weighted_rating", "overview"]
    ].copy()
    candidates["semantic_match"] = sim_scores

    candidates = candidates.drop(index=liked_indices)
    candidates = candidates[candidates["vote_count"] >= min_votes]

    if lang_filter:
        candidates = candidates[candidates["original_language"].isin(lang_filter)]

    # 5. Blend semantic match + normalized Bayesian rating
    norm_rating = candidates["weighted_rating"] / 10.0
    candidates["final_score"] = (
        (1 - quality_weight) * candidates["semantic_match"]
        + quality_weight * norm_rating
    )
    return (
        candidates.sort_values("final_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    
# --- Load data ---
# --- Streamlit UI ---
st.title("🎬 Semantic Movie Recommendation Engine")
st.markdown("Select **3 to 5 movies you love** to build a personalized taste profile using dense plot embeddings.")

with st.sidebar:
    st.header("Tuning Controls")
    top_n = st.slider("Number of recommendations", 5, 25, 10)
    min_votes = st.number_input("Minimum vote count", min_value=0, max_value=10000, value=300, step=100)
    quality_weight = st.slider(
        "Quality vs. Plot Similarity Weight",
        min_value=0.0,
        max_value=0.8,
        value=0.25,
        step=0.05,
        help="0.0 = Pure plot/theme similarity | Higher = Boosts critically acclaimed hits",
    )
    available_langs = sorted(df["original_language"].dropna().unique().tolist())
    # Store as full name 
    #lang_dict = {lang: f"{lang} ({lang_dict[lang]})" for lang in available_langs}
    # available_langs = [lang_dict[lang] for lang in available_langs]
    selected_langs = st.multiselect("Filter by language (optional)", available_langs)

# Default suggestions if present in dataset
all_titles = df["title"].tolist()
defaults = [t for t in ["Inception", "Interstellar", "The Prestige"] if t in all_titles]
liked_movies = st.multiselect(
    "Pick your favorite movies:",
    options=all_titles,
    default=defaults,
    max_selections=5,
)
if st.button("Generate Recommendations", type="primary"):
    if not liked_movies:
        st.warning("Please select at least one movie to generate recommendations.")
    else:
        results = recommend_for_user_profile(
            liked_titles=liked_movies,
            top_n=top_n,
            min_votes=min_votes,
            quality_weight=quality_weight,
            lang_filter=selected_langs or None,
        )
        if results.empty:
            st.info("No matches found with current filters. Try lowering the minimum vote count.")
        else:
            st.subheader(f"Top {len(results)} Picks Based on Your Profile")
            display_cols = ["title", "original_language", "release_year", "vote_average", "vote_count", "semantic_match", "final_score"]
            st.dataframe(
                results[display_cols].style.format({
                    "release_year": "{:.0f}",
                    "vote_average": "{:.1f}",
                    "semantic_match": "{:.3f}",
                    "final_score": "{:.3f}",
                }),
                use_container_width=True,
            )
            with st.expander("Read Plot Overviews of Recommended Movies"):
                for _, row in results.iterrows():
                    st.markdown(f"**{row['title']} ({int(row['release_year']) if pd.notna(row['release_year']) else 'N/A'})** — Match: `{row['semantic_match']:.2f}`")
                    st.caption(row["overview"])
