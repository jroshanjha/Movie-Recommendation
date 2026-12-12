import os
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("RECOMMENDER_API_URL", "http://localhost:8000/recommend")
st.set_page_config(page_title="Semantic Movie Recommender", layout="wide")

@st.cache_data
def load_metadata():
    df = pd.read_parquet("movies_clean.parquet", columns=["title", "original_language"])
    titles = df["title"].dropna().unique().tolist()
    langs = sorted(df["original_language"].dropna().unique().tolist())
    return titles, langs

all_titles, available_langs = load_metadata()
st.title("🎬 Semantic Movie & Mood Recommender")
st.markdown("Combine **favorite movies** and a **free-text mood prompt** powered by FAISS + Cross-Encoder re-ranking.")

with st.sidebar:
    st.header("Search & Ranking Controls")
    top_n = st.slider("Number of recommendations", 5, 25, 10)
    min_votes = st.number_input("Minimum vote count", min_value=0, max_value=20000, value=300, step=100)
    quality_weight = st.slider(
        "Quality vs. Relevance Weight",
        min_value=0.0,
        max_value=0.8,
        value=0.25,
        step=0.05,
    )
    
    selected_langs = st.multiselect("Filter by language (optional)", available_langs)
    use_reranker = st.toggle("Enable Cross-Encoder Re-Ranking", value=True)
col1, col2 = st.columns(2)
with col1:
    defaults = [t for t in ["Inception", "The Prestige"] if t in all_titles]
    liked_movies = st.multiselect(
        "1. Pick up to 5 movies you like (optional):",
        options=all_titles,
        default=defaults,
        max_selections=5,
    )

with col2:
    mood_query = st.text_input(
        "2. Describe a mood, plot, or vibe (optional):",
        placeholder="e.g., mind-bending time loop thriller with a twist ending",
    )

if st.button("Get Recommendations", type="primary"):
    if not liked_movies and not mood_query.strip():
        st.warning("Please select at least one movie or enter a mood description.")
    else:
        payload = {
            "liked_titles": liked_movies,
            "mood_query": mood_query.strip() or None,
            "top_n": top_n,
            "min_votes": min_votes,
            "quality_weight": quality_weight,
            "lang_filter": selected_langs or None,
            "use_reranker": use_reranker,
        }

        with st.spinner("Searching FAISS index & re-ranking top candidates..."):
            try:
                resp = requests.post(API_URL, json=payload, timeout=15)
                resp.raise_for_status()
                data = resp.json()
                recs = data.get("recommendations", [])
            except requests.RequestException as exc:
                st.error(f"API request failed: {exc}")
                recs = []

        if not recs:
            st.info("No matches found. Try lowering the minimum vote count or broadening filters.")
        else:
            results_df = pd.DataFrame(recs)
            st.subheader(f"Top {len(results_df)} Personalized Picks")

            display_cols = [
                "title",
                "original_language",
                "release_year",
                "vote_average",
                "vote_count",
                "semantic_match",
                "rerank_score",
                "final_score",
            ]
            st.dataframe(
                results_df[display_cols].style.format({
                    "vote_average": "{:.1f}",
                    "semantic_match": "{:.3f}",
                    "rerank_score": "{:.3f}",
                    "final_score": "{:.3f}",
                }),
                use_container_width=True,
            )

            with st.expander("Plot Summaries"):
                for row in recs:
                    st.markdown(
                        f"**{row['title']} ({row['release_year']})** · "
                        f"Rerank Score: `{row['rerank_score']:.3f}` · Rating: `{row['vote_average']:.1f}`"
                    )
                    st.caption(row["overview"])
