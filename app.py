# import pandas as pd
# import streamlit as st
# from recommender import MovieRecommenderEngine

# st.set_page_config(page_title="Semantic Movie Recommender", layout="wide")

# @st.cache_resource
# def get_engine():
#     return MovieRecommenderEngine()

# engine = get_engine()

# @st.cache_data
# def get_metadata():
#     titles = engine.df["title"].dropna().unique().tolist()
#     langs = sorted(engine.df["original_language"].dropna().unique().tolist())
#     return titles, langs

# all_titles, available_langs = get_metadata()

# st.title("🎬 Semantic Movie & Mood Recommender")
# st.markdown("Combine **favorite movies** and a **free-text mood prompt** powered by FAISS + Cross-Encoder re-ranking.")

# with st.sidebar:
#     st.header("Search & Ranking Controls")
#     top_n = st.slider("Number of recommendations", 5, 25, 10)
#     min_votes = st.number_input("Minimum vote count", min_value=0, max_value=20000, value=300, step=100)
#     quality_weight = st.slider("Quality vs. Relevance Weight", 0.0, 0.8, 0.25, 0.05)
#     selected_langs = st.multiselect("Filter by language (optional)", available_langs)
#     use_reranker = st.toggle("Enable Cross-Encoder Re-Ranking", value=True)

# col1, col2 = st.columns(2)
# with col1:
#     defaults = [t for t in ["Inception", "The Prestige"] if t in all_titles]
#     liked_movies = st.multiselect(
#         "1. Pick up to 5 movies you like (optional):",
#         options=all_titles,
#         default=defaults,
#         max_selections=5,
#     )

# with col2:
#     mood_query = st.text_input(
#         "2. Describe a mood, plot, or vibe (optional):",
#         placeholder="e.g., mind-bending time loop thriller with a twist ending",
#     )

# if st.button("Get Recommendations", type="primary"):
#     if not liked_movies and not mood_query.strip():
#         st.warning("Please select at least one movie or enter a mood description.")
#     else:
#         with st.spinner("Searching FAISS index & re-ranking top candidates..."):
#             recs = engine.recommend(
#                 liked_titles=liked_movies,
#                 mood_query=mood_query.strip() or None,
#                 top_n=top_n,
#                 min_votes=min_votes,
#                 quality_weight=quality_weight,
#                 lang_filter=selected_langs or None,
#                 use_reranker=use_reranker,
#             )

#         if not recs:
#             st.info("No matches found. Try lowering the minimum vote count or broadening filters.")
#         else:
#             results_df = pd.DataFrame(recs)
#             st.subheader(f"Top {len(results_df)} Personalized Picks")
#             display_cols = [
#                 "title", "original_language", "release_year",
#                 "vote_average", "vote_count", "semantic_match",
#                 "rerank_score", "final_score",
#             ]
#             st.dataframe(
#                 results_df[display_cols].style.format({
#                     "vote_average": "{:.1f}",
#                     "semantic_match": "{:.3f}",
#                     "rerank_score": "{:.3f}",
#                     "final_score": "{:.3f}",
#                 }),
#                 use_container_width=True,
#             )

#             with st.expander("Plot Summaries"):
#                 for row in recs:
#                     st.markdown(
#                         f"**{row['title']} ({row['release_year']})** · "
#                         f"Rerank Score: `{row['rerank_score']:.3f}` · Rating: `{row['vote_average']:.1f}`"
#                     )
#                     st.caption(row["overview"])

import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from recommender import MovieRecommenderEngine

st.set_page_config(page_title="Semantic Movie Recommender", page_icon="🎬", layout="wide")

TMDB_API_KEY = os.getenv("TMDB_API_KEY") or st.secrets.get("TMDB_API_KEY", None)

@st.cache_resource
def get_engine():
    return MovieRecommenderEngine()

engine = get_engine()

@st.cache_data
def get_metadata():
    titles = engine.df["title"].dropna().unique().tolist()
    langs = sorted(engine.df["original_language"].dropna().unique().tolist())
    return titles, langs

@st.cache_data(ttl=86400)
def fetch_poster_url(tmdb_id: int) -> str | None:
    if not TMDB_API_KEY:
        return None
    try:
        resp = requests.get(
            f"https://themoviedb.org{tmdb_id}",
            params={"api_key": TMDB_API_KEY},
            timeout=3,
        )
        if resp.status_code == 200:
            path = resp.json().get("poster_path")
            if path:
                return f"https://tmdb.org{path}"
    except requests.RequestException:
        pass
    return None

all_titles, available_langs = get_metadata()

# --- Header & KPI Summary ---
st.title("🎬 Semantic Movie & Mood Recommender")
st.markdown("Discover movies by blending **favorite films** and **natural-language mood prompts** using FAISS + Cross-Encoder re-ranking.")

m1, m2, m3 = st.columns(3)
m1.metric("Catalog Size", f"{len(engine.df):,} movies")
m2.metric("Languages Covered", f"{len(available_langs)}")
m3.metric("Retrieval Engine", "FAISS + MiniLM Cross-Encoder")

st.divider()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("🎛️ Tuning Controls")
    top_n = st.slider("Number of recommendations", 4, 20, 8, step=2)
    min_votes = st.number_input("Minimum vote count", min_value=0, max_value=20000, value=300, step=100)
    quality_weight = st.slider(
        "Quality vs. Relevance Weight",
        min_value=0.0,
        max_value=0.8,
        value=0.25,
        step=0.05,
        help="0.0 = Pure plot match | Higher = Boosts critically acclaimed hits",
    )
    selected_langs = st.multiselect("Filter by language (optional)", available_langs)
    use_reranker = st.toggle("Enable Cross-Encoder Re-Ranking", value=True)

# --- Search Inputs ---
col1, col2 = st.columns(2)
with col1:
    defaults = [t for t in ["Inception", "The Prestige"] if t in all_titles]
    liked_movies = st.multiselect(
        "1. Pick up to 5 movies you love:",
        options=all_titles,
        default=defaults,
        max_selections=5,
    )

with col2:
    mood_query = st.text_input(
        "2. Describe a mood, plot, or vibe:",
        placeholder="e.g., mind-bending time loop thriller with a twist ending",
    )

if st.button("✨ Generate Recommendations", type="primary", use_container_width=True):
    if not liked_movies and not mood_query.strip():
        st.warning("Please select at least one movie or enter a mood description.")
    else:
        with st.spinner("Searching FAISS index & re-ranking top candidates..."):
            recs = engine.recommend(
                liked_titles=liked_movies,
                mood_query=mood_query.strip() or None,
                top_n=top_n,
                min_votes=min_votes,
                quality_weight=quality_weight,
                lang_filter=selected_langs or None,
                use_reranker=use_reranker,
            )

        if not recs:
            st.info("No matches found. Try lowering the minimum vote count or clearing language filters.")
        else:
            results_df = pd.DataFrame(recs)

            tab_cards, tab_scores, tab_explore = st.tabs([
                "🍿 Visual Movie Cards",
                "📊 Relevance & Score Breakdown",
                "🌌 Rating vs. Popularity Map",
            ])

            # --- TAB 1: Visual Poster Grid ---
            with tab_cards:
                cols_per_row = 4
                for i in range(0, len(recs), cols_per_row):
                    row_cols = st.columns(cols_per_row)
                    for col, movie in zip(row_cols, recs[i : i + cols_per_row]):
                        with col:
                            with st.container(border=True):
                                poster = fetch_poster_url(movie["id"])
                                if poster:
                                    st.image(poster, use_container_width=True)
                                st.markdown(f"**{movie['title']}** ({movie['release_year']})")
                                st.caption(
                                    f"⭐ **{movie['vote_average']:.1f}** ({movie['vote_count']:,} votes) · "
                                    f"🌐 `{movie['original_language'].upper()}`"
                                )
                                st.progress(
                                    min(float(movie["final_score"]), 1.0),
                                    text=f"Match Score: {movie['final_score']:.2f}",
                                )
                                with st.expander("Plot Summary"):
                                    st.write(movie["overview"] or "No overview available.")

            # --- TAB 2: Score Comparison Bar Chart ---
            with tab_scores:
                st.subheader("How Each Movie Scored")
                melted = results_df.melt(
                    id_vars=["title"],
                    value_vars=["semantic_match", "rerank_score", "final_score"],
                    var_name="Metric",
                    value_name="Score",
                )
                metric_labels = {
                    "semantic_match": "1. FAISS Bi-Encoder",
                    "rerank_score": "2. Cross-Encoder Rerank",
                    "final_score": "3. Final Blended Score",
                }
                melted["Metric"] = melted["Metric"].map(metric_labels)

                fig_bar = px.bar(
                    melted,
                    x="Score",
                    y="title",
                    color="Metric",
                    barmode="group",
                    orientation="h",
                    height=max(400, len(results_df) * 45),
                    color_discrete_sequence=["#636EFA", "#00CC96", "#FFA15A"],
                )
                fig_bar.update_layout(
                    yaxis={"categoryorder": "total ascending", "title": ""},
                    xaxis={"range": [0, 1.05], "title": "Score (0 to 1)"},
                    legend_title_text="Scoring Stage",
                )
                st.plotly_chart(fig_bar, use_container_width=True)

                st.dataframe(
                    results_df[
                        ["title", "original_language", "release_year", "vote_average", "vote_count", "semantic_match", "rerank_score", "final_score"]
                    ].style.format({
                        "vote_average": "{:.1f}",
                        "semantic_match": "{:.3f}",
                        "rerank_score": "{:.3f}",
                        "final_score": "{:.3f}",
                    }),
                    use_container_width=True,
                )

            # --- TAB 3: Rating vs Popularity Scatter ---
            with tab_explore:
                st.subheader("Where Your Recommendations Sit in the Catalog")
                sample_bg = engine.df[engine.df["vote_count"] >= min_votes].sample(
                    n=min(1500, len(engine.df[engine.df["vote_count"] >= min_votes])),
                    random_state=42,
                )[["title", "vote_average", "vote_count", "original_language"]].copy()
                sample_bg["Group"] = "Catalog Baseline"

                fg = results_df[["title", "vote_average", "vote_count", "original_language"]].copy()
                fg["Group"] = "Recommended Pick"

                plot_df = pd.concat([sample_bg, fg], ignore_index=True)

                fig_scatter = px.scatter(
                    plot_df,
                    x="vote_count",
                    y="vote_average",
                    color="Group",
                    hover_name="title",
                    hover_data=["original_language"],
                    log_x=True,
                    size=[14 if g == "Recommended Pick" else 5 for g in plot_df["Group"]],
                    color_discrete_map={
                        "Catalog Baseline": "rgba(150, 150, 150, 0.35)",
                        "Recommended Pick": "#FF4B4B",
                    },
                    labels={
                        "vote_count": "Vote Count (Log Scale)",
                        "vote_average": "TMDB Rating (0–10)",
                    },
                    height=500,
                )
                st.plotly_chart(fig_scatter, use_container_width=True)
