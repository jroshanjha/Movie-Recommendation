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

import base64
import hashlib
import html
import pandas as pd
import plotly.express as px
import streamlit as st
from recommender import MovieRecommenderEngine

st.set_page_config(page_title="Semantic Movie Recommender", page_icon="🎬", layout="wide")

@st.cache_resource
def get_engine():
    return MovieRecommenderEngine()

engine = get_engine()

@st.cache_data
def get_metadata():
    titles = engine.df["title"].dropna().unique().tolist()
    langs = sorted(engine.df["original_language"].dropna().unique().tolist())
    return titles, langs

def make_poster_svg(title: str, year: int, lang: str, rating: float) -> str:
    """Generates a sleek, deterministic gradient SVG poster card with zero external APIs."""
    palettes = [
        ("#1e3c72", "#2a5298"),  # Deep Cinema Blue
        ("#42275a", "#734b6d"),  # Royal Twilight Purple
        ("#134e5e", "#71b280"),  # Emerald Teal
        ("#8e0e00", "#1f1c18"),  # Crimson Noir
        ("#232526", "#414345"),  # Slate Charcoal
        ("#3a1c71", "#d76d77"),  # Sunset Neon
    ]
    idx = int(hashlib.md5(title.encode("utf-8")).hexdigest(), 16) % len(palettes)
    c1, c2 = palettes[idx]

    safe_title = html.escape(title if len(title) <= 34 else title[:31] + "...")
    year_str = str(year) if year and year > 0 else "N/A"
    lang_str = html.escape(lang.upper())

    svg = f"""
    <svg xmlns="http://w3.org" width="400" height="220" viewBox="0 0 400 220">
      <defs>
        <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="{c1}" />
          <stop offset="100%" stop-color="{c2}" />
        </linearGradient>
      </defs>
      <rect width="400" height="220" rx="12" fill="url(#bg)" />
      <circle cx="360" cy="40" r="70" fill="rgba(255,255,255,0.06)" />
      <circle cx="40" cy="190" r="90" fill="rgba(255,255,255,0.05)" />
      <rect x="20" y="20" width="54" height="26" rx="6" fill="rgba(0,0,0,0.45)" />
      <text x="47" y="38" font-family="sans-serif" font-size="13" font-weight="bold" fill="#ffffff" text-anchor="middle">{lang_str}</text>
      <rect x="316" y="20" width="64" height="26" rx="6" fill="rgba(255,215,0,0.2)" />
      <text x="348" y="38" font-family="sans-serif" font-size="13" font-weight="bold" fill="#ffd700" text-anchor="middle">★ {rating:.1f}</text>
      <text x="20" y="155" font-family="sans-serif" font-size="19" font-weight="bold" fill="#ffffff">{safe_title}</text>
      <text x="20" y="182" font-family="sans-serif" font-size="14" fill="rgba(255,255,255,0.75)">Released: {year_str}</text>
    </svg>
    """.strip()

    b64 = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{b64}"

all_titles, available_langs = get_metadata()

# --- Header & KPI Strip ---
st.title("🎬 Semantic Movie & Mood Recommender")
st.markdown("Discover films by blending **favorite movies** and **natural-language mood prompts** using FAISS + Cross-Encoder re-ranking.")

m1, m2, m3 = st.columns(3)
m1.metric("Catalog Size", f"{len(engine.df):,} movies")
m2.metric("Languages Covered", f"{len(available_langs)}")
m3.metric("Retrieval Architecture", "FAISS + MiniLM Cross-Encoder")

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

            # --- TAB 1: Custom SVG Poster Cards ---
            with tab_cards:
                cols_per_row = 4
                for i in range(0, len(recs), cols_per_row):
                    row_cols = st.columns(cols_per_row)
                    for col, movie in zip(row_cols, recs[i : i + cols_per_row]):
                        with col:
                            with st.container(border=True):
                                poster_uri = make_poster_svg(
                                    movie["title"],
                                    movie["release_year"],
                                    movie["original_language"],
                                    movie["vote_average"],
                                )
                                st.image(poster_uri, use_container_width=True)
                                st.caption(f"🗳️ {movie['vote_count']:,} votes")
                                st.progress(
                                    min(float(movie["final_score"]), 1.0),
                                    text=f"Match Score: {movie['final_score']:.2f}",
                                )
                                with st.expander("Plot Summary"):
                                    st.write(movie["overview"] or "No overview available.")

                csv_bytes = results_df.drop(columns=["overview"]).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Watchlist (CSV)",
                    data=csv_bytes,
                    file_name="recommended_watchlist.csv",
                    mime="text/csv",
                )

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
                pool = engine.df[engine.df["vote_count"] >= min_votes]
                sample_bg = pool.sample(n=min(1500, len(pool)), random_state=42)[
                    ["title", "vote_average", "vote_count", "original_language"]
                ].copy()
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
                    "vote_average": "Rating (0–10)",
                    },
                    height=500,
                    )
                st.plotly_chart(fig_scatter, use_container_width=True)
