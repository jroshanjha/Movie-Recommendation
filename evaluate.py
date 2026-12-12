import numpy as np
from recommender import MovieRecommenderEngine
import re
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

def recall_at_k(recommended_titles: list[str], relevant_titles: set[str], k: int) -> float:
    if not relevant_titles:
        return 0.0
    top_k = {t.lower() for t in recommended_titles[:k]}
    rel_lower = {t.lower() for t in relevant_titles}
    return len(top_k & rel_lower) / len(rel_lower)
def ndcg_at_k(recommended_titles: list[str], relevant_titles: set[str], k: int) -> float:
    rel_lower = {t.lower() for t in relevant_titles}
    dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank, title in enumerate(recommended_titles[:k], start=1)
        if title.lower() in rel_lower
    )
    ideal_hits = min(len(rel_lower), k)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0 
def generate_silver_eval_cases(df: pd.DataFrame, max_cases: int = 500, seed: int = 42) -> list[dict]:
    """
    Automatically generates up to `max_cases` evaluation queries from the catalog:
    1. Franchise/sequel holdout queries (given 1 installment, retrieve the other installments).
    2. Plot-overlap queries (given a movie's key overview terms, retrieve top TF-IDF plot siblings).
    """
    rng = np.random.default_rng(seed)
    popular = df[df["vote_count"] >= 300].copy().reset_index(drop=True)
    cases = []

    # --- Strategy A: Franchise Prefix Holdout ---
    popular["franchise_key"] = (
        popular["title"]
        .str.split(r":|\s-\s|\sPart\s|\s\d+$|\sII+$", regex=True)
        .str[0]
        .str.strip()
        .str.lower()
    )
    franchise_groups = (
        popular[popular["franchise_key"].str.len() >= 5]
        .groupby("franchise_key")["title"]
        .apply(list)
    )
    for titles in franchise_groups:
        unique_titles = list(dict.fromkeys(titles))
        if 2 <= len(unique_titles) <= 8:
            seed_movie = unique_titles[0]
            held_out = set(unique_titles[1:])
            cases.append({
                "type": "franchise",
                "liked_titles": [seed_movie],
                "mood_query": None,
                "relevant": held_out,
            })
            
# --- Strategy B: Synthetic Mood Query + TF-IDF Lexical Siblings ---
    remaining = max(0, max_cases - len(cases))
    if remaining > 0 and len(popular) > 50:
        tfidf = TfidfVectorizer(stop_words="english", max_features=8000)
        mat = tfidf.fit_transform(popular["overview"].fillna(""))
        feature_names = np.array(tfidf.get_feature_names_out())

        sample_indices = rng.choice(len(popular), size=min(remaining, len(popular)), replace=False)
        for idx in sample_indices:
            row_vec = mat[idx]
            if row_vec.nnz < 5:
                continue

            # Extract top 6 highest-TF-IDF terms from the plot as a synthetic mood prompt
            top_term_idx = row_vec.indices[np.argsort(row_vec.data)[::-1][:6]]
            synthetic_mood = " ".join(feature_names[top_term_idx])

            # Find top 5 closest lexical plot neighbors (excluding the movie itself)
            sims = linear_kernel(row_vec, mat).flatten()
            sims[idx] = -1.0
            neighbor_idx = np.argsort(sims)[::-1][:5]
            relevant_set = set(popular.iloc[neighbor_idx]["title"].tolist())

            cases.append({
                "type": "synthetic_mood",
                "liked_titles": [],
                "mood_query": synthetic_mood,
                "relevant": relevant_set,
            })

    return cases[:max_cases]

def run_mlflow_experiment(
    k: int = 10,
    max_cases: int = 500,  # 500
    quality_weights: list[float] = [0.0, 0.25],
    min_ndcg_threshold: float = 0.15,
):
    mlflow.set_experiment("semantic-movie-recommender")
    engine = MovieRecommenderEngine()
    eval_cases = generate_silver_eval_cases(engine.df, max_cases=max_cases)
    print(f"Generated {len(eval_cases)} automated evaluation queries.")
    best_reranked_ndcg = 0.0
    for use_reranker in [False, True]:
        for qw in quality_weights:
            run_name = f"{'rerank' if use_reranker else 'faiss_only'}_qw_{qw}"
            with mlflow.start_run(run_name=run_name):
                # Log parameters & model versions
                mlflow.log_params({
                    "bi_encoder": "all-MiniLM-L6-v2",
                    "cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2" if use_reranker else "none",
                    "use_reranker": use_reranker,
                    "quality_weight": qw,
                    "top_k": k,
                    "num_eval_queries": len(eval_cases),
                })
                recalls, ndcgs = [], []
                for case in eval_cases:
                    recs = engine.recommend(
                        liked_titles=case["liked_titles"],
                        mood_query=case["mood_query"],
                        top_n=k,
                        min_votes=200,
                        quality_weight=qw,
                        use_reranker=use_reranker,
                    )
                    rec_titles = [r["title"] for r in recs]
                    recalls.append(recall_at_k(rec_titles, case["relevant"], k))
                    ndcgs.append(ndcg_at_k(rec_titles, case["relevant"], k))
                mean_recall = float(np.mean(recalls))
                mean_ndcg = float(np.mean(ndcgs))
                mlflow.log_metrics({
                    f"recall_at_{k}": round(mean_recall, 4),
                    f"ndcg_at_{k}": round(mean_ndcg, 4),
                })
                print(f"[{run_name}] Recall@{k}: {mean_recall:.4f} | NDCG@{k}: {mean_ndcg:.4f}")
                if use_reranker and mean_ndcg > best_reranked_ndcg:
                    best_reranked_ndcg = mean_ndcg

    # CI/CD Quality Gate: fail build if ranking quality drops below baseline
    if best_reranked_ndcg < min_ndcg_threshold:
        raise RuntimeError(
            f"Quality gate failed: best NDCG@{k} ({best_reranked_ndcg:.4f}) < {min_ndcg_threshold}"
        )
# Curated evaluation benchmark: (query_input, expected_relevant_titles)
EVAL_CASES = [
    {
        "liked_titles": ["Inception"],
        "mood_query": "dreams inside dreams heist subconscious reality",
        "relevant": {"The Matrix", "Shutter Island", "Paprika", "Interstellar", "Memento"},
    },
    {
        "liked_titles": [],
        "mood_query": "astronaut stranded alone on Mars survival science",
        "relevant": {"The Martian", "Gravity", "Interstellar", "Apollo 13", "Moon"},
    },
    {
        "liked_titles": ["Parasite"],
        "mood_query": "class divide dark thriller wealthy family deception",
        "relevant": {"Burning", "Snowpiercer", "The Handmaiden", "Shoplifters", "Knives Out"},
    },
]

def run_benchmark(k: int = 10):
    engine = MovieRecommenderEngine()

    for mode_name, use_reranker in [("Stage 1 Only (FAISS Bi-Encoder)", False), ("Stage 1 + Stage 2 (Cross-Encoder)", True)]:
        recalls, ndcgs = [], []
        for case in EVAL_CASES:
            recs = engine.recommend(
                liked_titles=case["liked_titles"],
                mood_query=case["mood_query"],
                top_n=k,
                min_votes=100,
                quality_weight=0.15,
                use_reranker=use_reranker,
            )
            rec_titles = [r["title"] for r in recs]
            recalls.append(recall_at_k(rec_titles, case["relevant"], k))
            ndcgs.append(ndcg_at_k(rec_titles, case["relevant"], k))

        print(f"=== {mode_name} ===")
        print(f"Mean Recall@{k}: {np.mean(recalls):.4f}")
        print(f"Mean NDCG@{k}:   {np.mean(ndcgs):.4f}\n")

# if __name__ == "__main__":
#     run_benchmark(k=10)
    
if __name__ == "__main__":
    run_benchmark(k=10)
    run_mlflow_experiment(k=10, max_cases=500, quality_weights=[0.0, 0.25])
    
# max_cases = 500