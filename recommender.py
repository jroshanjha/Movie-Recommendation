# recommender.py
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer , CrossEncoder
import faiss


# class MovieRecommenderEngine:
#     def __init__(
#         self,
#         parquet_path: str = "movies_clean.parquet",
#         embeddings_path: str = "movie_embeddings.npy",
#         faiss_path: str = "movies.faiss",
#         model_name: str = "all-MiniLM-L6-v2",
#     ):
#         self.df = pd.read_parquet(parquet_path)
#         self.embeddings = np.load(embeddings_path).astype(np.float32)
#         self.index = faiss.read_index(faiss_path)
#         self.model = SentenceTransformer(model_name)
#         self.title_to_idx = pd.Series(
#             self.df.index, index=self.df["title"].str.lower()
#         ).drop_duplicates()

#     def recommend(
#         self,
#         liked_titles: list[str] | None = None,
#         mood_query: str | None = None,
#         top_n: int = 10,
#         min_votes: int = 200,
#         quality_weight: float = 0.25,
#         lang_filter: list[str] | None = None,
#     ) -> list[dict]:
#         vectors = []
#         excluded_indices = set()

#         # 1. Encode liked movies into a profile vector
#         if liked_titles:
#             liked_indices = [
#                 self.title_to_idx[t.strip().lower()]
#                 for t in liked_titles
#                 if t.strip().lower() in self.title_to_idx
#             ]
#             if liked_indices:
#                 excluded_indices.update(liked_indices)
#                 profile_vec = self.embeddings[liked_indices].mean(axis=0)
#                 profile_vec /= np.linalg.norm(profile_vec)
#                 vectors.append(profile_vec)

#         # 2. Encode free-text mood query (e.g., "mind-bending time loop thriller in Korean")
#         if mood_query and mood_query.strip():
#             mood_vec = self.model.encode(
#                 [mood_query.strip()], normalize_embeddings=True
#             )[0].astype(np.float32)
#             vectors.append(mood_vec)

#         if not vectors:
#             return []

#         # 3. Combine liked-movie taste + free-text mood into one unit query vector
#         query_vec = np.mean(vectors, axis=0).astype(np.float32)
#         query_vec /= np.linalg.norm(query_vec)

#         # 4. Over-fetch from FAISS (e.g., top 500) so post-filters still leave plenty of hits
#         fetch_k = min(max(top_n * 50, 500), self.index.ntotal)
#         scores, indices = self.index.search(query_vec.reshape(1, -1), fetch_k)

#         valid_mask = indices[0] != -1
#         cand_indices = indices[0][valid_mask]
#         cand_scores = scores[0][valid_mask]

#         # 5. Slice only the top candidates from DataFrame (fast, low memory)
#         candidates = self.df.iloc[cand_indices][
#             [
#                 "id",
#                 "title",
#                 "original_language",
#                 "release_year",
#                 "vote_average",
#                 "vote_count",
#                 "weighted_rating",
#                 "overview",
#             ]
#         ].copy()
#         candidates["semantic_match"] = cand_scores

#         # 6. Apply exclusions, language filter, and minimum vote threshold
#         if excluded_indices:
#             candidates = candidates[~candidates.index.isin(excluded_indices)]

#         candidates = candidates[candidates["vote_count"] >= min_votes]

#         if lang_filter:
#             candidates = candidates[candidates["original_language"].isin(lang_filter)]

#         if candidates.empty:
#             return []

#         # 7. Blend semantic match + normalized Bayesian weighted rating
#         norm_rating = candidates["weighted_rating"] / 10.0
#         candidates["final_score"] = (
#             (1 - quality_weight) * candidates["semantic_match"]
#             + quality_weight * norm_rating
#         )

#         top_df = (
#             candidates.sort_values("final_score", ascending=False)
#             .head(top_n)
#             .assign(
#                 release_year=lambda x: x["release_year"].fillna(0).astype(int),
#                 semantic_match=lambda x: x["semantic_match"].round(4),
#                 final_score=lambda x: x["final_score"].round(4),
#             )
#         )

#         return top_df.to_dict(orient="records")
    

# class MovieRecommenderEngine:
#     def __init__(
#         self,
#         parquet_path: str = "movies_clean.parquet",
#         embeddings_path: str = "movie_embeddings.npy",
#         faiss_path: str = "movies.faiss",
#         bi_encoder_name: str = "all-MiniLM-L6-v2",
#         cross_encoder_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
#     ):
#         self.df = pd.read_parquet(parquet_path)
#         self.embeddings = np.load(embeddings_path).astype(np.float32)
#         self.index = faiss.read_index(faiss_path)
#         self.bi_encoder = SentenceTransformer(bi_encoder_name)
#         self.cross_encoder = CrossEncoder(cross_encoder_name, max_length=256)

#         self.title_to_idx = pd.Series(
#             self.df.index, index=self.df["title"].str.lower()
#         ).drop_duplicates()
    
#     @staticmethod
#     def _sigmoid(x: np.ndarray) -> np.ndarray:
#         return 1.0 / (1.0 + np.exp(-x))

#     def recommend(
#         self,
#         liked_titles: list[str] | None = None,
#         mood_query: str | None = None,
#         top_n: int = 10,
#         min_votes: int = 200,
#         quality_weight: float = 0.25,
#         lang_filter: list[str] | None = None,
#         use_reranker: bool = True,
#     ) -> list[dict]:
#         vectors = []
#         excluded_indices = set()
#         valid_liked_titles = []

#         # 1. Build profile vector from liked movies
#         if liked_titles:
#             for t in liked_titles:
#                 key = t.strip().lower()
#                 if key in self.title_to_idx:
#                     idx = self.title_to_idx[key]
#                     excluded_indices.add(idx)
#                     valid_liked_titles.append(self.df.loc[idx, "title"])

#             if excluded_indices:
#                 profile_vec = self.embeddings[list(excluded_indices)].mean(axis=0)
#                 profile_vec /= np.linalg.norm(profile_vec)
#                 vectors.append(profile_vec)

#         # 2. Encode free-text mood query
#         clean_mood = mood_query.strip() if mood_query else ""
#         if clean_mood:
#             mood_vec = self.bi_encoder.encode(
#                 [clean_mood], normalize_embeddings=True
#             )[0].astype(np.float32)
#             vectors.append(mood_vec)

#         if not vectors:
#             return []

#         # 3. Stage 1 Retrieval: FAISS search
#         query_vec = np.mean(vectors, axis=0).astype(np.float32)
#         query_vec /= np.linalg.norm(query_vec)

#         fetch_k = min(max(top_n * 50, 500), self.index.ntotal)
#         scores, indices = self.index.search(query_vec.reshape(1, -1), fetch_k)

#         valid_mask = indices[0] != -1
#         cand_indices = indices[0][valid_mask]
#         cand_scores = scores[0][valid_mask]

#         candidates = self.df.iloc[cand_indices][
#             [
#                 "id",
#                 "title",
#                 "original_language",
#                 "release_year",
#                 "vote_average",
#                 "vote_count",
#                 "weighted_rating",
#                 "overview",
#             ]
#         ].copy()
#         candidates["semantic_match"] = cand_scores

#         # 4. Apply metadata filters
#         if excluded_indices:
#             candidates = candidates[~candidates.index.isin(excluded_indices)]
#         candidates = candidates[candidates["vote_count"] >= min_votes]
#         if lang_filter:
#             candidates = candidates[candidates["original_language"].isin(lang_filter)]

#         if candidates.empty:
#             return []

#         # Keep top 50 bi-encoder hits for Stage 2 Cross-Encoder re-ranking
#         candidates = candidates.sort_values("semantic_match", ascending=False).head(50)

#         # 5. Stage 2 Re-Ranking: Cross-Encoder on top 50 candidates
#         if use_reranker:
#             query_parts = []
#             if clean_mood:
#                 query_parts.append(clean_mood)
#             if valid_liked_titles:
#                 query_parts.append(f"Movies similar to {', '.join(valid_liked_titles)}")
#             rerank_query = ". ".join(query_parts)

#             pairs = [
#                 (rerank_query, f"{row.title}: {row.overview}")
#                 for row in candidates.itertuples()
#             ]
#             raw_logits = self.cross_encoder.predict(pairs, batch_size=32)
#             candidates["rerank_score"] = self._sigmoid(np.array(raw_logits))
#             relevance_col = "rerank_score"
#         else:
#             candidates["rerank_score"] = candidates["semantic_match"]
#             relevance_col = "semantic_match"

#         # 6. Blend relevance score + Bayesian weighted rating
#         norm_rating = candidates["weighted_rating"] / 10.0
#         candidates["final_score"] = (
#             (1 - quality_weight) * candidates[relevance_col]
#             + quality_weight * norm_rating
#         )

#         top_df = (
#             candidates.sort_values("final_score", ascending=False)
#             .head(top_n)
#             .assign(
#                 release_year=lambda x: x["release_year"].fillna(0).astype(int),
#                 semantic_match=lambda x: x["semantic_match"].round(4),
#                 rerank_score=lambda x: x["rerank_score"].round(4),
#                 final_score=lambda x: x["final_score"].round(4),
#             )
#         )

#         return top_df.to_dict(orient="records")

class MovieRecommenderEngine:
    def __init__(
        self,
        parquet_path: str = "movies_clean.parquet",
        embeddings_path: str = "movie_embeddings.npy",
        faiss_path: str = "movies.faiss",
        bi_encoder_name: str = "all-MiniLM-L6-v2",
        cross_encoder_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.df = pd.read_parquet(parquet_path)
        self.embeddings = np.load(embeddings_path).astype(np.float32)
        self.index = faiss.read_index(faiss_path)
        self.bi_encoder = SentenceTransformer(bi_encoder_name)
        self.cross_encoder = CrossEncoder(cross_encoder_name, max_length=256)

        # Sort by vote_count descending so duplicate titles map to the most popular movie
        sorted_titles = (
            self.df.sort_values("vote_count", ascending=False)["title"]
            .str.strip()
            .str.lower()
        )
        title_series = pd.Series(sorted_titles.index, index=sorted_titles)
        self.title_to_idx = title_series[~title_series.index.duplicated(keep="first")]

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def recommend(
        self,
        liked_titles: list[str] | None = None,
        mood_query: str | None = None,
        top_n: int = 10,
        min_votes: int = 200,
        quality_weight: float = 0.25,
        lang_filter: list[str] | None = None,
        use_reranker: bool = True,
    ) -> list[dict]:
        vectors = []
        excluded_indices = set()
        valid_liked_titles = []

        # 1. Build profile vector from liked movies
        if liked_titles:
            for t in liked_titles:
                key = t.strip().lower()
                if key in self.title_to_idx:
                    idx = int(self.title_to_idx[key])
                    excluded_indices.add(idx)
                    valid_liked_titles.append(self.df.loc[idx, "title"])

            if excluded_indices:
                profile_vec = self.embeddings[list(excluded_indices)].mean(axis=0)
                profile_vec /= np.linalg.norm(profile_vec)
                vectors.append(profile_vec)

        # 2. Encode free-text mood query
        clean_mood = mood_query.strip() if mood_query else ""
        if clean_mood:
            mood_vec = self.bi_encoder.encode(
                [clean_mood], normalize_embeddings=True
            )[0].astype(np.float32)
            vectors.append(mood_vec)

        if not vectors:
            return []

        # 3. Stage 1 Retrieval: FAISS search
        query_vec = np.mean(vectors, axis=0).astype(np.float32)
        query_vec /= np.linalg.norm(query_vec)

        fetch_k = min(max(top_n * 50, 500), self.index.ntotal)
        scores, indices = self.index.search(query_vec.reshape(1, -1), fetch_k)

        valid_mask = indices[0] != -1
        cand_indices = indices[0][valid_mask]
        cand_scores = scores[0][valid_mask]

        candidates = self.df.iloc[cand_indices][
            [
                "id",
                "title",
                "original_language",
                "release_year",
                "vote_average",
                "vote_count",
                "weighted_rating",
                "overview",
            ]
        ].copy()
        candidates["semantic_match"] = cand_scores

        # 4. Apply metadata filters
        if excluded_indices:
            candidates = candidates[~candidates.index.isin(excluded_indices)]
        candidates = candidates[candidates["vote_count"] >= min_votes]
        if lang_filter:
            candidates = candidates[candidates["original_language"].isin(lang_filter)]

        if candidates.empty:
            return []

        # Keep top 50 bi-encoder hits for Stage 2 Cross-Encoder re-ranking
        candidates = candidates.sort_values("semantic_match", ascending=False).head(50)

        # 5. Stage 2 Re-Ranking: Cross-Encoder on top 50 candidates
        if use_reranker:
            query_parts = []
            if clean_mood:
                query_parts.append(clean_mood)
            if valid_liked_titles:
                query_parts.append(f"Movies similar to {', '.join(valid_liked_titles)}")
            rerank_query = ". ".join(query_parts)

            pairs = [
                (rerank_query, f"{row.title}: {row.overview}")
                for row in candidates.itertuples()
            ]
            raw_logits = self.cross_encoder.predict(pairs, batch_size=32)
            candidates["rerank_score"] = self._sigmoid(np.array(raw_logits))
            relevance_col = "rerank_score"
        else:
            candidates["rerank_score"] = candidates["semantic_match"]
            relevance_col = "semantic_match"

        # 6. Blend relevance score + Bayesian weighted rating
        norm_rating = candidates["weighted_rating"] / 10.0
        candidates["final_score"] = (
            (1 - quality_weight) * candidates[relevance_col]
            + quality_weight * norm_rating
        )

        top_df = (
            candidates.sort_values("final_score", ascending=False)
            .head(top_n)
            .assign(
                release_year=lambda x: x["release_year"].fillna(0).astype(int),
                semantic_match=lambda x: x["semantic_match"].round(4),
                rerank_score=lambda x: x["rerank_score"].round(4),
                final_score=lambda x: x["final_score"].round(4),
            )
        )

        return top_df.to_dict(orient="records")
    
# (Note: Add use_reranker: bool = True to RecommendRequest 
#  in api.py and pass use_reranker=req.use_reranker into engine.recommend(...)  
#  so clients can toggle re-ranking on or off).
