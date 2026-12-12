# FastAPI REST Endpoint (api.py)

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from recommender import MovieRecommenderEngine

import hashlib
import json
import os
import redis

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

engine: MovieRecommenderEngine | None = None
cache_client: redis.Redis | None = None

# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     global engine
#     engine = MovieRecommenderEngine()
#     yield

# app = FastAPI(title="Semantic Movie Recommender API", version="1.0.0", lifespan=lifespan)

# class RecommendRequest(BaseModel):
#     liked_titles: list[str] = Field(
#         default=[],
#         example=["Inception", "Interstellar"],
#         description="List of 1-5 favorite movie titles",
#     )
#     mood_query: str | None = Field(
#         default=None,
#         example="mind-bending time loop thriller in Korean",
#         description="Optional natural-language plot or vibe description",
#     )
#     top_n: int = Field(default=10, ge=1, le=50)
#     min_votes: int = Field(default=200, ge=0)
#     quality_weight: float = Field(default=0.25, ge=0.0, le=1.0)
#     lang_filter: list[str] | None = Field(default=None, example=["ko", "en"])
                                                                                                                                                                                            
# @app.post("/recommend")
# def get_recommendations(req: RecommendRequest):
#     if not req.liked_titles and not (req.mood_query and req.mood_query.strip()):
#         raise HTTPException(
#             status_code=400,
#             detail="Provide at least one movie in 'liked_titles' or a non-empty 'mood_query'.",
#         )

#     results = engine.recommend(
#         liked_titles=req.liked_titles,
#         mood_query=req.mood_query,
#         top_n=req.top_n,
#         min_votes=req.min_votes,
#         quality_weight=req.quality_weight,
#         lang_filter=req.lang_filter,
#     )
#     return {"count": len(results), "recommendations": results}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, cache_client
    engine = MovieRecommenderEngine()
    try:
        client = redis.from_url(REDIS_URL, decode_responses=True)
        client.ping()
        cache_client = client
    except redis.RedisError:
        cache_client = None
    yield


app = FastAPI(title="Semantic Movie Recommender API", version="1.1.0", lifespan=lifespan)


class RecommendRequest(BaseModel):
    liked_titles: list[str] = Field(default=[])
    mood_query: str | None = Field(default=None)
    top_n: int = Field(default=10, ge=1, le=50)
    min_votes: int = Field(default=200, ge=0)
    quality_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    lang_filter: list[str] | None = Field(default=None)
    use_reranker: bool = Field(default=True)


def _make_cache_key(req: RecommendRequest) -> str:
    # Normalize lists and strings so ordering differences still hit the cache
    normalized = {
        "liked_titles": sorted([t.strip().lower() for t in req.liked_titles]),
        "mood_query": (req.mood_query or "").strip().lower(),
        "top_n": req.top_n,
        "min_votes": req.min_votes,
        "quality_weight": round(req.quality_weight, 4),
        "lang_filter": sorted(req.lang_filter) if req.lang_filter else [],
        "use_reranker": req.use_reranker,
    }
    digest = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
    return f"rec:v1:{digest}"


@app.post("/recommend")
def get_recommendations(req: RecommendRequest):
    if not req.liked_titles and not (req.mood_query and req.mood_query.strip()):
        raise HTTPException(
            status_code=400,
            detail="Provide at least one movie in 'liked_titles' or a non-empty 'mood_query'.",
        )

    cache_key = _make_cache_key(req)

    # 1. Check Redis cache first
    if cache_client:
        try:
            cached = cache_client.get(cache_key)
            if cached:
                payload = json.loads(cached)
                payload["cached"] = True
                return payload
        except redis.RedisError:
            pass

    # 2. Cache miss -> run FAISS + Cross-Encoder pipeline
    results = engine.recommend(
        liked_titles=req.liked_titles,
        mood_query=req.mood_query,
        top_n=req.top_n,
        min_votes=req.min_votes,
        quality_weight=req.quality_weight,
        lang_filter=req.lang_filter,
        use_reranker=req.use_reranker,
    )

    response_payload = {"count": len(results), "cached": False, "recommendations": results}

    # 3. Store response in Redis with TTL
    if cache_client and results:
        try:
            cache_client.setex(cache_key, CACHE_TTL_SECONDS, json.dumps(response_payload))
        except redis.RedisError:
            pass

    return response_payload
