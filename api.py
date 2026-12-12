from contextlib import asynccontextmanager
import hashlib
import json
import os
import random
import time
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
import redis
from recommender import MovieRecommenderEngine

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
AB_RERANK_TRAFFIC_PCT = int(os.getenv("AB_RERANK_TRAFFIC_PCT", "50"))  # 0-100%

engine: MovieRecommenderEngine | None = None
cache_client: redis.Redis | None = None

# --- Prometheus Metrics ---
REQUEST_COUNT = Counter(
    "recommender_requests_total",
    "Total recommendation requests",
    ["variant", "cache_status"],
)
REQUEST_LATENCY = Histogram(
    "recommender_latency_seconds",
    "Recommendation request latency in seconds",
    ["variant", "cache_status"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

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

app = FastAPI(title="Semantic Movie Recommender API", version="1.2.0", lifespan=lifespan)

class RecommendRequest(BaseModel):
    user_id: str | None = Field(default=None, description="Optional user ID for sticky A/B assignment")
    liked_titles: list[str] = Field(default=[])
    mood_query: str | None = Field(default=None)
    top_n: int = Field(default=10, ge=1, le=50)
    min_votes: int = Field(default=200, ge=0)
    quality_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    lang_filter: list[str] | None = Field(default=None)
    use_reranker: bool | None = Field(
        default=None,
        description="Leave None for automatic A/B traffic splitting, or True/False to override",
    )

def _assign_ab_variant(req: RecommendRequest) -> tuple[str, bool]:
    """Returns (variant_name, use_reranker_bool)."""
    if req.use_reranker is not None:
        return ("cross_encoder" if req.use_reranker else "faiss_only"), req.use_reranker

    if req.user_id:
        bucket = int(hashlib.sha256(req.user_id.strip().encode()).hexdigest(), 16) % 100
    else:
        bucket = random.randint(0, 99)

    use_rerank = bucket < AB_RERANK_TRAFFIC_PCT
    return ("cross_encoder" if use_rerank else "faiss_only"), use_rerank

def _make_cache_key(req: RecommendRequest, variant: str) -> str:
    normalized = {
        "variant": variant,
        "liked_titles": sorted([t.strip().lower() for t in req.liked_titles]),
        "mood_query": (req.mood_query or "").strip().lower(),
        "top_n": req.top_n,
        "min_votes": req.min_votes,
        "quality_weight": round(req.quality_weight, 4),
        "lang_filter": sorted(req.lang_filter) if req.lang_filter else [],
    }
    digest = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
    return f"rec:v2:{digest}"

@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/recommend")
def get_recommendations(req: RecommendRequest):
    if not req.liked_titles and not (req.mood_query and req.mood_query.strip()):
        raise HTTPException(
            status_code=400,
            detail="Provide at least one movie in 'liked_titles' or a non-empty 'mood_query'.",
        )
    start_time = time.perf_counter()
    variant, use_rerank = _assign_ab_variant(req)
    cache_key = _make_cache_key(req, variant)
    # 1. Check Redis Cache
    if cache_client:
        try:
            cached = cache_client.get(cache_key)
            if cached:
                elapsed = time.perf_counter() - start_time
                REQUEST_COUNT.labels(variant=variant, cache_status="hit").inc()
                REQUEST_LATENCY.labels(variant=variant, cache_status="hit").observe(elapsed)
                payload = json.loads(cached)
                payload["cached"] = True
                return payload
        except redis.RedisError:
            pass
    # 2. Cache Miss -> Run Assigned A/B Pipeline
    results = engine.recommend(
        liked_titles=req.liked_titles,
        mood_query=req.mood_query,
        top_n=req.top_n,
        min_votes=req.min_votes,
        quality_weight=req.quality_weight,
        lang_filter=req.lang_filter,
        use_reranker=use_rerank,
    )
    response_payload = {
        "variant": variant,
        "count": len(results),
        "cached": False,
        "recommendations": results,
    }
    if cache_client and results:
        try:
            cache_client.setex(cache_key, CACHE_TTL_SECONDS, json.dumps(response_payload))
        except redis.RedisError:
            pass
    elapsed = time.perf_counter() - start_time
    REQUEST_COUNT.labels(variant=variant, cache_status="miss").inc()
    REQUEST_LATENCY.labels(variant=variant, cache_status="miss").observe(elapsed)

    return response_payload