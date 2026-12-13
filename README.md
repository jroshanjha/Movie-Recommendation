# 🎬 Semantic Movie & Mood Recommendation Engine

A two-stage, production-ready Semantic Movie Recommendation System that blends user taste profiles (from favorite movies) with natural-language mood queries using Dense Sentence Embeddings (all-MiniLM-L6-v2), FAISS vector indexing, Cross-Encoder re-ranking, and IMDb Bayesian weighted ratings.

# 🚀 Key Features

1. • Two-Stage Retrieval & Re-Ranking Architecture:
- 	• Stage 1 (Candidate Retrieval): Encodes movie titles, languages, and plot overviews into 384-dimensional L2-normalized vectors (all-MiniLM-L6-v2) indexed in FAISS for sub-millisecond similarity search.
- 	• Stage 2 (Precision Re-Ranking): Scores the top 50 filtered candidates pairwise using a Cross-Encoder (ms-marco-MiniLM-L-6-v2) for deep semantic plot alignment.
2. • Hybrid Taste + Mood Queries: Combines multi-movie user profile vectors with free-text mood prompts (e.g., "mind-bending time loop thriller") in a unified embedding space.
3. • Bayesian Quality Calibration: Applies IMDb's Bayesian weighted rating formula to prevent low-vote outliers from outranking critically acclaimed films.
4. • Interactive Analytics & UI: Built with Streamlit and Plotly, featuring dynamic SVG poster cards, multi-stage score breakdown charts, catalog scatter maps, and CSV watchlist exports.
5. • Production MLOps & Observability: Includes a FastAPI REST endpoint with Redis caching, deterministic A/B traffic splitting, Prometheus + Grafana monitoring, MLflow experiment tracking, and GitHub Actions CI/CD.

# 📊 Offline Evaluation Results

Evaluated using Recall@10 and NDCG@10 tracked in MLflow:

Pipeline Stage	Mean Recall@10	Mean NDCG@10	Relative Gain

Stage 1 Only (FAISS Bi-Encoder)

	0.1333	0.1844	Baseline

Stage 1 + Stage 2 (Cross-Encoder Rerank)

	0.2000	0.2409	+50.0% Recall / +30.6% NDCG

Automated silver-standard benchmark across 500 queries achieved 0.3654 Recall@10 and 0.3269 NDCG@10.

# 🏗️ Project Structure

```
├── build_index.py          # Data cleaning, Bayesian rating calculation, & embedding generation
├── build_faiss.py          # Builds exact (FlatIP) or clustered (IVFFlat) FAISS vector index
├── recommender.py          # Core two-stage retrieval + Cross-Encoder re-ranking engine
├── api.py                  # FastAPI REST service with Redis caching, A/B testing & Prometheus metrics
├── app.py                  # Self-contained Streamlit web app with custom SVG cards & Plotly charts
├── evaluate.py             # Automated Recall@K / NDCG@K evaluation & MLflow experiment logging
├── docker-compose.yml      # Multi-container orchestration (FastAPI, Streamlit, Redis, Prometheus, Grafana)
├── Dockerfile              # Lightweight CPU-PyTorch production container
└── .github/workflows/      # Automated CI/CD evaluation quality gate & Docker image build

```
# ⚙️ Quickstart (Local Setup)

1. Clone the repository & install dependencies:bash
- git clone https://github.com/tech_jroshan/movie-recommendation-system.git
- cd movie-recommendation-system
- pip install -r requirements.txt


2. Build embeddings & FAISS index (one-time setup):bash
- python build_index.py
- python build_faiss.py

3. Launch the Streamlit Web App:bash
- streamlit run app.py


4. Run the Full Production Stack (FastAPI + Redis + Prometheus + Grafana):bash
docker compose up --build -d

- • Streamlit UI: http://localhost:8501
- 	• FastAPI Docs: http://localhost:8000/docs
- 	• MLflow UI: mlflow ui --port 5000 → http://localhost:5000
-	• Grafana Dashboard: http://localhost:3000

# 🛠️ Tech Stack

- • ML & NLP: Python, PyTorch, Sentence-Transformers (MiniLM), Scikit-Learn, FAISS
- • Data Processing: Pandas, NumPy, PyArrow (Parquet)
- • Backend & Caching: FastAPI, Uvicorn, Pydantic, Redis
- • Frontend & Visualization: Streamlit, Plotly, Custom SVG Generation
- • MLOps & DevOps: MLflow, Docker, Docker Compose, Prometheus, Grafana, GitHub Actions