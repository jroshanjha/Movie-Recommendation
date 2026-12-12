# Create System Environments :- 
- python -m venv .venv  

# Activate System Environments :-
- source .venv/bin/activate
- .venv\Scripts\activate.bat

#  Install requirements libraries :- 
- pip install -r requirements.txt

# Launch the Web App

- Run the following command in your terminal:
bash
- streamlit run app.py

- Recommendation File 

- Fast API File -> FastAPI REST Endpoint (api.py)

# Run & Test the API

- Start the FastAPI server:
bash
- uvicorn api:app --host 0.0.0.0 --port 8000 --reload

- Test it via curl (or visit http://localhost:8000/docs in your browser for interactive testing):

bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "liked_titles": ["Inception", "The Prestige"],
    "mood_query": "mind-bending time loop thriller",
    "top_n": 5,
    "min_votes": 300,
    "quality_weight": 0.25,
    "lang_filter": [
    "ko",
    "en"
  ]
  }'

# Build & Run the Container :- 

# Build the image
- docker build -t movie-recommender-api .

# Run the FastAPI + FAISS container
- docker run -d -p 8000:8000 --name recommender movie-recommender-api

# Launch Streamlit locally pointing to the containerized API
- streamlit run app.py

- docker compose up --build -d

# Use code with caution.
- • Streamlit UI: http://localhost:8501
- • FastAPI Swagger Docs: http://localhost:8000/docs



Automated Evaluation (evaluate.py) with Recall@K & NDCG@K

To measure how much the Cross-Encoder re-ranker improves ranking quality over raw Bi-Encoder + FAISS retrieval, run a leave-one-out / franchise & theme benchmark (evaluate.py) using Recall@K (did a relevant movie appear in the top K?) and NDCG@K (did relevant movies appear near the very top, rank 1–3, rather than rank 9–10?).


# 1. Run the evaluation benchmark (logs all metrics & parameters to a local ./mlruns folder)
python evaluate.py

# 2. Start the MLflow web dashboard
mlflow ui --port 5000

# Viewing the Dashboard on a Web Page

1. Wait until the terminal prints Uvicorn running on http://127.0.0.1:5000 (or Listening at: http://127.0.0.1:5000).
2. Open your web browser (Chrome/Edge) and go to:
http://localhost:5000 (or http://127.0.0.1:5000)