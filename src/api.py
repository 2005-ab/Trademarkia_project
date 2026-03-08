from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
import pickle
import numpy as np
from sklearn.preprocessing import normalize

from src.semantic_cache import SemanticCache


app = FastAPI()

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load clustering model
with open("data/gmm_model.pkl", "rb") as f:
    gmm = pickle.load(f)

# Load PCA model used during clustering
with open("data/pca_model.pkl", "rb") as f:
    pca = pickle.load(f)

# Initialize cache
cache = SemanticCache()


@app.post("/query")
def query(data: dict):

    query_text = data["query"]

    # Generate embedding
    query_embedding = model.encode(query_text)

    query_embedding = normalize([query_embedding])

    # Apply PCA transformation
    reduced = pca.transform(query_embedding)

    # Predict cluster
    cluster_id = int(gmm.predict(reduced)[0])

    # Cache lookup
    hit, entry, score = cache.lookup(query_embedding[0], cluster_id)

    if hit:
        return {
            "query": query_text,
            "cache_hit": True,
            "matched_query": entry["query"],
            "similarity_score": float(score),
            "result": entry["result"],
            "dominant_cluster": cluster_id
        }

    # Simulated retrieval result
    result = f"Semantic search results for: {query_text}"

    # Store in cache
    cache.add(query_text, query_embedding[0], result, cluster_id)

    return {
        "query": query_text,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": float(score),
        "result": result,
        "dominant_cluster": cluster_id
    }


@app.get("/cache/stats")
def cache_stats():
    return cache.stats()


@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "Cache cleared"}