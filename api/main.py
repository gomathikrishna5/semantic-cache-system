from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle

from cache.semantic_cache import SemanticCache

# Initialize FastAPI app
app = FastAPI(title="Trademarkia Semantic Search API")

# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load fuzzy clustering model
print("Loading clustering model...")
with open("data/gmm_model.pkl", "rb") as f:
    gmm = pickle.load(f)

# Initialize semantic cache
cache = SemanticCache(threshold=0.75)


# Request schema
class QueryRequest(BaseModel):
    query: str


# POST /query
@app.post("/query")
def query_api(request: QueryRequest):

    query = request.query

    # Embed query
    query_embedding = model.encode(query)

    # Check semantic cache
    cached_result = cache.lookup(query_embedding)

    if cached_result:

        entry, similarity = cached_result

        return {
            "query": query,
            "cache_hit": True,
            "matched_query": entry["query"],
            "similarity_score": float(similarity),
            "result": entry["result"],
            "dominant_cluster": entry["cluster"]
        }

    # Cache miss → compute cluster
    cluster_probs = gmm.predict_proba([query_embedding])[0]

    dominant_cluster = int(np.argmax(cluster_probs))

    result = f"Query most related to cluster {dominant_cluster}"

    # Add result to cache
    cache.add(query, query_embedding, result, dominant_cluster)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result,
        "dominant_cluster": dominant_cluster
    }


# GET /cache/stats
@app.get("/cache/stats")
def cache_stats():
    return cache.stats()


# DELETE /cache
@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "Cache cleared successfully"}