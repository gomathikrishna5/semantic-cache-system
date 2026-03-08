# Semantic Cache System with Fuzzy Clustering

## Overview

This project implements a semantic caching system designed to reduce redundant computation for frequently asked or semantically similar queries.

The system uses vector embeddings, fuzzy clustering, and similarity matching to determine whether a query result can be served from cache.

## Architecture

1. Query → Sentence Embedding
2. Embedding compared against cached queries
3. If similarity > threshold → cache hit
4. Otherwise → cache miss and query is processed
5. Result stored in cache

## Technologies Used

* FastAPI
* Sentence Transformers
* FAISS
* Gaussian Mixture Model (GMM)
* Python

## Components

### Embedding Generation

Queries are converted into dense vector embeddings using the `all-MiniLM-L6-v2` model.

### Fuzzy Clustering

Gaussian Mixture Models (GMM) are used to cluster queries, allowing each query to belong to multiple clusters with different probabilities.

### Semantic Cache

The cache stores query embeddings and results. New queries are compared using cosine similarity.

### Threshold Selection

A similarity threshold determines when cached results are reused. Lower thresholds increase hit rate but may introduce incorrect matches.

## API Endpoints

### POST /query

Submit a query to the system.

Example request:

```json
{
 "query": "Explain GPU architecture"
}
```

### GET /cache/stats

Returns cache statistics.

### DELETE /cache

Clears the cache.

## Example Response

```json
{
 "query": "Explain GPU architecture",
 "cache_hit": true,
 "result": "...",
 "dominant_cluster": 10
}
```

## How to Run

Install dependencies:

```
pip install -r requirements.txt
```

Run API:

```
uvicorn api.main:app --reload
```

Open Swagger UI:

```
http://127.0.0.1:8000/docs
```

## Future Improvements

* Adaptive cache threshold tuning
* Distributed caching
* Larger embedding models
* Query intent classification
