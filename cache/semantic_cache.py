import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class SemanticCache:

    def __init__(self, threshold=0.85):

        # cache storage
        self.cache = []

        # similarity threshold
        self.threshold = threshold

        # stats
        self.hit_count = 0
        self.miss_count = 0


    def lookup(self, query_embedding):

        # empty cache
        if len(self.cache) == 0:
            self.miss_count += 1
            return None


        embeddings = np.array([
            entry["embedding"] for entry in self.cache
        ])

        similarities = cosine_similarity(
            [query_embedding],
            embeddings
        )[0]

        best_index = np.argmax(similarities)
        best_score = similarities[best_index]

        if best_score >= self.threshold:

            self.hit_count += 1

            return self.cache[best_index], best_score

        self.miss_count += 1

        return None


    def add(self, query, embedding, result, cluster):

        self.cache.append({
            "query": query,
            "embedding": embedding,
            "result": result,
            "cluster": cluster
        })


    def stats(self):

        total = self.hit_count + self.miss_count

        hit_rate = self.hit_count / total if total else 0

        return {
            "total_entries": len(self.cache),
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate
        }


    def clear(self):

        self.cache = []

        self.hit_count = 0
        self.miss_count = 0