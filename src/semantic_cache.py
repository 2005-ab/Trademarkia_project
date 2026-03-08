from sklearn.metrics.pairwise import cosine_similarity


class SemanticCache:

    def __init__(self, threshold=0.85):

        # cluster_id -> cached entries
        self.cache = {}

        self.threshold = threshold

        self.hit_count = 0
        self.miss_count = 0


    def lookup(self, query_embedding, cluster_id):

        if cluster_id not in self.cache:
            self.miss_count += 1
            return False, None, 0.0

        best_score = 0
        best_entry = None

        for entry in self.cache[cluster_id]:

            score = cosine_similarity(
                [query_embedding],
                [entry["embedding"]]
            )[0][0]

            if score > best_score:
                best_score = score
                best_entry = entry

        if best_score >= self.threshold:
            self.hit_count += 1
            return True, best_entry, best_score

        self.miss_count += 1
        return False, None, best_score


    def add(self, query, embedding, result, cluster_id):

        if cluster_id not in self.cache:
            self.cache[cluster_id] = []

        self.cache[cluster_id].append({
            "query": query,
            "embedding": embedding,
            "result": result
        })


    def stats(self):

        total = sum(len(v) for v in self.cache.values())

        hits = self.hit_count
        misses = self.miss_count

        hit_rate = hits / (hits + misses) if (hits + misses) > 0 else 0

        return {
            "total_entries": total,
            "hit_count": hits,
            "miss_count": misses,
            "hit_rate": hit_rate
        }


    def clear(self):

        self.cache = {}

        self.hit_count = 0
        self.miss_count = 0