"""Times the two parts of a cache hit: embedding the question and searching the cache."""
import time

import numpy as np

from recall_llm.cache import SemanticCache
from recall_llm.embedder import Embedder


def median_and_p95(function, repeats=300):
    times = []
    for i in range(repeats):
        start = time.perf_counter()
        function(i)
        times.append((time.perf_counter() - start) * 1000)
    return f"median {np.median(times):7.3f} ms   p95 {np.percentile(times, 95):7.3f} ms"


embedder = Embedder()
embedder("warm up")
print("embedding                 ", median_and_p95(lambda i: embedder(f"How do I fix error number {i}?")))

for size in (1_000, 10_000, 50_000):
    vectors = np.random.default_rng(42).normal(size=(size, 384)).astype(np.float32)
    cache = SemanticCache(lambda i: vectors[i], capacity=size, use_guard=False)
    for i in range(size):
        cache.put(i, "answer")
    print(f"search, {size:6} entries    ", median_and_p95(lambda i: cache.get(i * 7 % size)))
