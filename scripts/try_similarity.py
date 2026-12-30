"""Shows what embeddings are good at, and where they go wrong."""
from recall_llm.embedder import Embedder
from recall_llm.guard import conflicts

PAIRS = [
    ("How do I reset my password?", "I forgot my password, what should I do?"),
    ("How do I enable 2FA?", "How do I disable 2FA?"),
    ("How do I reset my password?", "What is the capital of France?"),
]

embedder = Embedder()
for a, b in PAIRS:
    va, vb = embedder.many([a, b])
    print(f"similarity {va @ vb:.3f}  guard blocks: {str(conflicts(a, b)):5}  {a} | {b}")
