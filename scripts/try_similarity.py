"""Shows what embeddings are good at, where they go wrong, and what the verifier decides."""
from recall_llm.embedder import Embedder
from recall_llm.guard import conflicts
from recall_llm.verifier import Verifier

PAIRS = [
    ("How can I learn Python quickly?", "What is the fastest way to learn Python?"),
    ("How do I enable 2FA?", "How do I disable 2FA?"),
    ("What is the capital of France?", "What is the capital of Spain?"),
    ("How do I reset my password?", "I forgot my password, what should I do?"),
]

embedder, verifier = Embedder(), Verifier()
for a, b in PAIRS:
    va, vb = embedder.many([a, b])
    probability = verifier(va[None], vb[None])[0]
    match = probability >= verifier.threshold and not conflicts(a, b)
    print(f"cosine {va @ vb:.3f}  verifier {probability:.3f}  match: {'yes' if match else 'no':3}  {a} | {b}")
