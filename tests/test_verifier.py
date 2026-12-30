import numpy as np

from recall_llm.cache import SemanticCache
from recall_llm.verifier import Verifier


def unit(*values):
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


class FakeVerifier:
    """Prefers saved vectors whose third number is large, whatever their cosine score."""
    threshold = 0.5

    def __call__(self, a, b):
        return np.clip(b[:, 2] * 4, 0, 1)


def test_trained_weights_load_and_are_symmetric():
    verifier = Verifier()
    vectors = np.random.default_rng(1).normal(size=(6, 384))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    a, b = vectors[:3], vectors[3:]
    scores = verifier(a, b)
    assert ((0 <= scores) & (scores <= 1)).all()
    assert np.allclose(scores, verifier(b, a))
    assert (verifier(a, a) >= verifier.threshold).all()  # identical questions must match


def test_verifier_overrides_cosine_order():
    vectors = {"new": unit(1, 0, 0), "closest": unit(1, 0.1, 0), "verified": unit(1, 0, 0.3)}
    cache = SemanticCache(vectors.get, capacity=3, verifier=FakeVerifier())
    cache.put("closest", "wrong")
    assert not cache.get("new").hit
    cache.put("verified", "right")
    assert cache.get("new").entry.answer == "right"


def test_verifier_never_sees_dissimilar_questions():
    vectors = {"new": unit(1, 0, 0), "unrelated": unit(0, 0, 1)}
    cache = SemanticCache(vectors.get, capacity=3, verifier=FakeVerifier())
    cache.put("unrelated", "x")
    assert not cache.get("new").hit
