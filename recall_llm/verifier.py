"""A small trained model that decides if two questions really mean the same thing.

Cosine similarity adds up all 384 embedding dimensions with equal weight. This
logistic regression learns from human-labelled pairs which dimensions matter.
It reuses the embeddings, so checking a match takes only a dot product.
"""
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("verifier.npz")


def pair_features(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a and b are rows of unit vectors. Swapping them gives the same features."""
    product = a * b
    return np.hstack([product, np.abs(a - b), product.sum(axis=1, keepdims=True)])


class Verifier:
    def __init__(self, path: Path = WEIGHTS):
        data = np.load(path)
        self.mean, self.std = data["mean"], data["std"]
        self.weights, self.bias = data["weights"], float(data["bias"])
        self.threshold = float(data["threshold"])

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Probability that each row of a matches the same row of b."""
        z = (pair_features(a, b) - self.mean) / self.std @ self.weights + self.bias
        return 1 / (1 + np.exp(-z))
