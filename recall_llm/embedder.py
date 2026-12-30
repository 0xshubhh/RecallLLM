"""Turns text into a vector with a small model that runs locally on the CPU."""
import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        self._model = TextEmbedding(model_name)  # downloads the model the first time

    def __call__(self, text: str) -> np.ndarray:
        return next(iter(self._model.embed([text])))

    def many(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.embed(texts, batch_size=64)))
