"""Starts the real service: uvicorn recall_llm.main:app"""
import os

from .api import create_app
from .cache import SemanticCache
from .embedder import Embedder
from .llm import llm_from_env

app = create_app(
    SemanticCache(
        Embedder(),
        capacity=int(os.getenv("CACHE_CAPACITY", "10000")),
        threshold=float(os.getenv("CACHE_THRESHOLD", "0.90")),
        ttl_seconds=float(os.getenv("CACHE_TTL_SECONDS", "3600")),
    ),
    llm_from_env(),
)
