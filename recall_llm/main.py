"""Starts the real service: uvicorn recall_llm.main:app"""
import os

from .api import create_app
from .cache import SemanticCache
from .embedder import Embedder
from .llm import llm_from_env
from .verifier import Verifier

# CACHE_VERIFIER=off goes back to a plain cosine threshold (CACHE_THRESHOLD).
use_verifier = os.getenv("CACHE_VERIFIER", "on").lower() != "off"

app = create_app(
    SemanticCache(
        Embedder(),
        capacity=int(os.getenv("CACHE_CAPACITY", "10000")),
        threshold=float(os.getenv("CACHE_THRESHOLD", "0.90")),
        ttl_seconds=float(os.getenv("CACHE_TTL_SECONDS", "3600")),
        verifier=Verifier() if use_verifier else None,
    ),
    llm_from_env(),
)
