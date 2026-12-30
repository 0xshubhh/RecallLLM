"""HTTP API. create_app takes its parts as arguments so tests can pass in fakes."""
import logging
import threading
import time
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .cache import SemanticCache


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000, pattern=r"\S")


class Answer(BaseModel):
    answer: str
    cached: bool
    similarity: float
    matched_question: Optional[str]
    time_ms: float


def create_app(cache: SemanticCache, llm: Callable[[str], str]) -> FastAPI:
    app = FastAPI(title="RecallLLM")
    lock = threading.Lock()
    totals = {"hits": 0, "misses": 0, "hit_ms": 0.0, "miss_ms": 0.0}

    # Plain "def", not "async def": embedding and the LLM call both block, so
    # FastAPI runs this in a worker thread and keeps serving other requests.
    @app.post("/ask", response_model=Answer)
    def ask(body: Question):
        start = time.perf_counter()
        question = body.question.strip()
        found = cache.get(question)
        if found.hit:
            answer = found.entry.answer
        else:
            try:
                answer = llm(question)
            except Exception as error:
                logging.exception("LLM call failed")
                raise HTTPException(502, "The LLM call failed") from error  # never cached
            cache.put(question, answer, found.vector)

        ms = (time.perf_counter() - start) * 1000
        kind = "hit" if found.hit else "miss"
        with lock:
            totals["hits" if found.hit else "misses"] += 1
            totals[f"{kind}_ms"] += ms
        return Answer(
            answer=answer,
            cached=found.hit,
            similarity=round(found.score, 4),
            matched_question=found.entry.question if found.hit else None,
            time_ms=round(ms, 2),
        )

    @app.get("/stats")
    def stats():
        with lock:
            t = dict(totals)
        requests = t["hits"] + t["misses"]
        return {
            "entries": len(cache),
            "hits": t["hits"],
            "misses": t["misses"],
            "hit_rate": round(t["hits"] / requests, 4) if requests else 0,
            "avg_hit_ms": round(t["hit_ms"] / t["hits"], 2) if t["hits"] else None,
            "avg_miss_ms": round(t["miss_ms"] / t["misses"], 2) if t["misses"] else None,
        }

    @app.delete("/cache", status_code=204)
    def clear():
        cache.clear()

    return app
