"""A cache that matches questions by meaning, with LRU eviction and TTL expiry."""
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .guard import conflicts

# With a verifier, cosine similarity only builds a shortlist for it to check.
SHORTLIST = 0.80


@dataclass
class Entry:
    question: str
    answer: str


@dataclass
class Lookup:
    vector: np.ndarray               # reused by put(), so a miss embeds only once
    entry: Optional[Entry] = None    # None means a miss
    score: float = 0.0               # cosine similarity of the match, or the best seen on a miss

    @property
    def hit(self) -> bool:
        return self.entry is not None


class SemanticCache:
    def __init__(
        self,
        embed: Callable[[str], np.ndarray],
        capacity: int = 10_000,
        threshold: float = 0.90,
        ttl_seconds: Optional[float] = None,
        use_guard: bool = True,
        verifier: Optional[Callable] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.embed = embed
        self.capacity = capacity
        self.threshold = threshold
        self.ttl = ttl_seconds
        self.use_guard = use_guard
        self.verifier = verifier  # if set, it replaces the fixed cosine threshold
        self.clock = clock

        # Row i of the matrix holds the vector for slot i. Free rows are all
        # zeros, so they always score 0 and can never match.
        self._vectors: Optional[np.ndarray] = None
        self._expires = np.full(capacity, np.inf)
        self._entries: OrderedDict[int, Entry] = OrderedDict()  # first = least recent
        self._slot_of: dict[str, int] = {}
        self._free = list(range(capacity - 1, -1, -1))
        self._lock = threading.Lock()  # even a lookup changes the LRU order

    def get(self, question: str) -> Lookup:
        vector = self._unit_vector(question)  # slow, so done outside the lock
        with self._lock:
            self._remove_expired()
            if not self._entries:
                return Lookup(vector)

            # For unit vectors, the dot product is the cosine similarity.
            scores = self._vectors @ vector
            best = float(scores.max())
            if self.verifier is None:
                candidates, rank = np.flatnonzero(scores >= self.threshold), scores
            else:
                candidates, rank = self._verified(vector, scores)
            for slot in candidates[np.argsort(-rank[candidates])]:
                entry = self._entries[int(slot)]
                if self.use_guard and conflicts(question, entry.question):
                    continue
                self._entries.move_to_end(int(slot))
                return Lookup(vector, entry, float(scores[slot]))
            return Lookup(vector, None, best)

    def put(self, question: str, answer: str, vector: Optional[np.ndarray] = None) -> None:
        if vector is None:
            vector = self._unit_vector(question)
        with self._lock:
            self._remove_expired()
            slot = self._slot_of.get(question)
            if slot is None:
                if not self._free:
                    self._remove(next(iter(self._entries)))  # evict least recently used
                slot = self._free.pop()
            if self._vectors is None:
                self._vectors = np.zeros((self.capacity, len(vector)), dtype=np.float32)
            self._vectors[slot] = vector
            self._expires[slot] = np.inf if self.ttl is None else self.clock() + self.ttl
            self._entries[slot] = Entry(question, answer)
            self._entries.move_to_end(slot)
            self._slot_of[question] = slot

    def clear(self) -> None:
        with self._lock:
            for slot in list(self._entries):
                self._remove(slot)

    def __len__(self) -> int:
        with self._lock:
            self._remove_expired()
            return len(self._entries)

    def _verified(self, vector: np.ndarray, scores: np.ndarray):
        """Slots the verifier accepts, and its probability for every slot."""
        rank = np.zeros(self.capacity)
        slots = np.flatnonzero(scores >= SHORTLIST)
        if len(slots):
            rank[slots] = self.verifier(vector[None, :], self._vectors[slots])
        return np.flatnonzero(rank >= self.verifier.threshold), rank

    def _unit_vector(self, text: str) -> np.ndarray:
        vector = np.asarray(self.embed(text), dtype=np.float32)
        length = np.linalg.norm(vector)
        if length == 0:
            raise ValueError("embedding has zero length")
        return vector / length

    def _remove_expired(self) -> None:
        if self.ttl is None:
            return
        for slot in np.flatnonzero(self._expires <= self.clock()):
            self._remove(int(slot))

    def _remove(self, slot: int) -> None:
        entry = self._entries.pop(slot)
        del self._slot_of[entry.question]
        self._vectors[slot] = 0
        self._expires[slot] = np.inf
        self._free.append(slot)
