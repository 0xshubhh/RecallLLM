"""Uses hand-made vectors instead of the real model, so tests are fast and exact."""
import random
from collections import OrderedDict

import numpy as np
import pytest

from recall_llm.cache import SemanticCache

VECTORS = {
    "reset password": [1, 0, 0],
    "forgot password": [0.95, 0.3, 0],   # about 0.95 similar to "reset password"
    "account help": [0.8, 0.6, 0],       # 0.80 similar
    "weather today": [0, 0, 1],
    "enable 2fa": [0, 1, 0],
    "disable 2fa": [0, 1, 0.05],         # almost identical vector, opposite meaning
}


def make(**kwargs):
    return SemanticCache(lambda text: VECTORS[text], **{"capacity": 3, **kwargs})


def test_empty_cache_misses():
    assert not make().get("reset password").hit


def test_similar_question_hits_and_different_one_misses():
    cache = make()
    cache.put("reset password", "A")
    found = cache.get("forgot password")
    assert found.hit and found.entry.answer == "A"
    assert found.score == pytest.approx(0.9536, abs=1e-3)
    assert not cache.get("weather today").hit


def test_threshold_decides_the_match():
    for threshold, expected in [(0.79, True), (0.81, False)]:
        cache = make(threshold=threshold)
        cache.put("reset password", "A")
        assert cache.get("account help").hit is expected


def test_guard_blocks_opposites():
    for use_guard, expected in [(True, False), (False, True)]:
        cache = make(use_guard=use_guard)
        cache.put("enable 2fa", "Turn it on")
        assert cache.get("disable 2fa").hit is expected


def test_guard_falls_through_to_next_best_match():
    vectors = {"enable x": [1, 0], "disable x": [1, 0.1], "turning off x": [1, 0.3]}
    cache = SemanticCache(vectors.get, capacity=3)
    cache.put("enable x", "on")
    cache.put("turning off x", "off")
    assert cache.get("disable x").entry.answer == "off"


def test_evicts_least_recently_used():
    cache = make(capacity=2)
    cache.put("reset password", "A")
    cache.put("weather today", "B")
    cache.get("reset password")          # now "weather today" is the oldest
    cache.put("enable 2fa", "C")
    assert cache.get("reset password").hit
    assert not cache.get("weather today").hit
    assert len(cache) == 2


def test_same_question_is_replaced_not_duplicated():
    cache = make()
    cache.put("reset password", "old")
    cache.put("reset password", "new")
    assert len(cache) == 1 and cache.get("reset password").entry.answer == "new"


def test_entries_expire():
    now = [0.0]
    cache = make(ttl_seconds=10, clock=lambda: now[0])
    cache.put("reset password", "A")
    now[0] = 9.9
    assert cache.get("reset password").hit
    now[0] = 10
    assert not cache.get("reset password").hit
    assert len(cache) == 0


def test_clear_then_reuse():
    cache = make(capacity=1)
    cache.put("reset password", "A")
    cache.clear()
    assert len(cache) == 0 and not cache.get("reset password").hit
    cache.put("weather today", "B")
    assert cache.get("weather today").hit


@pytest.mark.parametrize("bad", [{"capacity": 0}, {"threshold": 0}, {"threshold": 1.1}, {"ttl_seconds": 0}])
def test_rejects_bad_settings(bad):
    with pytest.raises(ValueError):
        make(**bad)


def test_random_operations_match_simple_lru_model():
    # One-hot vectors: each key only matches itself, so this must act as a plain LRU.
    cache = SemanticCache(lambda key: np.eye(20)[int(key[1:])], capacity=7, use_guard=False)
    model = OrderedDict()
    rng = random.Random(42)
    for step in range(5000):
        key = f"k{rng.randrange(20)}"
        if rng.random() < 0.5:
            cache.put(key, str(step))
            model[key] = str(step)
            model.move_to_end(key)
            if len(model) > 7:
                model.popitem(last=False)
        else:
            found = cache.get(key)
            assert found.hit == (key in model)
            if found.hit:
                assert found.entry.answer == model[key]
                model.move_to_end(key)
        assert len(cache) == len(model)
