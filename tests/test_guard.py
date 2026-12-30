import pytest

from recall_llm.guard import conflicts


@pytest.mark.parametrize("a, b, expected", [
    ("How do I enable 2FA?", "How do I disable 2FA?", True),
    ("Convert 5 km to miles", "Convert 50 km to miles", True),
    ("Is it safe?", "Is it not safe?", True),
    ("Why does it work?", "Why doesn\u2019t it work?", True),
    ("How do I reset my password?", "I forgot my password", False),
    ("How to start and stop a timer?", "How to stop and start a timer?", False),
    ("What is Python 3?", "Explain Python 3", False),
])
def test_conflicts(a, b, expected):
    assert conflicts(a, b) is expected
    assert conflicts(b, a) is expected
