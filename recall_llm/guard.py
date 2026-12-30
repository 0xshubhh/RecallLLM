"""Catches pairs that embeddings score as similar but that need different answers."""
import re

NEGATIONS = {"not", "no", "never", "without", "cannot"}
OPPOSITES = [
    ("enable", "disable"), ("activate", "deactivate"), ("install", "uninstall"),
    ("subscribe", "unsubscribe"), ("lock", "unlock"), ("block", "unblock"),
    ("increase", "decrease"), ("start", "stop"), ("open", "close"),
    ("add", "remove"), ("buy", "sell"), ("upload", "download"),
    ("import", "export"), ("before", "after"), ("best", "worst"),
]


def conflicts(a: str, b: str) -> bool:
    """True if the two questions differ in a number, a negation or an opposite word."""
    a, b = a.lower().replace("\u2019", "'"), b.lower().replace("\u2019", "'")
    if set(re.findall(r"\b\d+(?:\.\d+)?\b", a)) != set(re.findall(r"\b\d+(?:\.\d+)?\b", b)):
        return True

    words_a, words_b = set(re.findall(r"[a-z']+", a)), set(re.findall(r"[a-z']+", b))
    if _negated(words_a) != _negated(words_b):
        return True

    for x, y in OPPOSITES:
        only_x_then_y = x in words_a and y not in words_a and y in words_b and x not in words_b
        only_y_then_x = y in words_a and x not in words_a and x in words_b and y not in words_b
        if only_x_then_y or only_y_then_x:
            return True
    return False


def _negated(words: set[str]) -> bool:
    return any(w in NEGATIONS or w.endswith("n't") for w in words)
