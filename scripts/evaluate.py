"""Measures accuracy on Quora Question Pairs (humans marked each pair as duplicate or not).

Each threshold is chosen on one half of the sample and reported on the other
half, so the final numbers come from pairs that were not used for tuning.
"""
import csv
import io
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from recall_llm.cache import SHORTLIST
from recall_llm.embedder import Embedder
from recall_llm.guard import conflicts
from recall_llm.verifier import Verifier

URL = "https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip"
DATA = Path(__file__).parent.parent / "data" / "qqp_dev.tsv"
HELD_OUT = 4000  # pairs kept for evaluation; train_verifier.py never trains on them


def load_pairs(count=None):
    if not DATA.exists():
        print("Downloading the dataset (once)...")
        with urllib.request.urlopen(URL, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        name = next(n for n in archive.namelist() if n.endswith("dev.tsv") and "MACOSX" not in n)
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(archive.read(name))
    with DATA.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        pairs = [(r["question1"], r["question2"], r["is_duplicate"] == "1") for r in rows]
    random.Random(42).shuffle(pairs)
    return pairs[:count]


def measure(matched, duplicate):
    """precision: of the matches made, how many were right.
    recall: of the true duplicates, how many were matched."""
    right = int((matched & duplicate).sum())
    return right / max(int(matched.sum()), 1), right / max(int(duplicate.sum()), 1)


def choose_threshold(scores, duplicate, target):
    """The threshold with the most recall that still reaches the target precision."""
    best, best_recall = float(scores.max()), 0.0
    for threshold in np.quantile(scores, np.linspace(0.3, 0.995, 300)):
        precision, recall = measure(scores >= threshold, duplicate)
        if precision >= target and recall > best_recall:
            best, best_recall = float(threshold), recall
    return best


def embed_pairs(embedder, pairs):
    a = embedder.many([p[0] for p in pairs])
    b = embedder.many([p[1] for p in pairs])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    return a, b, np.array([p[2] for p in pairs])


def main():
    pairs = load_pairs(HELD_OUT)
    print(f"Embedding {2 * len(pairs)} questions...")
    a, b, duplicate = embed_pairs(Embedder(), pairs)
    allowed = np.array([not conflicts(p[0], p[1]) for p in pairs])
    cosine = (a * b).sum(axis=1)
    verifier = Verifier()
    # The cache only sends the verifier pairs that pass a first cosine check.
    learned = np.where(cosine >= SHORTLIST, verifier(a, b), 0)

    half = len(pairs) // 2
    tune, test = slice(0, half), slice(half, None)
    print(f"Tuned on {half} pairs, tested on {len(pairs) - half} other pairs (precision / recall)\n")
    print(f"{'target precision':>17}{'cosine only':>18}{'cosine + guard':>18}{'verifier + guard':>18}")
    methods = [cosine, np.where(allowed, cosine, 0), np.where(allowed, learned, 0)]
    for target in (0.75, 0.80, 0.85, 0.90):
        line = f"{target:17.0%}"
        for scores in methods:
            threshold = choose_threshold(scores[tune], duplicate[tune], target)
            precision, recall = measure(scores[test] >= threshold, duplicate[test])
            line += f"{precision:10.1%} /{recall:6.1%}"
        print(line)

    print("\nService defaults on the test pairs")
    for name, matched in [("cosine >= 0.90 + guard", (cosine >= 0.90) & allowed),
                          ("verifier + guard", (learned >= verifier.threshold) & allowed)]:
        precision, recall = measure(matched[test], duplicate[test])
        print(f"  {name:24} precision {precision:6.1%}   recall {recall:6.1%}")


if __name__ == "__main__":
    main()
