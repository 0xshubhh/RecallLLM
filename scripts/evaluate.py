"""Measures accuracy on Quora Question Pairs (humans marked each pair as duplicate or not).

The threshold is chosen on one half of the sample and reported on the other
half, so the final numbers come from pairs that were not used for tuning.
"""
import argparse
import csv
import io
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from recall_llm.embedder import Embedder
from recall_llm.guard import conflicts

URL = "https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip"
DATA = Path(__file__).parent.parent / "data" / "qqp_dev.tsv"


def load_pairs(count):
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


def choose_threshold(scores, allowed, duplicate, target):
    """The threshold with the most recall that still reaches the target precision."""
    best = None
    for threshold in np.arange(0.70, 1.0, 0.005):
        precision, recall = measure((scores >= threshold) & allowed, duplicate)
        if precision >= target and recall > 0 and (best is None or recall > best[1]):
            best = (float(threshold), recall)
    return best[0] if best else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=4000)
    parser.add_argument("--precision", type=float, default=0.90, help="target precision")
    args = parser.parse_args()

    pairs = load_pairs(args.pairs)
    print(f"Embedding {2 * len(pairs)} questions...")
    embedder = Embedder()
    a = embedder.many([p[0] for p in pairs])
    b = embedder.many([p[1] for p in pairs])
    scores = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    duplicate = np.array([p[2] for p in pairs])
    passes_guard = np.array([not conflicts(p[0], p[1]) for p in pairs])

    half = len(pairs) // 2
    tune, test = slice(0, half), slice(half, None)
    print(f"Target precision {args.precision:.0%}, tuned on {half} pairs, "
          f"tested on {len(pairs) - half} other pairs\n")
    print(f"{'':16}{'threshold':>10}{'precision':>11}{'recall':>9}")
    for name, allowed in [("without guard", np.ones(len(pairs), bool)), ("with guard", passes_guard)]:
        threshold = choose_threshold(scores[tune], allowed[tune], duplicate[tune], args.precision)
        if threshold is None:
            print(f"{name:16}  no threshold reaches the target precision")
            continue
        precision, recall = measure((scores[test] >= threshold) & allowed[test], duplicate[test])
        print(f"{name:16}{threshold:10.3f}{precision:11.1%}{recall:9.1%}")

    print("\nSame test pairs at fixed thresholds (precision / recall)")
    print(f"{'threshold':>10}{'without guard':>18}{'with guard':>18}")
    for threshold in (0.80, 0.85, 0.90, 0.95):
        matched = scores[test] >= threshold
        plain = measure(matched, duplicate[test])
        guarded = measure(matched & passes_guard[test], duplicate[test])
        print(f"{threshold:10.2f}" + "".join(f"{p:10.1%} /{r:6.1%}" for p, r in (plain, guarded)))


if __name__ == "__main__":
    main()
