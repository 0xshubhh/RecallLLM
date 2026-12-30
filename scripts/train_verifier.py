"""Trains recall_llm/verifier.npz on Quora pairs that evaluate.py never uses.

Pairs that share a question with the evaluation set are left out, so the
reported accuracy is on questions the model has not seen.
"""
import argparse

import numpy as np

from evaluate import HELD_OUT, choose_threshold, embed_pairs, load_pairs
from recall_llm.embedder import Embedder
from recall_llm.verifier import WEIGHTS, Verifier, pair_features


def train(x, y, steps=400, learning_rate=0.01, l2=0.01):
    """Logistic regression fitted with the Adam optimiser."""
    weights = np.zeros(x.shape[1], np.float32)
    bias, momentum, variance = 0.0, 0.0, 0.0
    for step in range(1, steps + 1):
        error = 1 / (1 + np.exp(-(x @ weights + bias))) - y
        gradient = x.T @ error / len(y) + l2 * weights  # l2 discourages overfitting
        momentum = 0.9 * momentum + 0.1 * gradient
        variance = 0.999 * variance + 0.001 * gradient ** 2
        step_size = (momentum / (1 - 0.9 ** step)) / (np.sqrt(variance / (1 - 0.999 ** step)) + 1e-8)
        weights -= (learning_rate * step_size).astype(np.float32)
        bias -= 0.5 * float(error.mean())
    return weights, bias


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=12000)
    parser.add_argument("--precision", type=float, default=0.80, help="target precision")
    args = parser.parse_args()

    pairs = load_pairs()
    held_out = pairs[:HELD_OUT]
    seen = {q.strip().lower() for p in held_out for q in p[:2]}
    training = [p for p in pairs[HELD_OUT:]
                if p[0].strip().lower() not in seen and p[1].strip().lower() not in seen]
    training = training[:args.pairs]

    print(f"Embedding {len(training)} training pairs (takes a few minutes)...")
    embedder = Embedder()
    a, b, duplicate = embed_pairs(embedder, training)
    x = pair_features(a, b)
    mean, std = x.mean(axis=0), x.std(axis=0)
    weights, bias = train((x - mean) / std, duplicate.astype(np.float32))
    np.savez(WEIGHTS, mean=mean, std=std, weights=weights, bias=bias, threshold=0.5)

    # Choose the threshold on the tuning half only, never on the test half.
    a, b, duplicate = embed_pairs(embedder, held_out[:HELD_OUT // 2])
    scores = Verifier()(a, b)
    threshold = choose_threshold(scores, duplicate, args.precision)
    np.savez(WEIGHTS, mean=mean, std=std, weights=weights, bias=bias, threshold=threshold)
    print(f"Saved {WEIGHTS.name}, threshold {threshold:.3f}")


if __name__ == "__main__":
    main()
