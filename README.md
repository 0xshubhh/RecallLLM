# RecallLLM: Semantic Cache for AI Applications

LLM calls are slow and cost money, and users often ask the same thing in
different words. This service returns a saved answer when a new question
**means** the same as an earlier one, and calls the LLM only when it doesn't.

```
question -> embedding -> similar saved question? -- yes --> saved answer
                                   |
                                   no --> call LLM -> save -> answer
```

## Design

| Part | File | What it does |
|---|---|---|
| Embedder | `embedder.py` | Turns text into a 384-number vector with `bge-small-en-v1.5`, locally on the CPU |
| Cache | `cache.py` | Cosine similarity search over a NumPy matrix, with LRU eviction and TTL expiry |
| Guard | `guard.py` | Rejects matches that differ in a number, a negation or an opposite word |
| API | `api.py` | FastAPI endpoints: `POST /ask`, `GET /stats`, `DELETE /cache` |
| LLM | `llm.py` | Any server with an OpenAI-style `/chat/completions` endpoint, or demo mode |

**Why a guard?** "How do I enable 2FA?" and "How do I disable 2FA?" score 0.912,
higher than "How do I reset my password?" and "I forgot my password, what should
I do?" at 0.902. No threshold can separate these two pairs.

**Why compare against every entry?** It is exact and simple, and at 10,000
entries it takes far less time than computing the embedding. An approximate
index such as HNSW would only pay off at a much larger size.

## Setup (Linux or WSL)

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest                              # tests, no model download needed
uvicorn recall_llm.main:app               # then open http://localhost:8000/docs
```

Without an LLM the service runs in **demo mode** and returns placeholder answers.
To use a real one, set these before starting (this example is local Ollama):

```bash
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=your-model-name
export LLM_API_KEY=...                        # only for hosted services
```

Other settings: `CACHE_THRESHOLD` (0.90), `CACHE_CAPACITY` (10000),
`CACHE_TTL_SECONDS` (3600).

## Measuring it

```bash
export PYTHONPATH=.
python scripts/try_similarity.py              # example scores
python scripts/evaluate.py                    # accuracy on Quora Question Pairs
python scripts/benchmark.py                   # speed
```

`evaluate.py` picks a threshold on 2,000 pairs and reports on 2,000 different ones.

## Results

Measured on an Intel Core i3-10110U laptop (Ubuntu on WSL2, CPU only).

**Accuracy** on 2,000 Quora question pairs that were not used for tuning.
Precision is the share of matches that were correct; recall is the share of
true duplicates that were found.

| Threshold | Precision / recall, no guard | Precision / recall, with guard |
|---|---|---|
| 0.80 | 62.1% / 94.0% | 63.5% / 86.9% |
| 0.85 | 67.5% / 80.9% | 68.6% / 76.0% |
| 0.90 (default) | 75.2% / 55.9% | 75.6% / 53.8% |
| 0.95 | 86.1% / 26.4% | 86.0% / 26.3% |
| 0.975 (tuned for 90% precision) | 92.5% / 13.1% | 92.5% / 13.1% |

**Speed** of the two steps in a cache lookup:

| Step | Median | 95th percentile |
|---|---|---|
| Embed one question | 9.79 ms | 14.03 ms |
| Search 1,000 entries | 0.11 ms | 0.20 ms |
| Search 10,000 entries | 1.05 ms | 1.40 ms |
| Search 50,000 entries | 5.27 ms | 7.34 ms |

## Limitations

- Similarity alone makes mistakes: at the default 0.90 threshold, roughly a
  quarter of the matches in the Quora test are not true duplicates. A higher
  threshold is safer but finds fewer matches.
- The guard is a short word list. It fixes clear opposites but changes the Quora
  accuracy very little.
- Not suitable as is for personal or time-sensitive answers, because every user
  shares one cache.
- The cache is in memory, so a restart empties it.
- Two identical questions arriving together can both call the LLM.
