# RecallLLM: Semantic Cache for AI Applications

LLM calls are slow and cost money, and users often ask the same thing in
different words. This service returns a saved answer when a new question
**means** the same as an earlier one, and calls the LLM only when it doesn't.

```
question -> embedding -> same meaning as a saved one? -- yes --> saved answer
                                     |
                                     no --> call LLM -> save -> answer
```

## Design

| Part | File | What it does |
|---|---|---|
| Embedder | `embedder.py` | Turns text into a 384-number vector with `bge-small-en-v1.5`, locally on the CPU |
| Cache | `cache.py` | Cosine similarity search over a NumPy matrix, with LRU eviction and TTL expiry |
| Verifier | `verifier.py` | Logistic regression trained on 12,000 labelled question pairs; decides which similar questions really match |
| Guard | `guard.py` | Rejects matches that differ in a number, a negation or an opposite word |
| API | `api.py` | FastAPI endpoints: `POST /ask`, `GET /stats`, `DELETE /cache` |
| LLM | `llm.py` | Any server with an OpenAI-style `/chat/completions` endpoint, or demo mode |

**Why not just a similarity threshold?** "How do I enable 2FA?" and "How do I
disable 2FA?" score 0.912, higher than "How do I reset my password?" and "I
forgot my password, what should I do?" at 0.902. So cosine similarity (at least
0.80) only makes a shortlist. The verifier then scores each candidate from the
same two embeddings, and the guard rejects clear opposites.

**Why not a ready-made reranker?** `ms-marco-MiniLM-L-6-v2` was tested. At the same
target precision it found about 5% of duplicates, against 47% for plain cosine
similarity. It is trained to judge whether a passage answers a query, which is a
different task from judging whether two questions mean the same.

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

Other settings: `CACHE_CAPACITY` (10000), `CACHE_TTL_SECONDS` (3600), and
`CACHE_VERIFIER=off` to use only a cosine threshold, `CACHE_THRESHOLD` (0.90).

## Measuring it

```bash
export PYTHONPATH=.
python scripts/try_similarity.py              # example scores
python scripts/evaluate.py                    # accuracy on Quora Question Pairs
python scripts/benchmark.py                   # speed
python scripts/train_verifier.py              # optional: retrain the verifier
```

`evaluate.py` picks thresholds on 2,000 pairs and reports on 2,000 different ones.
The verifier is trained on neither, nor on any pair that shares a question with them.

## Results

**Accuracy** on 2,000 held-out Quora question pairs. Precision is the share of
matches that were correct; recall is the share of true duplicates that were found.

| Target precision | Cosine only | Cosine + guard | Verifier + guard |
|---|---|---|---|
| 75% | 73.8% / 57.1% | 74.1% / 58.3% | **74.6% / 68.4%** |
| 80% (default) | 79.6% / 47.0% | 79.0% / 46.7% | **80.0% / 56.2%** |
| 85% | 81.5% / 33.5% | 81.5% / 37.7% | **83.6% / 46.3%** |
| 90% | 88.8% / 21.2% | 88.8% / 21.2% | 91.3% / 19.6% |

(Each cell is precision / recall.) The verifier finds more duplicates at every
target except 90%. The threshold saved for the service gives 81.3% / 51.8%.

**Speed** on an Intel Core i3-10110U laptop (Ubuntu on WSL2, CPU only):

| Step | Median | 95th percentile |
|---|---|---|
| Embed one question | 9.79 ms | 14.03 ms |
| Search 1,000 entries | 0.11 ms | 0.20 ms |
| Search 10,000 entries | 1.05 ms | 1.40 ms |
| Search 50,000 entries | 5.27 ms | 7.34 ms |

## Limitations

- Matching still makes mistakes: by default, about 1 in 5 matches in the Quora
  test are not true duplicates. Where a wrong answer is costly, raise the
  threshold and accept fewer cache hits.
- It misses some real matches, including the password example above.
- The guard is a short word list. It fixes clear opposites but changes the Quora
  accuracy very little.
- Not suitable as is for personal or time-sensitive answers, because every user
  shares one cache.
- The cache is in memory, so a restart empties it.
- Two identical questions arriving together can both call the LLM.
