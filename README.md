# TrustRank

AI-powered candidate ranking system for the Redrob Intelligent Candidate Discovery & Ranking Challenge.

Ranks 100,000 candidates against a Senior AI Engineer JD and outputs the top 100 as a validated CSV — in under 5 minutes, on CPU, with no network access during ranking.

## How it works

**Offline (once):** `uv run precompute` (~16 min)
- Embeds all 100k candidates with `BAAI/bge-small-en-v1.5`
- Builds a FAISS dense index + BM25 sparse index
- Saves indexes to `data/indexes/`

**Ranking (timed, <5 min):** `uv run rank` (~12 sec)
1. **Hybrid retrieval** — FAISS top-1000 ∪ BM25 top-1000 → ~1700 candidate shortlist
2. **Honeypot detection** — 5 impossibility checks filter fabricated profiles
3. **Deterministic scoring** — 5-component weighted formula, no LLM needed:
   - Skill match (35%) — proficiency-weighted, required vs preferred split
   - Title/career fit (25%) — Jaccard on domain-only tokens, consulting-firm penalty
   - Experience years (15%) — penalty for under/over vs the 5–9yr band
   - Behavioral availability (15%) — recruiter response rate, notice period, recency
   - Location/work-mode fit (10%) — Pune + hybrid compatibility matrix
4. Writes `submission.csv` with rank, score, and reasoning for each candidate

## Quick start

```bash
# Install dependencies
uv sync

# Build indexes (one-time, ~16 min)
uv run precompute

# Rank and output submission.csv (~12 sec)
uv run rank
```

## Project structure

```
src/
  precompute.py        # Offline index build (FAISS + BM25)
  rank.py              # Hybrid retrieval + scoring + output
  score.py             # Five-component scoring formula
  honeypot.py          # Impossibility-based honeypot detection
  eval.py              # Hand-labeling harness + NDCG@10/50 evaluation
  ablate.py            # Component and retrieval ablations against the hand labels
  polish_reasoning.py  # Optional: LLM-polished reasoning prose (post-ranking)
app.py                 # Streamlit sandbox (no ML inference, pure scoring)
data/
  candidates.jsonl           # 100k candidate pool (gitignored)
  validate_submission.py     # Organizer's submission validator
submission_metadata.yaml     # Team and methodology metadata
```

## Evaluation

NDCG@50 = **0.887** (NDCG@10 = 0.835) on the 84 hand-labeled candidates that appear in the top-100 output (126 labels in total). The full system finds 67 of the 70 candidates labeled as strong fits; see [Ablation](#ablation).

```bash
uv run evaluate label --from-submission  # label candidates in your submission
uv run evaluate                          # compute NDCG@10 and NDCG@50
```

## Ablation

`uv run ablate` (~12 sec) reruns the ranking with one piece removed at a time and scores each top 100 against the hand labels. Results go to `results/ablation.csv`.

| variant | strong fits in top 100 (of 70) | recall | overlap with full top 100 |
|---|---:|---:|---:|
| full system | 67 | 0.957 | 100 |
| without title/career fit | 18 | 0.257 | 26 |
| without skill match | 57 | 0.814 | 80 |
| without behavioral availability | 60 | 0.857 | 87 |
| without experience fit | 64 | 0.914 | 86 |
| without location/work-mode fit | 64 | 0.914 | 92 |
| FAISS-only retrieval | 55 | 0.786 | 79 |
| BM25-only retrieval | 57 | 0.814 | 87 |
| dense similarity only, no scoring | 26 | 0.371 | 34 |
| no honeypot filter | 67 | 0.957 | 99 |
| no consulting penalty | 67 | 0.957 | 100 |

Removed components get their weight shared out among the others in proportion.

- Every scoring component earns its place. Title/career fit matters most: without it, only 18 of the 70 strong fits make the top 100.
- Hybrid retrieval beats either retriever on its own (67 strong fits, against 55 for FAISS and 57 for BM25).
- Ranking by embedding similarity alone finds only 26, so the deterministic scoring does most of the work.
- The honeypot filter changes only one candidate in this top 100, and the consulting penalty changes none. They protect against cases this JD's shortlist barely contains.

NDCG is not the right metric for comparing variants here. It skips unlabeled candidates, so a variant that returns fewer labeled candidates can score higher (dense-only gets NDCG@10 = 1.000 with 26 strong fits). Recall of the labeled strong fits is the column to compare. It favours the full system somewhat, because most labels were collected on the full system's own top 100.

## Limitations

- One person labeled all 126 candidates, and most labels came from this system's own top 100. That favours the system being evaluated, so the numbers above are optimistic.
- The data is the challenge's synthetic candidate pool, generated with its own patterns (for example, 36% of profiles reuse a role description).
- The weights were set by judgment, not fitted, and were checked against a single job description.
- The honeypot checks catch structural impossibilities only. CAND_0000031 (rank 7, labeled not a fit) copies one role's description into an unrelated industry and isn't caught.

## Next steps

- Fairer evaluation: label candidates pooled from several rankers, relabel a random subset to measure consistency, and report bootstrap intervals.
- Fit the five weights from labels with cross-validation and compare them with the hand-set ones.
- Compare the deterministic scorer with a cross-encoder reranker on the same shortlist, to measure what explainability costs.
- Test whether the formula transfers to other job descriptions.

## Optional: polish reasoning prose

```bash
uv run polish                   # local Ollama (gemma4:e4b, default)
uv run polish --backend gemini  # Gemini 2.5 Flash (requires GEMINI_API_KEY in .env)
```

The LLM rewrites existing reasoning strings for fluency only — it never sees raw candidate data and is instructed not to add any new factual claims.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager
- ~4 GB disk for model weights + indexes
- 16 GB RAM (for ranking step)
- CPU only — no GPU needed
