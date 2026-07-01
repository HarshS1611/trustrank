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
  polish_reasoning.py  # Optional: LLM-polished reasoning prose (post-ranking)
app.py                 # Streamlit sandbox (no ML inference, pure scoring)
data/
  candidates.jsonl           # 100k candidate pool (gitignored)
  submission_metadata.yaml   # Team and methodology metadata
  validate_submission.py     # Organizer's submission validator
```

## Evaluation

NDCG@50 = **0.884** against 43 hand-labeled ground truth judgments on the actual top-100 output.

```bash
uv run evaluate label --from-submission  # label candidates in your submission
uv run evaluate                          # compute NDCG@10 and NDCG@50
```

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
