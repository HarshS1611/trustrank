"""Offline index build for TrustRank.

Reads the full 100k-candidate pool, builds a text representation per
candidate, embeds it with BAAI/bge-small-en-v1.5, and builds a FAISS
dense index plus a BM25 sparse index. This runs once, offline, with no
time limit -- the timed step is src/rank.py, which only loads what's
saved here.
"""

import pickle
import time
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_MAX_TOKENS = 512
_BATCH_SIZE = 256
_TOP_SKILLS = 5

_CANDIDATES_PATH = Path("data/candidates.jsonl")
_INDEX_DIR = Path("data/indexes")

_PROFICIENCY_RANK = {"expert": 3, "advanced": 2, "intermediate": 1, "beginner": 0}


def _load_candidates(path):
    """Streams candidates one JSON object per line rather than loading
    the whole 100k-row file as a single parsed list, since we only need
    one record in memory at a time to build its text representation.
    """
    import json

    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _most_recent_role(career_history):
    """Picks the career_history entry with the latest start_date. This
    is usually the is_current role, but going by date rather than the
    is_current flag is more robust if a profile has stale/missing flags.
    """
    if not career_history:
        return None
    return max(career_history, key=lambda role: role.get("start_date", ""))


def _top_skills(skills, n=_TOP_SKILLS):
    """Picks the candidate's n strongest skills by proficiency level,
    breaking ties by endorsement count, since both are signals of
    actual depth rather than just a skill being listed.
    """
    ranked = sorted(
        skills,
        key=lambda s: (_PROFICIENCY_RANK.get(s.get("proficiency"), -1), s.get("endorsements", 0)),
        reverse=True,
    )
    return [s["name"] for s in ranked[:n]]


def _build_text(candidate):
    """Builds the text representation embedded for retrieval: current
    title, headline, summary, top skills, and the most recent role's
    title and description. This mix covers both the candidate's
    self-framing (headline/summary) and concrete evidence of what they
    actually did (skills, recent role description).
    """
    profile = candidate.get("profile", {})
    parts = [
        profile.get("current_title", ""),
        profile.get("headline", ""),
        profile.get("summary", ""),
        ", ".join(_top_skills(candidate.get("skills", []))),
    ]

    recent_role = _most_recent_role(candidate.get("career_history", []))
    if recent_role:
        parts.append(recent_role.get("title", ""))
        parts.append(recent_role.get("description", ""))

    return " ".join(p for p in parts if p)


def _slim_candidate(candidate):
    """Keeps only the fields score.py and honeypot.py actually read,
    dropping certifications/languages -- neither module touches them.
    The full candidate dict for 100k rows is several GB; rank.py loads
    this lookup at startup alongside the FAISS/BM25 indexes, so trimming
    it matters for staying under the 16GB ranking-step budget.
    """
    return {
        "candidate_id": candidate["candidate_id"],
        "profile": candidate["profile"],
        "career_history": candidate["career_history"],
        "education": candidate["education"],
        "skills": candidate["skills"],
        "redrob_signals": candidate["redrob_signals"],
    }


def _truncate_to_tokens(text, tokenizer, max_tokens=_MAX_TOKENS):
    """Truncates text to at most max_tokens using the embedding model's
    own tokenizer, so the truncation boundary matches what the model
    will actually see rather than an approximate word count.
    """
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text
    truncated_ids = token_ids[:max_tokens]
    return tokenizer.decode(truncated_ids)


def main():
    start_time = time.time()

    _INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading embedding model {_MODEL_NAME}...")
    model = SentenceTransformer(_MODEL_NAME)
    tokenizer = model.tokenizer

    candidate_ids = []
    candidates_lookup = {}
    texts = []

    print(f"Reading candidates from {_CANDIDATES_PATH}...")
    for candidate in tqdm(_load_candidates(_CANDIDATES_PATH), desc="Building texts"):
        cid = candidate["candidate_id"]
        text = _truncate_to_tokens(_build_text(candidate), tokenizer)

        candidate_ids.append(cid)
        candidates_lookup[cid] = _slim_candidate(candidate)
        texts.append(text)

    print(f"Embedding {len(texts)} candidates in batches of {_BATCH_SIZE}...")
    embeddings = model.encode(
        texts,
        batch_size=_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    print("Building FAISS flat index...")
    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)

    print("Building BM25 index...")
    tokenized_corpus = [text.lower().split() for text in tqdm(texts, desc="Tokenizing for BM25")]
    bm25_index = BM25Okapi(tokenized_corpus)

    print(f"Saving indexes to {_INDEX_DIR}...")
    faiss.write_index(faiss_index, str(_INDEX_DIR / "faiss.index"))

    with open(_INDEX_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(bm25_index, f)

    with open(_INDEX_DIR / "candidate_ids.pkl", "wb") as f:
        pickle.dump(candidate_ids, f)

    with open(_INDEX_DIR / "candidates_lookup.pkl", "wb") as f:
        pickle.dump(candidates_lookup, f)

    elapsed = time.time() - start_time
    print(f"Done. Indexed {len(candidate_ids)} candidates in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
