"""Timed ranking step for TrustRank. Must complete in under 5 minutes on
CPU with no network access -- everything it needs (model weights,
FAISS index, BM25 index, candidate lookup) was already built offline by
src/precompute.py.
"""

import csv
import pickle
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.honeypot import check_honeypot
from src.score import score_candidate, _normalize, _SKILL_WEIGHTS

_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_INDEX_DIR = Path("data/indexes")
_RETRIEVAL_K = 1000
_OUTPUT_PATH = Path("submission.csv")

JD_REQUIREMENTS = {
    "required_skills": [
        "Python", "Embeddings", "Vector Search", "Information Retrieval", "Sentence Transformers",
    ],
    "preferred_skills": [
        "FAISS", "Semantic Search", "Hugging Face Transformers", "Elasticsearch", "OpenSearch",
        "pgvector", "Pinecone", "Qdrant", "Weaviate", "Milvus",
        "LoRA", "QLoRA", "PEFT", "Fine-tuning LLMs", "Recommendation Systems",
    ],
    "min_years": 5, "max_years": 9,
    "titles": [
        "ai engineer", "senior ai engineer", "lead ai engineer", "ml engineer",
        "machine learning engineer", "senior machine learning engineer",
        "staff machine learning engineer", "applied ml engineer", "ai research engineer",
        "data scientist", "senior data scientist", "nlp engineer", "senior nlp engineer",
        "computer vision engineer", "senior software engineer (ml)", "recommendation systems engineer",
    ],
    "location": "pune",
    "work_mode": "hybrid",
}

JD_QUERY_TEXT = (
    "Senior AI Engineer with expertise in embeddings, vector search, hybrid retrieval, "
    "FAISS, sentence transformers, ranking systems, NDCG evaluation. Production experience "
    "with retrieval systems deployed to real users. Python expert. Pune hybrid role."
)


def _load_indexes():
    faiss_index = faiss.read_index(str(_INDEX_DIR / "faiss.index"))

    with open(_INDEX_DIR / "bm25.pkl", "rb") as f:
        bm25_index = pickle.load(f)
    with open(_INDEX_DIR / "candidate_ids.pkl", "rb") as f:
        candidate_ids = pickle.load(f)
    with open(_INDEX_DIR / "candidates_lookup.pkl", "rb") as f:
        candidates_lookup = pickle.load(f)

    return faiss_index, bm25_index, candidate_ids, candidates_lookup


def _hybrid_shortlist(faiss_index, bm25_index, candidate_ids, query_embedding, query_tokens, k):
    """Retrieves the top-k candidates by dense similarity (FAISS) and by
    sparse keyword overlap (BM25) separately, then unions the two index
    sets. FAISS alone catches semantic matches who describe their work
    in different words than the JD (the "plain-language Tier-5" case);
    BM25 alone catches exact keyword matches FAISS embeddings might
    under-weight. Neither retrieval method alone reliably catches both
    failure modes, so the union is the actual shortlist, not either
    ranked list individually.
    """
    _, faiss_indices = faiss_index.search(query_embedding, k)
    faiss_indices = set(int(i) for i in faiss_indices[0] if i >= 0)

    bm25_scores = bm25_index.get_scores(query_tokens)
    bm25_top_indices = set(np.argsort(bm25_scores)[::-1][:k].tolist())

    shortlist_indices = faiss_indices | bm25_top_indices
    return [candidate_ids[i] for i in shortlist_indices]


def _matched_skills(candidate, skill_list):
    candidate_skills = {_normalize(s.get("name", "")) for s in candidate.get("skills", [])}
    return [skill for skill in skill_list if _normalize(skill) in candidate_skills]


def _build_reasoning(candidate, jd_requirements):
    """Builds a reasoning string purely from the candidate's own data and
    the JD's requirements -- no API call, no template filled with
    placeholders. Each clause is only included if the underlying signal
    actually supports it, so the reasoning can't claim something the
    score didn't actually find.
    """
    clauses = []

    matched_required = _matched_skills(candidate, jd_requirements.get("required_skills", []))
    matched_preferred = _matched_skills(candidate, jd_requirements.get("preferred_skills", []))
    if matched_required:
        clauses.append(f"Matches required skills: {', '.join(matched_required)}.")
    if matched_preferred:
        clauses.append(f"Also has preferred skills: {', '.join(matched_preferred)}.")
    if not matched_required and not matched_preferred:
        clauses.append("No direct overlap with the JD's listed skills.")

    current_title = candidate.get("profile", {}).get("current_title", "")
    jd_titles = [_normalize(t) for t in jd_requirements.get("titles", [])]
    if _normalize(current_title) in jd_titles:
        clauses.append(f"Current title ({current_title}) directly matches a target title.")

    years = candidate.get("profile", {}).get("years_of_experience", 0)
    min_years = jd_requirements.get("min_years", 0)
    max_years = jd_requirements.get("max_years", min_years + 10)
    if min_years <= years <= max_years:
        clauses.append(f"{years} years of experience fits the {min_years}-{max_years} year band.")

    signals = candidate.get("redrob_signals", {})
    if not signals.get("open_to_work_flag", True):
        clauses.append("Not currently marked open to work.")
    elif signals.get("recruiter_response_rate", 0) >= 0.5:
        clauses.append("Responsive to recruiter outreach historically.")

    return " ".join(clauses)


def main():
    start_time = time.time()

    print(f"Loading embedding model {_MODEL_NAME}...")
    model = SentenceTransformer(_MODEL_NAME)
    t_model = time.time()
    print(f"  done in {t_model - start_time:.1f}s")

    print("Loading indexes from disk...")
    faiss_index, bm25_index, candidate_ids, candidates_lookup = _load_indexes()
    t_indexes = time.time()
    print(f"  done in {t_indexes - t_model:.1f}s")

    print("Embedding JD query and running hybrid retrieval...")
    query_embedding = model.encode(
        [JD_QUERY_TEXT], normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)
    query_tokens = JD_QUERY_TEXT.lower().split()

    shortlist_ids = _hybrid_shortlist(
        faiss_index, bm25_index, candidate_ids, query_embedding, query_tokens, _RETRIEVAL_K
    )
    t_retrieval = time.time()
    print(f"  retrieved {len(shortlist_ids)} candidates in {t_retrieval - t_indexes:.1f}s")

    print("Scoring shortlist and filtering honeypots...")
    scored = []
    honeypot_count = 0
    for cid in shortlist_ids:
        candidate = candidates_lookup.get(cid)
        if candidate is None:
            continue
        if check_honeypot(candidate)["is_honeypot"]:
            honeypot_count += 1
            continue
        score = score_candidate(candidate, JD_REQUIREMENTS)
        reasoning = _build_reasoning(candidate, JD_REQUIREMENTS)
        scored.append((round(score, 2), cid, reasoning))
    t_scoring = time.time()
    print(f"  scored {len(scored)} candidates ({honeypot_count} honeypots filtered) in {t_scoring - t_retrieval:.1f}s")

    scored.sort(key=lambda row: (-row[0], row[1]))
    top_100 = scored[:100]

    print(f"Writing top 100 to {_OUTPUT_PATH}...")
    with open(_OUTPUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (score, cid, reasoning) in enumerate(top_100, start=1):
            writer.writerow([cid, rank, f"{score:.2f}", reasoning])

    total_time = time.time() - start_time

    print()
    print(f"Total time: {total_time:.1f}s")
    print(f"Candidates retrieved (shortlist): {len(shortlist_ids)}")
    print(f"Honeypots filtered: {honeypot_count}")
    print("Top 10 titles:")
    for score, cid, _ in top_100[:10]:
        title = candidates_lookup[cid]["profile"]["current_title"]
        print(f"  {score:.1f}  {cid}  {title}")

    print()
    print("Running validator...")
    result = subprocess.run(
        [sys.executable, "data/validate_submission.py", str(_OUTPUT_PATH)],
        capture_output=True, text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)


if __name__ == "__main__":
    main()
