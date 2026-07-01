"""TrustRank sandbox -- the hosted demo required by the submission spec
("a working hosted environment where your ranker can be run on a small
sample"). Deliberately lightweight: only src.score and src.honeypot are
imported, not the FAISS/sentence-transformers pipeline in src.rank, so
this boots fast on a free-tier host and runs entirely on whatever small
candidate sample is loaded -- it's a demo of the scoring logic, not a
copy of the full 100k-candidate timed pipeline.
"""

import json

import streamlit as st

from src.honeypot import check_honeypot
from src.score import _normalize, score_candidate

_DEFAULT_CANDIDATES_PATH = "data/sample_candidates.json"

_DEFAULT_JD = {
    "required_skills": ["Python", "Embeddings", "Vector Search", "Information Retrieval", "Sentence Transformers"],
    "preferred_skills": ["FAISS", "Pinecone", "Qdrant", "Weaviate", "Elasticsearch", "LoRA", "QLoRA"],
    "min_years": 5,
    "max_years": 9,
    "titles": [
        "ai engineer", "senior ai engineer", "lead ai engineer", "ml engineer",
        "machine learning engineer", "senior machine learning engineer",
        "ai research engineer", "data scientist", "nlp engineer",
        "recommendation systems engineer",
    ],
    "location": "pune",
    "work_mode": "hybrid",
}


def _parse_list(text):
    return [item.strip() for item in text.split(",") if item.strip()]


def _matched_skills(candidate, skill_list):
    candidate_skills = {_normalize(s.get("name", "")) for s in candidate.get("skills", [])}
    return [skill for skill in skill_list if _normalize(skill) in candidate_skills]


def _build_reasoning(candidate, jd_requirements):
    matched_required = _matched_skills(candidate, jd_requirements.get("required_skills", []))
    matched_preferred = _matched_skills(candidate, jd_requirements.get("preferred_skills", []))
    clauses = []
    if matched_required:
        clauses.append(f"Matches required skills: {', '.join(matched_required)}.")
    if matched_preferred:
        clauses.append(f"Also has preferred skills: {', '.join(matched_preferred)}.")
    if not matched_required and not matched_preferred:
        clauses.append("No direct overlap with the JD's listed skills.")
    return " ".join(clauses)


def _render_jd_form():
    st.subheader("Job requirements")
    col1, col2 = st.columns(2)
    with col1:
        required_skills = _parse_list(
            st.text_input("Required skills (comma-separated)", ", ".join(_DEFAULT_JD["required_skills"]))
        )
        min_years = st.number_input("Min years", min_value=0, value=_DEFAULT_JD["min_years"])
        location = st.text_input("Location", _DEFAULT_JD["location"])
    with col2:
        preferred_skills = _parse_list(
            st.text_input("Preferred skills (comma-separated)", ", ".join(_DEFAULT_JD["preferred_skills"]))
        )
        max_years = st.number_input("Max years", min_value=0, value=_DEFAULT_JD["max_years"])
        work_mode = st.selectbox("Work mode", ["hybrid", "remote", "onsite", "flexible"], index=0)

    titles = _parse_list(
        st.text_input("Target titles (comma-separated)", ", ".join(_DEFAULT_JD["titles"]))
    )

    return {
        "required_skills": required_skills,
        "preferred_skills": preferred_skills,
        "min_years": min_years,
        "max_years": max_years,
        "titles": titles,
        "location": location,
        "work_mode": work_mode,
    }


def _load_candidates(uploaded_file):
    if uploaded_file is not None:
        return json.load(uploaded_file)
    with open(_DEFAULT_CANDIDATES_PATH) as f:
        return json.load(f)


def main():
    st.set_page_config(page_title="TrustRank Sandbox", layout="wide")
    st.title("TrustRank Sandbox")
    st.caption(
        "Demo of the scoring + honeypot logic on a small candidate sample. "
        "The full timed pipeline (hybrid FAISS+BM25 retrieval over the 100k-candidate "
        "pool) lives in src/rank.py and isn't run here -- this exercises the same "
        "src.score.score_candidate and src.honeypot.check_honeypot used there."
    )

    jd_requirements = _render_jd_form()

    st.subheader("Candidates")
    uploaded_file = st.file_uploader(
        "Upload a candidate JSON file (list of candidate records). Defaults to data/sample_candidates.json.",
        type="json",
    )

    if st.button("Rank candidates", type="primary"):
        candidates = _load_candidates(uploaded_file)

        results = []
        honeypots = []
        for candidate in candidates:
            honeypot_result = check_honeypot(candidate)
            if honeypot_result["is_honeypot"]:
                honeypots.append((candidate["candidate_id"], candidate["profile"]["current_title"], honeypot_result["reasons"]))
                continue
            score = score_candidate(candidate, jd_requirements)
            reasoning = _build_reasoning(candidate, jd_requirements)
            results.append({
                "candidate_id": candidate["candidate_id"],
                "title": candidate["profile"]["current_title"],
                "score": round(score, 1),
                "reasoning": reasoning,
            })

        results.sort(key=lambda r: -r["score"])
        for rank, row in enumerate(results, start=1):
            row["rank"] = rank

        st.success(f"Ranked {len(results)} candidates, filtered {len(honeypots)} honeypots.")
        st.dataframe(
            results,
            column_order=["rank", "candidate_id", "title", "score", "reasoning"],
            hide_index=True,
            use_container_width=True,
        )

        if honeypots:
            with st.expander(f"{len(honeypots)} honeypots filtered out"):
                for cid, title, reasons in honeypots:
                    st.write(f"**{cid}** ({title}) -- flagged: {', '.join(reasons)}")


if __name__ == "__main__":
    main()
