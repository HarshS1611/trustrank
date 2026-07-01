"""Hand-labeled evaluation harness for TrustRank.

The scoring weights in src/score.py are judgment calls -- this module
is how those judgment calls get checked against an actual human opinion
of what a good candidate looks like, rather than just looking plausible
from code inspection. Two modes:

  uv run evaluate label                    -- label data/sample_candidates.json
  uv run evaluate label --from-submission   -- label submission.csv's top 100
  uv run evaluate                            -- compute NDCG@10/@50 of submission.csv
                                                 against data/labels.json
"""

import csv
import json
import pickle
import sys
from math import log2
from pathlib import Path

_SAMPLE_CANDIDATES_PATH = Path("data/sample_candidates.json")
_LABELS_PATH = Path("data/labels.json")
_SUBMISSION_PATH = Path("submission.csv")
_CANDIDATES_LOOKUP_PATH = Path("data/indexes/candidates_lookup.pkl")

_PROFICIENCY_RANK = {"expert": 3, "advanced": 2, "intermediate": 1, "beginner": 0}

_LABEL_PROMPT = (
    "Relevance for Senior AI Engineer role -- "
    "3=strong fit, 2=possible fit, 1=weak fit, 0=not a fit, s=skip: "
)


def _top_skills(skills, n=5):
    ranked = sorted(
        skills,
        key=lambda s: (_PROFICIENCY_RANK.get(s.get("proficiency"), -1), s.get("endorsements", 0)),
        reverse=True,
    )
    return [s["name"] for s in ranked[:n]]


def _load_labels():
    if _LABELS_PATH.exists():
        with open(_LABELS_PATH) as f:
            return json.load(f)
    return {}


def _save_labels(labels):
    with open(_LABELS_PATH, "w") as f:
        json.dump(labels, f, indent=2)


def _load_candidates_from_submission():
    """Loads the candidates actually in submission.csv's top 100, rather
    than an arbitrary fixed sample. data/sample_candidates.json is just
    the first 50 rows of the 100k pool and is dominated by non-ML roles
    -- labeling it produces almost no overlap with who an ML-heavy JD
    actually ranks highly, which makes NDCG against it meaningless. The
    submission itself is where the real signal to judge is.
    """
    with open(_SUBMISSION_PATH) as f:
        submission_ids = [row["candidate_id"] for row in csv.DictReader(f)]

    with open(_CANDIDATES_LOOKUP_PATH, "rb") as f:
        lookup = pickle.load(f)

    return [lookup[cid] for cid in submission_ids if cid in lookup]


def label(from_submission=False):
    """Walks through a set of candidates one at a time, asking for a 0-3
    relevance judgment against the JD. Labels are saved after every
    entry (not batched at the end) so an interrupted session loses
    nothing, and already-labeled candidates are skipped on resume so
    re-running this doesn't mean re-answering the same questions.
    """
    if from_submission:
        candidates = _load_candidates_from_submission()
    else:
        with open(_SAMPLE_CANDIDATES_PATH) as f:
            candidates = json.load(f)

    labels = _load_labels()
    already_labeled = len(labels)
    print(f"{already_labeled} candidates already labeled. Resuming...\n")

    for candidate in candidates:
        cid = candidate["candidate_id"]
        if cid in labels:
            continue

        profile = candidate.get("profile", {})
        recent_company = profile.get("current_company", "")

        print(f"--- {cid} ---")
        print(f"Title:      {profile.get('current_title', '')}")
        print(f"Experience: {profile.get('years_of_experience', '?')} years")
        print(f"Company:    {recent_company}")
        print(f"Top skills: {', '.join(_top_skills(candidate.get('skills', [])))}")

        while True:
            answer = input(_LABEL_PROMPT).strip().lower()
            if answer == "s":
                break
            if answer in {"0", "1", "2", "3"}:
                labels[cid] = int(answer)
                _save_labels(labels)
                break
            print("  Enter 0, 1, 2, 3, or s.")

        print()

    print(f"Done. {len(labels)} candidates labeled, saved to {_LABELS_PATH}.")


def _dcg(relevances):
    return sum(rel / log2(i + 2) for i, rel in enumerate(relevances))


def _ndcg_at_k(relevances, k):
    actual = relevances[:k]
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg == 0:
        return 0.0
    return _dcg(actual) / idcg


def evaluate():
    """Scores submission.csv against the hand labels: walks the
    submission in rank order, keeps only candidates that have a label
    (unlabeled candidates are skipped rather than treated as relevance
    0 -- we genuinely don't know their relevance, and silently scoring
    them as irrelevant would understate NDCG for reasons that have
    nothing to do with ranking quality), then computes NDCG@10/@50 on
    that filtered relevance sequence against its own ideal ordering.
    """
    labels = _load_labels()
    if not labels:
        print(f"No labels found at {_LABELS_PATH}. Run `uv run evaluate label` first.")
        return

    with open(_SUBMISSION_PATH) as f:
        submission_rows = list(csv.DictReader(f))

    labeled_relevances = []
    top_10_breakdown = []

    for i, row in enumerate(submission_rows):
        cid = row["candidate_id"]
        label_value = labels.get(cid)
        if label_value is not None:
            labeled_relevances.append(label_value)
        if i < 10:
            top_10_breakdown.append((row["rank"], cid, row["score"], label_value))

    ndcg_10 = _ndcg_at_k(labeled_relevances, 10)
    ndcg_50 = _ndcg_at_k(labeled_relevances, 50)

    print(f"Labeled candidates appearing in submission: {len(labeled_relevances)} / {len(labels)} total labels")
    print(f"NDCG@10: {ndcg_10:.3f}")
    print(f"NDCG@50: {ndcg_50:.3f}")
    print()
    print("Top 10 breakdown:")
    for rank, cid, score, label_value in top_10_breakdown:
        label_str = str(label_value) if label_value is not None else "unlabeled"
        print(f"  rank {rank}  {cid}  score={score}  label={label_str}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "label":
        label(from_submission="--from-submission" in sys.argv[2:])
    else:
        evaluate()


if __name__ == "__main__":
    main()
