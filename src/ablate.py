import csv
import json
from pathlib import Path

import numpy as np

# src.rank imports faiss before torch; loading torch first crashes faiss on macOS
from src.rank import _MODEL_NAME, _RETRIEVAL_K, JD_QUERY_TEXT, JD_REQUIREMENTS, _load_indexes
from sentence_transformers import SentenceTransformer

from src.eval import _ndcg_at_k
from src.honeypot import check_honeypot
from src.score import DEFAULT_WEIGHTS, score_candidate

_LABELS_PATH = Path("data/labels.json")
_OUTPUT_PATH = Path("results/ablation.csv")
_TOP_N = 100


def _without(component):
    rest = {k: v for k, v in DEFAULT_WEIGHTS.items() if k != component}
    total = sum(rest.values())
    return {**{k: v / total for k, v in rest.items()}, component: 0.0}


def _rank(shortlist, lookup, weights=None, honeypot_filter=True, consulting_penalty=True):
    scored = []
    for cid in shortlist:
        candidate = lookup.get(cid)
        if candidate is None or (honeypot_filter and check_honeypot(candidate)["is_honeypot"]):
            continue
        score = score_candidate(candidate, JD_REQUIREMENTS, weights, consulting_penalty)
        scored.append((round(score, 2), cid))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [cid for _, cid in scored[:_TOP_N]]


def _metrics(ranking, labels, reference):
    # unlabeled candidates are skipped, as in src/eval.py
    relevances = [labels[cid] for cid in ranking if cid in labels]
    return {
        "ndcg@10": round(_ndcg_at_k(relevances, 10), 3),
        "ndcg@50": round(_ndcg_at_k(relevances, 50), 3),
        "labeled_in_top100": len(relevances),
        "strong_fits_in_top100": sum(r == 3 for r in relevances),
        "strong_fit_recall": round(sum(r == 3 for r in relevances) / sum(v == 3 for v in labels.values()), 3),
        "not_a_fit_in_top100": sum(r == 0 for r in relevances),
        "overlap_with_full": len(set(ranking) & set(reference)),
    }


def main():
    labels = json.loads(_LABELS_PATH.read_text())
    model = SentenceTransformer(_MODEL_NAME)
    faiss_index, bm25_index, candidate_ids, lookup = _load_indexes()

    query = model.encode([JD_QUERY_TEXT], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    _, dense = faiss_index.search(query, _RETRIEVAL_K)
    dense = [int(i) for i in dense[0] if i >= 0]
    sparse = np.argsort(bm25_index.get_scores(JD_QUERY_TEXT.lower().split()))[::-1][:_RETRIEVAL_K].tolist()
    shortlists = {
        "hybrid": [candidate_ids[i] for i in set(dense) | set(sparse)],
        "faiss": [candidate_ids[i] for i in dense],
        "bm25": [candidate_ids[i] for i in sparse],
    }

    full = _rank(shortlists["hybrid"], lookup)
    variants = {"full system": full}
    for component in DEFAULT_WEIGHTS:
        variants[f"without {component} score"] = _rank(shortlists["hybrid"], lookup, _without(component))
    variants["FAISS-only retrieval"] = _rank(shortlists["faiss"], lookup)
    variants["BM25-only retrieval"] = _rank(shortlists["bm25"], lookup)
    variants["dense similarity only (no scoring)"] = [
        cid for cid in (candidate_ids[i] for i in dense)
        if not check_honeypot(lookup[cid])["is_honeypot"]
    ][:_TOP_N]
    variants["no honeypot filter"] = _rank(shortlists["hybrid"], lookup, honeypot_filter=False)
    variants["no consulting penalty"] = _rank(shortlists["hybrid"], lookup, consulting_penalty=False)

    rows = [{"variant": name, **_metrics(ranking, labels, full)} for name, ranking in variants.items()]

    _OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with open(_OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Shortlist sizes: hybrid {len(shortlists['hybrid'])}, FAISS {len(shortlists['faiss'])}, BM25 {len(shortlists['bm25'])}")
    header = f"{'variant':38} {'NDCG@10':>8} {'NDCG@50':>8} {'labeled':>8} {'fit=3':>6} {'recall3':>8} {'fit=0':>6} {'overlap':>8}"
    print(header)
    for r in rows:
        print(f"{r['variant']:38} {r['ndcg@10']:8.3f} {r['ndcg@50']:8.3f} {r['labeled_in_top100']:8d} "
              f"{r['strong_fits_in_top100']:6d} {r['strong_fit_recall']:8.3f} {r['not_a_fit_in_top100']:6d} {r['overlap_with_full']:8d}")
    # NDCG here only orders the labeled candidates a variant happens to return, so a variant that returns
    # fewer labeled candidates can score higher; strong-fit recall is the column to compare
    print("\nNDCG skips unlabeled candidates, so compare variants on strong-fit recall (recall3).")
    print(f"Wrote {_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
