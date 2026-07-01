"""Post-ranking reasoning polish for TrustRank. Not timed, not part of
the 5-minute ranking budget -- this runs after src/rank.py has already
produced submission.csv, and only rewrites the reasoning column's prose.

The model is given the existing reasoning strings (themselves built
purely from real score components in src/rank.py's _build_reasoning) and
told to rewrite them for fluency only. It is explicitly told not to
introduce any claim that isn't already in the input, since the
mechanical reasoning is the only thing in this pipeline that's been
verified against the candidate's actual data -- the LLM has no access to
the candidate record itself, so it cannot ground a new claim even if it
wanted to.

Two backends:
  --backend ollama (default) -- local, free, no quota wall. Requires the
    Ollama app running (localhost:11434) and a model pulled.
  --backend gemini -- requires GEMINI_API_KEY. gemini-2.5-flash's free
    tier caps out at 20 requests/day, so this is batched too, but the
    daily cap can still be exhausted by a handful of runs.

Requests are batched (many reasoning strings per call, not one call per
candidate) for both backends -- it's a hard requirement for Gemini's
free tier, and just generally faster for Ollama too.
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

_SUBMISSION_PATH = Path("submission.csv")
_BATCH_SIZE = 20

_DEFAULT_BACKEND = "ollama"
_OLLAMA_MODEL = "gemma4:e4b"
_GEMINI_MODEL = "gemini-2.5-flash"

_SYSTEM_INSTRUCTION = (
    "You rewrite recruiter-facing candidate reasoning notes for fluency and "
    "natural tone. You will receive a JSON array of N reasoning notes. Return "
    "a JSON array of exactly N rewritten notes, in the same order, with no "
    "other text before or after the array. Each rewritten note should be 1-2 "
    "natural sentences a recruiter would actually write. Do not add, remove, "
    "or change any factual claim -- every skill, title, experience figure, or "
    "behavioral signal you mention must already appear in the corresponding "
    "input note. Do not invent anything not present in the input."
)


def _chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _parse_json_array(text, expected_len):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    polished = json.loads(text)
    if isinstance(polished, list) and len(polished) == expected_len:
        return [str(p).strip() for p in polished]
    raise ValueError(f"expected {expected_len} items, got {polished!r}")


_MAX_RETRIES = 4
_RETRYABLE_MARKERS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")


def _polish_batch_gemini(client, reasonings):
    """Sends one batch as a JSON array to Gemini, retrying transient
    503/429 errors with backoff. Falls back to the original strings on
    failure -- a malformed or missing response here would otherwise
    silently misalign reasoning to the wrong candidate row.
    """
    last_error = None
    for attempt in range(_MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=_GEMINI_MODEL,
                contents=json.dumps(reasonings),
                config={"system_instruction": _SYSTEM_INSTRUCTION},
            )
            return _parse_json_array(response.text, len(reasonings))
        except Exception as e:
            last_error = e
            if not any(marker in str(e) for marker in _RETRYABLE_MARKERS):
                break
            if attempt < _MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
    print(f"  batch polish failed ({last_error}), keeping {len(reasonings)} originals for this batch.")
    return reasonings


def _polish_batch_ollama(client, reasonings):
    """Sends one batch to a local Ollama model. No quota/rate-limit
    retry logic needed here -- failures are connection/model issues
    (Ollama not running, model not pulled), which retrying won't fix,
    so this fails the batch once and falls back to the originals.
    """
    try:
        response = client.chat(
            model=_OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_INSTRUCTION},
                {"role": "user", "content": json.dumps(reasonings)},
            ],
        )
        return _parse_json_array(response["message"]["content"], len(reasonings))
    except Exception as e:
        print(f"  batch polish failed ({e}), keeping {len(reasonings)} originals for this batch.")
        return reasonings


def _get_backend(name):
    if name == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print(
                "GEMINI_API_KEY is not set. Set it in your environment or a .env "
                "file before running polish --backend gemini.",
                file=sys.stderr,
            )
            sys.exit(1)
        from google import genai
        return genai.Client(api_key=api_key), _polish_batch_gemini, _GEMINI_MODEL

    if name == "ollama":
        import ollama
        try:
            ollama.list()
        except Exception:
            print(
                "Could not reach Ollama at localhost:11434. Make sure the Ollama "
                f"app is running and `{_OLLAMA_MODEL}` is pulled (`ollama pull {_OLLAMA_MODEL}`).",
                file=sys.stderr,
            )
            sys.exit(1)
        return ollama, _polish_batch_ollama, _OLLAMA_MODEL

    print(f"Unknown backend '{name}'. Use 'ollama' or 'gemini'.", file=sys.stderr)
    sys.exit(1)


def main():
    start_time = time.time()

    backend_name = _DEFAULT_BACKEND
    if "--backend" in sys.argv:
        backend_name = sys.argv[sys.argv.index("--backend") + 1]

    client, polish_batch, model_name = _get_backend(backend_name)

    with open(_SUBMISSION_PATH) as f:
        rows = list(csv.DictReader(f))

    batches = list(_chunks(rows, _BATCH_SIZE))
    print(f"Polishing {len(rows)} reasoning strings in {len(batches)} batches of up to {_BATCH_SIZE} with {backend_name}:{model_name}...")

    for batch_num, batch in enumerate(batches, start=1):
        reasonings = [row["reasoning"] for row in batch]
        polished = polish_batch(client, reasonings)
        for row, new_reasoning in zip(batch, polished):
            row["reasoning"] = new_reasoning
        print(f"  batch {batch_num}/{len(batches)} done ({len(batch)} candidates)")

    with open(_SUBMISSION_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.time() - start_time
    print(f"Done in {elapsed:.1f}s. {len(rows)} rows written to {_SUBMISSION_PATH}.")


if __name__ == "__main__":
    main()
