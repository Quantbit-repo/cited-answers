"""Build the retrieval benchmark.

Questions are generated from sampled passages by the local model, then verified:
a question is kept only if its answer actually appears in the passage it came
from. That keeps the gold label honest, because the passage is the label by
construction and the answer check proves the question is answerable from it.

Human curation still matters: `scripts/review_questions.py` prints a random
sample for a person to read and veto. Generated labels are a starting point, not
a substitute for judgement.
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cited  # noqa: E402

N_QUESTIONS = 60
GENERATE = """You are writing a retrieval benchmark item.

Read the passage and write ONE specific question that can be answered only from
this passage. Then give its answer as a short phrase, not a sentence.

Do not ask about citation numbers, references, author names or page layout.

Reply with JSON only, exactly in this shape:
{{"question": "...", "answer": "..."}}

Passage:
{passage}
"""

BAD = re.compile(r"^(references|acknowledg|appendix|figure \d|table \d)", re.I)


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def usable(chunk) -> bool:
    if chunk.n_chars < 400:
        return False
    words = len(chunk.text.split())
    if words < 60:
        return False
    if BAD.match(chunk.text):
        return False
    # skip chunks that are mostly citations and numbers
    digits = sum(c.isdigit() for c in chunk.text)
    return digits / len(chunk.text) < 0.25


def gen_fast(prompt):
    """Question generation runs on the small model: it only has to be good enough
    to produce a candidate, because the answer check afterwards decides what stays."""
    import requests
    r = requests.post(f"{cited.OLLAMA}/api/generate",
                      json={"model": "qwen3.5:0.8b", "prompt": prompt, "stream": False, "think": False,
                            "options": {"temperature": 0.0, "num_predict": 120}}, timeout=120)
    r.raise_for_status()
    return r.json().get("response", "")


def make_item(chunk):
    raw = gen_fast(GENERATE.format(passage=chunk.text[:1600]))
    match = re.search(r"\{.*?\}", raw, re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        q, a = str(obj["question"]).strip(), str(obj["answer"]).strip()
    except Exception:
        return None
    if len(q) < 15 or not (2 <= len(a) <= 90):
        return None
    if normalise(a) not in normalise(chunk.text):
        return None          # answer not supported by its own passage: drop it
    return {"question": q, "answer": a, "gold_chunk": chunk.chunk_id,
            "doc_id": chunk.doc_id, "page": chunk.page}


def main():
    chunks = cited.load_chunks()
    pool = [c for c in chunks if usable(c)]
    print(f"{len(pool)} usable chunks out of {len(chunks)}")

    # round robin across documents so no single paper dominates the benchmark
    by_doc = {}
    for c in pool:
        by_doc.setdefault(c.doc_id, []).append(c)
    ordered, i = [], 0
    while len(ordered) < min(len(pool), N_QUESTIONS * 2):
        added = False
        for doc in sorted(by_doc):
            if i < len(by_doc[doc]):
                ordered.append(by_doc[doc][i])
                added = True
        if not added:
            break
        i += 1

    items, attempts = [], 0
    with ThreadPoolExecutor(max_workers=4) as pool_exec:
        for chunk, item in zip(ordered, pool_exec.map(make_item, ordered)):
            attempts += 1
            if item:
                item["qid"] = f"Q{len(items) + 1:03d}"
                items.append(item)
            if len(items) >= N_QUESTIONS:
                break

    out = ROOT / "benchmark" / "questions.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(items, indent=2))
    kept = len(items)
    print(f"attempted {attempts} chunks, kept {kept} verified items, rejected {attempts - kept}")
    print(f"written to {out}")
    docs = sorted({i['doc_id'][:14] for i in items})
    print(f"coverage: {len(docs)} documents")
    for d in docs:
        print("  ", d, sum(1 for i in items if i["doc_id"][:14] == d))


if __name__ == "__main__":
    main()
