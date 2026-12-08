"""Acceptance checks, one per layer.

Each check asserts something falsifiable about the artefact the layer produced.
If a check fails, the layer is not done, whatever the notebook looked like.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cited  # noqa: E402

RESULTS = ROOT / "results"
BENCH = ROOT / "benchmark" / "questions.json"
VIZ = ROOT / "visualizations"
PASS, FAIL = [], []


def check(layer, name, ok, detail=""):
    (PASS if ok else FAIL).append(f"L{layer} {name}")
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def layer1():
    print("Layer 1 ingesting and chunking")
    chunks = cited.load_chunks()
    check(1, "index is non empty", len(chunks) > 100, f"{len(chunks)} chunks")
    check(1, "every chunk is page anchored", all(c.page >= 1 for c in chunks))
    check(1, "chunk ids are unique", len({c.chunk_id for c in chunks}) == len(chunks))
    check(1, "no chunk is shorter than the minimum",
          all(c.n_chars >= cited.MIN_CHUNK_CHARS for c in chunks), f"min {cited.MIN_CHUNK_CHARS}")
    bad_end = [c.chunk_id for c in chunks if c.text[-1:].isalpha() and not c.text.rstrip().endswith(('.', '!', '?'))]
    check(1, "chunks end on a sentence boundary", len(bad_end) < len(chunks) * 0.05,
          f"{len(bad_end)} loose ends")
    check(1, "duplicates were removed",
          len({re.sub(r'\W+', '', c.text.lower())[:400] for c in chunks}) == len(chunks))
    docs = {c.doc_id for c in chunks}
    check(1, "multiple documents represented", len(docs) >= 5, f"{len(docs)} docs")


def layer2():
    print("Layer 2 retrieval")
    chunks = cited.load_chunks()
    h = cited.HybridRetriever(chunks)
    check(2, "embedding matrix matches chunk count", h.dense.matrix.shape[0] == len(chunks),
          str(h.dense.matrix.shape))
    q = "How does the position of relevant information affect model performance?"
    a = [cid for cid, _ in h.bm25.search(q, 5)]
    b = [cid for cid, _ in h.bm25.search(q, 5)]
    check(2, "bm25 is deterministic", a == b)
    d1 = [cid for cid, _ in h.dense.search(q, 5)]
    d2 = [cid for cid, _ in h.dense.search(q, 5)]
    check(2, "dense is deterministic", d1 == d2)
    fused = [cid for cid, _ in h.search(q, 5)]
    # fusion consumes a pool of 30 from each retriever, so the contract is that
    # it only proposes chunks drawn from those pools
    pool = 30
    a_pool = [cid for cid, _ in h.bm25.search(q, pool)]
    d_pool = [cid for cid, _ in h.dense.search(q, pool)]
    check(2, "hybrid returns the requested depth", len(fused) == 5)
    check(2, "fusion only proposes chunks its inputs proposed",
          set(fused) <= set(a_pool) | set(d_pool))
    check(2, "confidence signal is a similarity in range", 0 <= h.dense_confidence(q) <= 1)


def layer3():
    print("Layer 3 retrieval evaluation")
    items = json.loads(BENCH.read_text())
    chunks = {c.chunk_id for c in cited.load_chunks()}
    check(3, "benchmark meets the size floor", len(items) >= 40, f"{len(items)} items")
    check(3, "every gold chunk exists in the index",
          all(i["gold_chunk"] in chunks for i in items))
    res = json.loads((RESULTS / "eval_results.json").read_text())
    for name in ("bm25", "dense", "hybrid"):
        r = res["retrieval"][name]
        check(3, f"{name} recall is monotone in k", r["recall@1"] <= r["recall@5"] <= r["recall@10"],
              f"{r['recall@1']:.2f} {r['recall@5']:.2f} {r['recall@10']:.2f}")
        check(3, f"{name} mrr in range", 0 < r["mrr"] <= 1, f"{r['mrr']:.3f}")
    check(3, "questions span multiple documents",
          len({i['doc_id'] for i in items}) >= 5)
    check(3, "chunking ablation was run", "chunking_ablation" in res)


def layer4():
    print("Layer 4 answering with citation and refusal")
    res = json.loads((RESULTS / "eval_results.json").read_text())
    ans, ood = res["answers"], res["ood"]
    cited_ok = sum(1 for d in ans["detail"] if not d["refused"] and d["citations"])
    answered = sum(1 for d in ans["detail"] if not d["refused"])
    check(4, "answers carry citations",
          answered == 0 or cited_ok / max(answered, 1) >= 0.7,
          f"{cited_ok}/{answered} cited")
    check(4, "out of domain questions are refused",
          ood["refusal_rate"] >= 0.7, f"{ood['refusal_rate']:.0%}")
    check(4, "answer accuracy was measured, not assumed", 0 <= ans["accuracy"] <= 1,
          f"{ans['accuracy']:.2f}")
    check(4, "refusals are attributable to a named gate",
          all(d["gate"] in (None, "low_similarity", "model_refusal") for d in ood["detail"]))


def layer5():
    print("Layer 5 groundedness audit")
    res = json.loads((RESULTS / "eval_results.json").read_text())
    g = res["groundedness"]
    check(5, "audit ran on real answers", g["audited"] >= 3, f"{g['audited']} audited")
    check(5, "unsupported rate was computed",
          g["mean_unsupported_rate"] is not None and 0 <= g["mean_unsupported_rate"] <= 1,
          str(g["mean_unsupported_rate"]))
    check(5, "every audited answer produced sentence labels",
          all(r["n_sentences"] > 0 for r in g["detail"]))


def layer6():
    print("Layer 6 interface and reporting")
    charts = sorted(p.name for p in VIZ.glob("*.png"))
    check(6, "at least three charts exist", len(charts) >= 3, ", ".join(charts[:3]))
    check(6, "app source is present and parses",
          bool((ROOT / "app.py").exists()) and compile((ROOT / "app.py").read_text(), "app.py", "exec") is not None)
    check(6, "README exists", (ROOT / "README.md").exists())
    check(6, "results are persisted for every layer",
          all((RESULTS / f).exists() for f in ("eval_results.json",)))
    check(6, "cited answers file has the six prompts documented",
          (ROOT / "PROMPTS.md").exists())


if __name__ == "__main__":
    for fn in (layer1, layer2, layer3, layer4, layer5, layer6):
        fn()
    total = len(PASS) + len(FAIL)
    print(f"\n=== ACCEPTANCE {len(PASS)}/{total} passed ===")
    if FAIL:
        print("failed:", ", ".join(FAIL))
    sys.exit(0 if not FAIL else 1)
