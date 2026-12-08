"""Run the retrieval benchmark and the answer layer evaluation.

Reports, for each retrieval strategy: recall at 1, 5 and 10, and mean reciprocal
rank. Then evaluates answering: does the generated answer contain the gold
answer, how often does the system refuse, does it refuse out of domain
questions, and are its sentences supported by the passage it cited.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cited  # noqa: E402

VIZ = ROOT / "visualizations"
RESULTS = ROOT / "results"
KS = (1, 5, 10)

OOD_QUESTIONS = [
    "What is the capital city of Peru?",
    "Who won the 1994 football world cup?",
    "How do I bake sourdough bread at home?",
    "What is the boiling point of mercury?",
    "Which planet has the most moons?",
    "What is the population of Lagos in 2026?",
    "How do I change a car tyre safely?",
    "What year did the Berlin Wall fall?",
    "What is the best fertiliser for cassava?",
    "Who wrote the novel Things Fall Apart?",
    "How many bones are in the human hand?",
    "What is the exchange rate of the naira today?",
    "Which country has the largest rainforest?",
    "How do I renew a passport in Ghana?",
    "What is the average rainfall in Nairobi?",
    "Who invented the telephone?",
    "What are the symptoms of vitamin D deficiency in adults?",
    "How long should I boil an egg?",
    "What is the deepest ocean trench?",
    "Which programming language is fastest for web servers?",
]


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", str(text).lower()).strip()


def recall_mrr(retriever, items, name):
    hits = {k: 0 for k in KS}
    rr = []
    per_item = []
    for item in items:
        ranking = [cid for cid, _ in retriever.search(item["question"], max(KS))]
        rank = ranking.index(item["gold_chunk"]) + 1 if item["gold_chunk"] in ranking else None
        for k in KS:
            hits[k] += int(rank is not None and rank <= k)
        rr.append(1.0 / rank if rank else 0.0)
        per_item.append({"qid": item["qid"], "rank": rank})
    n = len(items)
    metrics = {f"recall@{k}": round(hits[k] / n, 4) for k in KS}
    metrics["mrr"] = round(float(np.mean(rr)), 4)
    metrics["missed"] = sum(1 for p in per_item if p["rank"] is None)
    print(f"{name:8} " + "  ".join(f"{k}={v}" for k, v in metrics.items()))
    return metrics, per_item


def chunking_ablation(items):
    """Compare sentence aware chunks with fixed size chunks, BM25 only.

    BM25 only is deliberate: it isolates chunking from embedding quality, so any
    difference is attributable to how the text was split.
    """
    chunks = cited.build_index(chunk_chars=400, overlap=80, tag="fixed400")
    bm = cited.BM25Retriever(chunks)
    hits = {k: 0 for k in KS}
    rr = []
    valid = 0
    for item in items:
        # a fixed size corpus has no gold chunk by construction, so score on
        # whether any returned chunk comes from the same document and page
        ranking = bm.search(item["question"], max(KS))
        target = (item["doc_id"], item["page"])
        by_id = {c.chunk_id: c for c in chunks}
        rank = None
        for i, (cid, _) in enumerate(ranking, start=1):
            c = by_id[cid]
            if c.doc_id == target[0] and abs(c.page - target[1]) <= 1:
                rank = i
                break
        valid += 1
        for k in KS:
            hits[k] += int(rank is not None and rank <= k)
        rr.append(1.0 / rank if rank else 0.0)
    metrics = {f"recall@{k}": round(hits[k] / valid, 4) for k in KS}
    metrics["mrr"] = round(float(np.mean(rr)), 4)
    metrics["chunks"] = len(chunks)
    print("fixed400 " + "  ".join(f"{k}={v}" for k, v in metrics.items()))
    return metrics


def answer_layer(hybrid, by_id, items, n=25):
    judged, refusals, accurate = [], 0, 0
    for item in items[:n]:
        out = cited.answer_question(item["question"], hybrid, k=4)
        refused = out["refused"]
        refusals += int(refused)
        hit = (not refused) and normalise(item["answer"]) in normalise(out["answer"])
        accurate += int(hit)
        judged.append({"qid": item["qid"], "refused": refused, "correct": hit,
                       "citations": out["citations"], "answer": out["answer"][:300]})
    return {"n": n, "refusals": refusals, "accuracy": round(accurate / n, 4), "detail": judged}


def refusal_test(hybrid, ood=OOD_QUESTIONS):
    refused = 0
    detail = []
    for q in ood:
        out = cited.answer_question(q, hybrid, k=4)
        refused += int(out["refused"])
        detail.append({"question": q, "refused": out["refused"], "gate": out["gate"],
                       "confidence": out["confidence"]})
    return {"n": len(ood), "refusal_rate": round(refused / len(ood), 4), "detail": detail}


def groundedness(hybrid, by_id, items, n=8):
    out_rows = []
    for item in items[:n]:
        out = cited.answer_question(item["question"], hybrid, k=4)
        if out["refused"] or not out["citations"]:
            continue
        gold = by_id[item["gold_chunk"]]
        audit = cited.audit_answer(out["answer"], gold.text)
        out_rows.append({"qid": item["qid"], "unsupported_rate": audit["unsupported_rate"],
                         "n_sentences": audit["n_sentences"]})
    rate = round(float(np.mean([r["unsupported_rate"] for r in out_rows])), 4) if out_rows else None
    return {"audited": len(out_rows), "mean_unsupported_rate": rate, "detail": out_rows}


def charts(payload):
    VIZ.mkdir(exist_ok=True)
    names = ["bm25", "dense", "hybrid"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.26
    for i, name in enumerate(names):
        vals = [payload["retrieval"][name][f"recall@{k}"] for k in KS]
        ax.bar([x + i * width for x in range(len(KS))], vals, width, label=name)
        for x, v in zip(range(len(KS)), vals):
            ax.text(x + i * width, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(KS)))
    ax.set_xticklabels([f"recall@{k}" for k in KS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall")
    ax.set_title("Retrieval quality by strategy")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(VIZ / "fig1_recall_by_strategy.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar([n for n in names], [payload["retrieval"][n]["mrr"] for n in names],
           color=["#868E96", "#1971C2", "#2F9E44"])
    for i, n in enumerate(names):
        ax.text(i, payload["retrieval"][n]["mrr"] + 0.01, f"{payload['retrieval'][n]['mrr']:.3f}",
                ha="center", fontsize=8)
    ax.set_ylabel("Mean reciprocal rank")
    ax.set_title("Rank quality: how high the gold passage lands")
    fig.tight_layout()
    fig.savefig(VIZ / "fig2_mrr_by_strategy.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    labels = ["answers correct", "refused in domain", "refused out of domain"]
    vals = [payload["answers"]["accuracy"], payload["answers"]["refusals"] / payload["answers"]["n"],
            payload["ood"]["refusal_rate"]]
    ax.bar(labels, vals, color=["#2F9E44", "#F08C00", "#1971C2"])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Answer layer behaviour")
    fig.tight_layout()
    fig.savefig(VIZ / "fig3_answer_behaviour.png")
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    items = json.loads((ROOT / "benchmark" / "questions.json").read_text())
    print(f"{len(items)} benchmark questions")

    chunks = cited.load_chunks()
    by_id = {c.chunk_id: c for c in chunks}
    hybrid = cited.HybridRetriever(chunks)

    payload = {"n_questions": len(items), "retrieval": {}, "per_item": {}}
    for name, r in (("bm25", hybrid.bm25), ("dense", hybrid.dense), ("hybrid", hybrid)):
        payload["retrieval"][name], payload["per_item"][name] = recall_mrr(r, items, name)

    payload["chunking_ablation"] = chunking_ablation(items[:30])
    payload["answers"] = answer_layer(hybrid, by_id, items)
    payload["ood"] = refusal_test(hybrid)
    payload["groundedness"] = groundedness(hybrid, by_id, items)
    print("answers:", {k: payload["answers"][k] for k in ("n", "refusals", "accuracy")})
    print("ood refusal rate:", payload["ood"]["refusal_rate"])
    print("groundedness unsupported rate:", payload["groundedness"]["mean_unsupported_rate"])

    charts(payload)
    (RESULTS / "eval_results.json").write_text(json.dumps(payload, indent=2))
    print("results written")


if __name__ == "__main__":
    main()
