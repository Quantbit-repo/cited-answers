"""Cited answers: retrieval and evaluation layers for any document corpus.

Design rule: retrieval is measured separately from generation, because an answer
that is wrong tells you nothing until you know which layer failed.

Corpus agnostic by construction. The demo corpus is a folder of public research
PDFs, but any folder of text layer PDFs will do.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
INDEX = ROOT / "index"
RESULTS = ROOT / "results"
OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen3.5:4b"

# chunking
CHUNK_CHARS = 800
CHUNK_OVERLAP = 160
MIN_CHUNK_CHARS = 120

# retrieval
TOP_K = 10
RRF_K = 60
REFUSE_COSINE = 0.45  # best dense similarity below this means "not in the documents"

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


# --------------------------------------------------------------------------- #
# Layer 1: ingestion and chunking
# --------------------------------------------------------------------------- #


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    text: str
    n_chars: int


def pdf_to_pages(path: Path) -> list[str]:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return pages


def clean_page(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # de-hyphenate line breaks
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_pages(pages: list[str], doc_id: str, chunk_chars=CHUNK_CHARS,
                overlap=CHUNK_OVERLAP) -> list[Chunk]:
    """Sentence aware chunking with overlap, anchored to page numbers.

    Sentences are packed until the character budget is reached, then the tail is
    carried into the next chunk. Page anchoring is what makes citations checkable.
    """
    chunks: list[Chunk] = []
    carry = ""
    for page_no, raw in enumerate(pages, start=1):
        text = clean_page(raw)
        if len(text) < 40:
            continue
        sentences = SENT_SPLIT.split(text)
        buf = carry
        for sent in sentences:
            if len(buf) + len(sent) + 1 <= chunk_chars:
                buf = f"{buf} {sent}".strip()
            else:
                if len(buf) >= MIN_CHUNK_CHARS:
                    chunks.append(Chunk(f"{doc_id}_p{page_no:03d}_c{len(chunks):04d}",
                                        doc_id, page_no, buf.strip(), len(buf.strip())))
                carry = buf[-overlap:] if len(buf) > overlap else buf
                buf = f"{carry} {sent}".strip()
        if len(buf) >= MIN_CHUNK_CHARS:
            chunks.append(Chunk(f"{doc_id}_p{page_no:03d}_c{len(chunks):04d}",
                                doc_id, page_no, buf.strip(), len(buf.strip())))
        carry = ""
    # de-duplicate on normalised text, keeping the first (earliest) occurrence
    seen, unique = set(), []
    for c in chunks:
        key = re.sub(r"\W+", "", c.text.lower())[:400]
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique


def build_index(chunk_chars=CHUNK_CHARS, overlap=CHUNK_OVERLAP, tag="primary") -> list[Chunk]:
    pdfs = sorted(CORPUS.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {CORPUS}. Run scripts/fetch_corpus.py first.")
    all_chunks: list[Chunk] = []
    for pdf in pdfs:
        doc_id = pdf.stem.split("_")[0][:40]
        pages = pdf_to_pages(pdf)
        chunks = chunk_pages(pages, doc_id, chunk_chars, overlap)
        all_chunks.extend(chunks)
        print(f"  {pdf.name[:44]:46} pages={len(pages):3d} chunks={len(chunks):4d}")
    INDEX.mkdir(exist_ok=True)
    payload = [c.__dict__ for c in all_chunks]
    (INDEX / f"chunks_{tag}.json").write_text(json.dumps(payload))
    print(f"{tag} index: {len(all_chunks)} chunks from {len(pdfs)} documents")
    return all_chunks


def load_chunks(tag="primary") -> list[Chunk]:
    data = json.loads((INDEX / f"chunks_{tag}.json").read_text())
    return [Chunk(**d) for d in data]


# --------------------------------------------------------------------------- #
# Layer 2: retrieval (BM25, dense, hybrid fusion)
# --------------------------------------------------------------------------- #

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25Retriever:
    """Keyword retrieval. Strong on exact terms, blind to paraphrase."""

    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k=TOP_K):
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i].chunk_id, float(scores[i])) for i in order]


def ollama_embed(texts: list[str], model=EMBED_MODEL, batch=32) -> np.ndarray:
    import requests
    out = []
    for i in range(0, len(texts), batch):
        r = requests.post(f"{OLLAMA}/api/embed",
                          json={"model": model, "input": texts[i:i + batch]}, timeout=180)
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
    arr = np.asarray(out, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


class DenseRetriever:
    """Semantic retrieval. Strong on paraphrase, weak on rare identifiers."""

    def __init__(self, chunks: list[Chunk], tag="primary"):
        self.chunks = chunks
        cache = INDEX / f"embeddings_{tag}.npy"
        if cache.exists():
            self.matrix = np.load(cache)
        else:
            t0 = time.time()
            self.matrix = ollama_embed([c.text for c in chunks])
            np.save(cache, self.matrix)
            print(f"embedded {len(chunks)} chunks in {time.time() - t0:.0f}s")
        self.ids = [c.chunk_id for c in chunks]

    def search(self, query: str, k=TOP_K):
        q = ollama_embed([query])[0]
        sims = self.matrix @ q
        order = np.argsort(sims)[::-1][:k]
        return [(self.ids[i], float(sims[i])) for i in order]


def rrf_fuse(rankings: list[list[tuple[str, float]]], k=RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: combine lists by rank, ignoring score scales."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    """BM25 plus dense, fused with RRF, optionally reranked by the local LLM."""

    def __init__(self, chunks: list[Chunk], tag="primary"):
        self.by_id = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, tag)

    def search(self, query: str, k=TOP_K, pool=30):
        bm = self.bm25.search(query, pool)
        dn = self.dense.search(query, pool)
        fused = rrf_fuse([bm, dn])[:k]
        return [(cid, score) for cid, score in fused]

    def dense_confidence(self, query: str) -> float:
        return self.dense.search(query, 1)[0][1]


# --------------------------------------------------------------------------- #
# Layer 4: grounded answering with citation and refusal
# --------------------------------------------------------------------------- #

REFUSAL = "NOT_IN_DOCUMENTS"

ANSWER_PROMPT = """You answer strictly from the numbered passages below.

Rules:
1. Use only information present in the passages.
2. Cite the passage you used as [doc p.PAGE] after the sentence it supports.
3. If the passages do not contain the answer, reply with exactly {refusal} and nothing else.
4. Never guess, and never add facts from outside the passages.

Passages:
{context}

Question: {question}

Answer:""".format(refusal=REFUSAL, context="{context}", question="{question}")


def ollama_generate(prompt: str, model=LLM_MODEL, temperature=0.0) -> str:
    import requests
    r = requests.post(f"{OLLAMA}/api/generate",
                      json={"model": model, "prompt": prompt, "stream": False, "think": False,
                            "options": {"temperature": temperature, "num_predict": 320}},
                      timeout=300)
    r.raise_for_status()
    return r.json().get("response", "").strip()


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i+1}] {c.doc_id} p.{c.page}\n{c.text}"
                       for i, c in enumerate(chunks))


def answer_question(question: str, retriever: HybridRetriever, k=4) -> dict:
    """Retrieve, then answer with citations, and refuse when retrieval is weak.

    Two independent refusal gates: a dense similarity floor catches questions the
    corpus simply does not cover, and the prompt level refusal catches questions
    that retrieve plausible text but are not answered by it.
    """
    hits = retriever.search(question, k)
    conf = retriever.dense_confidence(question)
    chunks = [retriever.by_id[cid] for cid, _ in hits]
    if conf < REFUSE_COSINE:
        return {"question": question, "answer": REFUSAL, "refused": True,
                "gate": "low_similarity", "confidence": round(conf, 3),
                "citations": [], "chunks": [c.chunk_id for c in chunks]}
    prompt = ANSWER_PROMPT.format(context=format_context(chunks), question=question)
    raw = ollama_generate(prompt)
    refused = REFUSAL in raw.upper() or len(raw) < 15
    cites = re.findall(r"\[([^\]]+?)\s+p\.?(\d+)\]", raw)
    return {"question": question, "answer": raw, "refused": refused,
            "gate": "model_refusal" if refused else None,
            "confidence": round(conf, 3),
            "citations": [f"{d} p.{p}" for d, p in cites],
            "chunks": [c.chunk_id for c in chunks]}


# --------------------------------------------------------------------------- #
# Layer 5: groundedness audit
# --------------------------------------------------------------------------- #

AUDIT_PROMPT = """Passage:
{passage}

Sentence from an answer:
{sentence}

Is the sentence fully supported by the passage alone? Reply with one word only:
SUPPORTED, PARTIAL, or UNSUPPORTED."""


def audit_answer(answer: str, passage: str) -> dict:
    sentences = [s.strip() for s in SENT_SPLIT.split(answer) if len(s.strip()) > 20]
    labels = []
    for sent in sentences:
        verdict = ollama_generate(AUDIT_PROMPT.format(passage=passage[:2500], sentence=sent))
        verdict = verdict.upper()
        label = ("SUPPORTED" if "SUPPORTED" in verdict and "UNSUPPORTED" not in verdict
                 else "UNSUPPORTED" if "UNSUPPORTED" in verdict
                 else "PARTIAL" if "PARTIAL" in verdict else "UNKNOWN")
        labels.append({"sentence": sent, "label": label})
    unsupported = sum(1 for l in labels if l["label"] == "UNSUPPORTED")
    return {"n_sentences": len(labels), "unsupported": unsupported,
            "unsupported_rate": round(unsupported / len(labels), 3) if labels else 0.0,
            "labels": labels}
