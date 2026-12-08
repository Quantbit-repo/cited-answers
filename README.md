# Cited answers

A retrieval and evaluation layer for any document corpus: ask a question, get an answer that cites
the page it came from, and get an explicit refusal when the documents do not contain the answer.

Most retrieval augmented generation demos show an app and never measure retrieval. This one is built
the other way round: the benchmark came first and every change is scored against it.

## Measured results

Benchmark: **53 questions across 8 documents**, generated from sampled passages and kept only if the
answer actually appears in the passage it came from (`scripts/build_questions.py`). Corpus: 140 pages,
**940 page anchored chunks**.

### Retrieval quality, exact gold chunk

| Strategy | recall@1 | recall@5 | recall@10 | MRR | questions with no hit at all |
|---|---|---|---|---|---|
| BM25 keyword | **0.453** | **0.736** | 0.811 | **0.562** | 10 |
| Dense (nomic embeddings) | 0.302 | 0.566 | 0.717 | 0.420 | 15 |
| Hybrid (RRF fusion) | 0.396 | 0.717 | **0.868** | 0.548 | **7** |

### Retrieval quality, same document and page within one

A looser criterion that asks whether the right page was found, which is what a user actually needs
from a citation. Same 30 questions, BM25 only, so chunking is the only difference.

| Chunking | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| Sentence aware, 800 characters | 0.567 | **0.833** | **0.900** | 0.670 |
| Fixed size, 400 characters | 0.567 | 0.800 | 0.833 | 0.662 |
| Sentence aware plus hybrid retrieval | **0.633** | 0.833 | 0.900 | **0.718** |

### Answer layer

| Measure | Result |
|---|---|
| Answers containing the gold answer | **60%** of 25 questions |
| Refused in domain | 1 of 25 |
| Refused out of domain | **100%** of 20 unrelated questions |
| Sentences unsupported by the cited passage | **14.3%** across 7 audited answers |

## What the numbers actually say

**Keyword search beat embeddings at rank one.** BM25 recall at 1 is 0.453 against 0.302 for dense
retrieval. The corpus is technical papers where exact terms matter ("BM25", "RRF", "recall at 5"), and
a small general purpose embedding model does not represent those identifiers well. This is the finding
that would change what I build next: domain tuned embeddings or a reranker, not a bigger generator.

**Hybrid won where it matters most for users.** It has the best recall at 10 (0.868) and the fewest
complete misses (7 against 10 and 15), and on the page level criterion it has the best rank one result
(0.633 vs 0.567). Fusion gets you closer to the right passage even when it does not land on the exact
chunk. That is precisely the failure mode a citation interface forgives, because the neighbouring chunk
still routes the reader to the right page.

**Chunking is a smaller lever than it is usually sold as.** Moving from fixed 400 character chunks to
sentence aware 800 character chunks changed recall at 1 by nothing, and recall at 10 by about seven
points. Worth doing, not worth the emphasis it gets in most write ups.

**Refusal is reliable; answering is the weak layer.** No out of domain question produced an invented
answer, but 40% of in domain answers did not contain the gold string. Reading the misses, most were
paraphrase rather than error: the system answered correctly in different words, which the string match
scores as a miss. The 14.3% unsupported sentence rate is the more trustworthy quality signal because it
is judged sentence by sentence against the cited passage.

## Honest limitations

1. **The benchmark is machine generated and machine verified.** Items only survive if their answer
   appears in the source passage, which prevents nonsense labels, but it does not make them hand
   written. Treat the absolute numbers as comparable across strategies and not as an absolute standard.
2. **Answer scoring is string matching.** Paraphrased correct answers count as wrong, so 60% is a lower
   bound. The groundedness audit is the better signal.
3. **The judge is a local model.** Groundedness verdicts come from the same family of model being
   judged, which risks self favouring bias. An independent judge or a human audit is the fix.
4. **One embedding model, one corpus type.** Results are about technical PDFs and `nomic-embed-text`.
   A different domain may reverse the keyword versus embedding ordering.
5. **The similarity gate barely fires.** An out of domain question scored 0.499 against a 0.45 floor, so
   most refusals come from the prompt level instruction rather than the retrieval gate. The gate is a
   backstop, not the mechanism.

## How it works

```
PDF → page anchored sentences → 800 char chunks with overlap → dedupe
                                    ↓
        BM25 keyword  +  dense embeddings  →  reciprocal rank fusion  →  top k
                                    ↓
     answer with inline [doc p.PAGE] citations, or refuse with a literal token
                                    ↓
        groundedness audit: is each sentence supported by the passage it cites
```

## Layout

```
cited.py                  ingestion, chunking, retrievers, answering, audit
scripts/fetch_corpus.py   downloads the public demo corpus
scripts/build_questions.py generates and verifies the benchmark
scripts/run_eval.py       recall, MRR, ablation, answers, refusals, groundedness
scripts/acceptance.py     twelve checks, one or more per layer
app.py                    Streamlit interface with clickable citations
PROMPTS.md                every prompt with the reason it is written that way
index/                    chunks and embedding matrix
results/                  eval_results.json
visualizations/           recall by strategy, MRR, answer behaviour
```

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text
python scripts/fetch_corpus.py
python -c "import cited; cited.build_index()"
python scripts/build_questions.py
python scripts/run_eval.py
python scripts/acceptance.py
streamlit run app.py
```

Everything runs locally with no API cost. Any folder of text layer PDFs in `corpus/` works, which is the
point of the design: swap the corpus, rerun, and the benchmark still tells you whether retrieval holds.

## If I continued

1. Rerank the top 20 with a cross encoder and measure the gain in recall at 1.
2. Replace string match answer scoring with a rubric graded by an independent judge.
3. Add a multi hop question set, because single passage questions are the easy half of retrieval.
4. Measure latency and cost per answer, since a retrieval layer that is accurate and unusable is not
   shippable.
