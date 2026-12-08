# Prompts

Every prompt in the system, with the reason it is written that way. Keeping them
in one file makes the behaviour auditable instead of buried in code.

## 1. Answering (`ANSWER_PROMPT`)

```
You answer strictly from the numbered passages below.

Rules:
1. Use only information present in the passages.
2. Cite the passage you used as [doc p.PAGE] after the sentence it supports.
3. If the passages do not contain the answer, reply with exactly NOT_IN_DOCUMENTS
   and nothing else.
4. Never guess, and never add facts from outside the passages.

Passages:
{context}

Question: {question}

Answer:
```

**Why a refusal token instead of asking the model to be careful.** "Do not
hallucinate" is not checkable. A literal token is: if the string appears, the
system refused, and that is a boolean the evaluation can count. The instruction
"and nothing else" stops the model from refusing and then guessing anyway, which
is the common failure.

**Why citations are requested per sentence.** A citation at the end of a long
answer proves nothing about the sentence that actually contains the wrong claim.
Asking for the citation inline keeps the claim adjacent to its evidence, and the
audit step can then check one sentence against one passage.

**Why the passages are numbered and page labelled.** The label `[doc p.PAGE]` is
what makes the citation checkable by a person: they can open page 12 of a
specific PDF and read the sentence themselves.

## 2. Groundedness audit (`AUDIT_PROMPT`)

```
Passage:
{passage}

Sentence from an answer:
{sentence}

Is the sentence fully supported by the passage alone? Reply with one word only:
SUPPORTED, PARTIAL, or UNSUPPORTED.
```

**Why the passage comes first.** Models anchor on the last thing they read. With
the passage first and the sentence second, the judgement is about whether the
evidence supports the claim, not whether the claim sounds reasonable in isolation.

**Why three labels rather than yes or no.** PARTIAL is where most real
hallucinations live: the sentence adds a number, a scope word or a causal link
that the passage does not state. Forcing binary pushes those into SUPPORTED and
hides the thing worth measuring.

**Why this is not self grading.** The auditor sees only one passage and one
sentence, never the question or the full answer, so it cannot reward an answer
that merely looks coherent.

## 3. Benchmark item generation (`GENERATE`)

```
You are writing a retrieval benchmark item.

Read the passage and write ONE specific question that can be answered only from
this passage. Then give its answer as a short phrase, not a sentence.

Do not ask about citation numbers, references, author names or page layout.

Reply with JSON only, exactly in this shape:
{"question": "...", "answer": "..."}

Passage:
{passage}
```

**Why the exclusions are explicit.** Without them the generator produces
questions about reference lists and figure captions, which are trivially
retrievable and inflate recall. Those items measure nothing.

**Why the answer must be a short phrase.** It makes automatic verification
possible: the answer string has to appear in the source passage, so an item whose
answer is not in its own passage is discarded before it reaches the benchmark.

**Why generation is not the benchmark.** A generated question is a candidate. It
only becomes a labelled item after the answer check passes, and the benchmark is
documented as machine generated and machine verified, with human spot checks,
rather than described as hand labelled when it is not.
