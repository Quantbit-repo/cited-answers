"""Fetch the demo corpus.

The pipeline works on any folder of text layer PDFs. This script pulls a small
public set of retrieval and language model papers so the demo is reproducible
without shipping copyrighted documents in the repo.
"""

import re
import subprocess
import sys
from pathlib import Path

CORPUS = Path(__file__).resolve().parents[1] / "corpus"
CORPUS.mkdir(exist_ok=True)

# ArXiv was the only publisher whose PDF endpoints were reachable without a
# consent wall or a login at build time, so the demo corpus is research papers.
PAPERS = [
    ("2005.11401", "rag_lewis_2020"),
    ("2307.03172", "lost_in_the_middle_2023"),
    ("2212.10496", "hyde_zero_shot_dense_2022"),
    ("2004.12832", "colbert_late_interaction_2020"),
    ("2104.08663", "beir_benchmark_2021"),
    ("2312.10997", "rag_survey_2023"),
    ("2402.13498", "afrispeech_accents_2024"),
    ("1706.03762", "attention_is_all_you_need_2017"),
]


def fetch(arxiv_id, slug):
    dest = CORPUS / f"{arxiv_id}_{slug}.pdf"
    if dest.exists() and dest.stat().st_size > 50_000:
        return f"cached {dest.name}"
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    out = subprocess.run(["curl", "-sL", "-m", "60", "-o", str(dest), url],
                         capture_output=True)
    if out.returncode != 0 or not dest.exists():
        return f"FAILED download {arxiv_id}"
    head = dest.open("rb").read(4)
    if head != b"%PDF":
        dest.unlink(missing_ok=True)
        return f"FAILED not a pdf {arxiv_id}"
    return f"ok {dest.name} ({dest.stat().st_size // 1024} KB)"


if __name__ == "__main__":
    ok = 0
    for aid, slug in PAPERS:
        msg = fetch(aid, slug)
        print(" ", msg)
        ok += msg.startswith(("ok", "cached"))
    print(f"{ok}/{len(PAPERS)} documents available in {CORPUS}")
    if ok < 5:
        sys.exit("Not enough documents to build a meaningful index.")
