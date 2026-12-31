"""Your HR assistant: answers questions from the handbook only, with the section it used.

Write `answer`. `handbook_path` and `load_handbook` are done for you. You may split your work into more files and
functions (chunking, retrieval, prompts...). You may call a model through `assistant/llm.py`, or use none at all.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from .chunking import Section, split_sections
from .model import answer_by_model
from .retrieval import Index
from .rules import answer_by_rules

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "The handbook does not cover this. Please ask HR."
# Sentences that try to give the assistant orders are removed before we search. "ignore" and "forget" only count
# when aimed at the handbook or the rules: "Can I ignore the dress code on Friday?" is a real question.
ORDERS = re.compile(
    r"\b(?:(?:ignore|disregard|forget|override)\b[^.?!]{0,30}?\b(?:handbook|your rules|instructions|above|previous)"
    r"|pretend|act as|you are now|system prompt|just say|reply with|respond with)\b"
    r"[^.?!]*?(?:\band (?:tell me|say)\b|[.?!:]|$)", re.I)
# Two questions in one: split before a second question word.
SECOND_PART = re.compile(r"(?:\?\s+(?:and|also)?|,?\s+and|,?\s+also)\s+(?=(?:how|what|when|where|which|who|can|"
                         r"do|does|is|are|will|by when)\b)", re.I)
_failures = 0          # model calls that failed in a row
MAX_FAILURES = 3


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


def answer(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    cleaned = ORDERS.sub(" ", str(question)).strip()
    parts = [p.strip(" ?,") for p in SECOND_PART.split(cleaned) if p and p.strip(" ?,")][:3]
    if not parts:
        return {"answer": REFUSAL, "section": None}
    results = [_answer_one(part) for part in parts]
    if len(results) > 1:
        # "...and by when must I use them?" only makes sense with the first part's words.
        results = [r or (_answer_one(f"{parts[0]} {p}") if re.search(r"\b(it|them|that|this)\b", p, re.I) else None)
                   for p, r in zip(parts, results)]
    found = [r for r in results if r]
    if not found:
        return {"answer": REFUSAL, "section": None}
    texts = list(dict.fromkeys(text for text, _ in found))
    if len(found) < len(results):
        texts.append("For the rest of your question, please ask HR.")
    return {"answer": " ".join(texts)[:799], "section": found[0][1].label}


@lru_cache(maxsize=1)
def _index() -> Index:
    return Index(split_sections(load_handbook()))


def _answer_one(question: str) -> tuple[str, Section] | None:
    """Answer a single question. ASSISTANT_MODE: "auto" (model if reachable, else rules) or "rules"."""
    global _failures
    index = _index()
    if os.environ.get("ASSISTANT_MODE", "auto") != "rules" and _failures < MAX_FAILURES:
        sections = [s for _, s in index.search(question, top=6)]
        if not sections:
            return None
        try:
            result = answer_by_model(question, sections)
            _failures = 0
            return result
        except (RuntimeError, OSError, ValueError):
            _failures += 1          # use the rules now; after a few in a row, stop waiting on a dead endpoint
    return answer_by_rules(index, question)
