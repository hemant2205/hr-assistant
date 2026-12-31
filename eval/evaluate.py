"""Score the assistant.   python eval/evaluate.py [dev|heldout|final] [--no-llm] [--show]"""
import argparse
import importlib
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def simple(text: str) -> str:
    """Lower case, no rupee sign or digit commas, single spaces."""
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("set", nargs="?", default="dev", choices=["dev", "heldout", "final"])
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--show", action="store_true", help="print the wrong answers")
    args = p.parse_args()
    if args.no_llm:
        os.environ["ASSISTANT_MODE"] = "rules"

    from assistant import answer, model
    from assistant.qa import load_handbook

    calls, failed, real_chat = [], [], model.chat

    def counted_chat(*a, **k):
        calls.append(1)
        try:
            return real_chat(*a, **k)
        except Exception as error:
            failed.append(str(error))
            raise

    model.chat = counted_chat
    handbook = load_handbook()
    questions = importlib.import_module(f"{args.set}_questions").QUESTIONS
    fact_ok = section_ok = refused_ok = wrong_refusal = covered = 0
    for question, section, patterns in questions:
        got = answer(question)
        number = re.match(r"[\dA-Z]+\.\d+", got["section"] or "")
        if section is None:
            good = got["section"] is None
            refused_ok += good
        else:
            covered += 1
            facts = [re.search(x, handbook).group(1).rstrip(",") for x in patterns]
            has_facts = all(re.search(rf"\b{re.escape(simple(f))}\b", simple(got["answer"])) for f in facts)
            right = bool(number) and number.group() == section
            fact_ok += has_facts
            section_ok += right
            wrong_refusal += got["section"] is None
            good = has_facts and right
        if args.show and not good:
            print(f"\nQ: {question}\n   want {section}; got {got['section']}: {got['answer']}")
    uncovered = len(questions) - covered
    print(f"\n{len(questions)} questions\nRight fact:            {fact_ok}/{covered}"
          f"\nRight section:         {section_ok}/{covered}\nNot covered, refused:  {refused_ok}/{uncovered}"
          f"\nCovered but refused:   {wrong_refusal}/{covered}"
          f"\nModel calls:           {len(calls)} made, {len(failed)} failed")
    if failed:
        print(f"WARNING: failed calls fell back to the no-model rules, so this is not a model score.\n{failed[0]}")


if __name__ == "__main__":
    main()
