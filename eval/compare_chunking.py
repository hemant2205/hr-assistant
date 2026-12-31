"""How often do the top 6 chunks contain the needed fact?  python eval/compare_chunking.py"""
import importlib
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from assistant.chunking import Section, split_sections
from assistant.qa import load_handbook
from assistant.retrieval import Index


def fixed_size(handbook: str, size: int, overlap: int) -> list[Section]:
    tokens = re.findall(r"\S+\s*", handbook)
    return [Section(str(i), "", "", "".join(tokens[i:i + size])) for i in range(0, len(tokens), size - overlap)]


def main() -> None:
    handbook = load_handbook()
    methods = {"by section heading": split_sections(handbook),
               "150 words, 30 overlap": fixed_size(handbook, 150, 30),
               "300 words, 50 overlap": fixed_size(handbook, 300, 50)}
    questions = [item for name in ("dev", "heldout", "final")
                 for item in importlib.import_module(f"{name}_questions").QUESTIONS if item[1]]
    for name, chunks in methods.items():
        index, found, stale = Index(chunks), 0, 0
        for question, _, patterns in questions:
            top = [s.text for _, s in index.search(question, top=6)]
            found += all(any(re.search(p, text) for text in top) for p in patterns)
            stale += any("superseded" in text.lower() and "## Appendix A" in text or "### A." in text for text in top)
        print(f"{name:24} fact in top 6: {found}/{len(questions)}   superseded text in top 6: {stale}")


if __name__ == "__main__":
    main()
