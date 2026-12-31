"""Split the handbook into one chunk per numbered section, and a section into readable units.

Appendix A (superseded policies) is dropped here, so no later step can ever answer from it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HEADING = re.compile(r"^(#{2,3})\s+(.*)$")
NUMBERED = re.compile(r"^(\d+\.\d+)\s+(.+)$")


@dataclass(frozen=True)
class Section:
    number: str          # "4.2"
    title: str           # "Earned leave"
    chapter: str         # "Kinds of leave"
    text: str

    @property
    def label(self) -> str:
        return f"{self.number} {self.title}"


def split_sections(handbook: str) -> list[Section]:
    """One Section per '### N.M Title' heading. Chapter introductions and appendices are not indexed."""
    sections: list[Section] = []
    chapter, current, body = "", None, []

    def close() -> None:
        if current:
            sections.append(Section(current[0], current[1], chapter, "\n".join(body).strip()))

    for line in handbook.replace("\r\n", "\n").split("\n"):
        heading = HEADING.match(line)
        if not heading:
            body.append(line)
            continue
        close()
        current, body = None, []
        level, title = heading.groups()
        if level == "##":
            chapter = "" if title.startswith("Appendix") else re.sub(r"^\d+\.\s*", "", title)
        elif chapter:
            numbered = NUMBERED.match(title)
            if numbered:
                current = numbered.groups()
    close()
    return sections


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def split_units(text: str) -> list[str]:
    """Break a section into sentences, list items and table rows.

    A table row keeps its column names ("Grade: G2; Hotel limit per night: ₹3,500"), so it can be read alone.
    """
    units: list[str] = []
    header: list[str] | None = None
    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("|"):
            cells = _cells(line)
            if header is None:
                header = cells
            elif not all(set(c) <= set("-: ") for c in cells):
                units.append("; ".join(f"{h}: {c}" for h, c in zip(header, cells)))
            continue
        header = None
        if not line:
            continue
        item = re.match(r"^(?:-|\d+\.)\s+(.*)$", line)
        if item:
            units.append(item.group(1))
        else:
            units.extend(s for s in re.split(r"(?<=[.?!])\s+(?=[A-Z₹\"])", line) if s)
    return units
