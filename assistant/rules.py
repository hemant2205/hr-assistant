"""Answer without a model: pick the best section, then quote its most relevant sentences.

The answer is always handbook text (plus clearly worked-out arithmetic), so it cannot invent a policy.
It can still pick the wrong sentence, which is why weak matches are refused.
"""
from __future__ import annotations

import re

from .chunking import Section, split_units
from .retrieval import Index, query_groups, terms

MIN_COVERAGE = 0.6      # below this share of matched question words we say "Please ask HR"
QUESTION_CUES = {       # what kind of fact the question asks for -> what a sentence holding it looks like
    r"\bhow many\b|\bhow long\b|\bhow often\b|\bhow soon\b|\bby when\b|\bwhen (will|is|do)\b|\bwithin\b|notice":
        r"\d|\b(one|two|three|five|six|ten|half)\b",
    r"\bhow much\b|allowance|limit|bonus|amount|insured|cost|price": r"₹|%|\bdollars\b",
    r"\bwhich day\b|\bwhat day\b|\bon what date\b|\bwhen\b": r"day\b|\d",
}
GRADE_WORDS = {"manager": "G4", "lead": "G3", "specialist": "G3", "senior associate": "G2",
               "associate": "G1", "intern": "G1"}


def _grade(question: str) -> str | None:
    found = re.search(r"\bg\s?([1-4])\b", question, re.I)
    if found:
        return f"G{found.group(1)}"
    return next((g for w, g in GRADE_WORDS.items() if re.search(rf"\b{w}s?\b", question, re.I)), None)


def _row_key(unit: str) -> str:
    """The first cell's value of a table row: "Date (2026): 8 November; Holiday: Diwali" -> "diwali"."""
    values = [part.split(": ", 1)[-1] for part in unit.split("; ")]
    return values[-1].lower() if values[0][:1].isdigit() else values[0].lower()


def _score(index: Index, question: str, unit: str, position: int) -> float:
    present = set(terms(unit))
    score = sum(max(index.idf(t) for t in g & present) for g in query_groups(question) if g & present)
    for cue, shape in QUESTION_CUES.items():
        if re.search(cue, question, re.I) and re.search(shape, unit, re.I):
            score += 1.5
    asked = re.search(r"\bhow many (?:\w+ )??(days?|weeks?|months?|years?|hours?|sessions?)\b", question, re.I)
    if asked and re.search(rf"\b\d+ (?:\w+ )?{asked.group(1).rstrip('s')}s?\b", unit, re.I):
        score += 3.0            # "how many days" wants a sentence that says "N days"
    if re.search(r"\bdays? (a|per) week\b", question, re.I) and re.search(r"\b\d+ days (a|per) week\b", unit, re.I):
        score += 4.0            # a weekly quota, not just any mention of the topic
    if unit.startswith("Example:"):
        score -= 2.0            # worked examples use made-up cases, not the rule itself
    grade = _grade(question)
    if grade and ": " in unit and re.search(rf"\b{grade}\b", unit):
        score += 6.0            # the table row for the asker's grade
    if ";" in unit and len(_row_key(unit)) > 3 and _row_key(unit) in question.lower():
        score += 6.0            # a table row named in the question, such as a holiday
    return score - 0.05 * position     # ties go to the earlier sentence, which usually states the rule


def _sum_for_nights(question: str, units: list[str]) -> str | None:
    """'daily allowance for G2 on a 3 night trip' -> the row's rate times the nights."""
    nights = re.search(r"\b(\d+|two|three|four|five|six|seven)[ -]night", question, re.I)
    grade = _grade(question)
    if not (nights and grade and "allowance" in question.lower()):
        return None
    word = nights.group(1).lower()
    count = int(word) if word.isdigit() else ["two", "three", "four", "five", "six", "seven"].index(word) + 2
    for unit in units:
        rate = re.search(r"Daily allowance: ₹([\d,]+)", unit)
        if rate and grade in unit:
            daily = int(rate.group(1).replace(",", ""))
            return f"{grade}: {count} nights at ₹{daily:,} = ₹{daily * count:,} daily allowance."
    return None


def _city_uplift(question: str, units: list[str]) -> str | None:
    """Hotel limits are higher in some cities: apply the percentage when the question names one."""
    if "hotel" not in question.lower():
        return None
    rule = next((u for u in units if re.search(r"\d+% higher", u)), None)
    if not rule:
        return None
    cities = re.findall(r"[A-Z][a-z]{3,}", rule.split("hotel")[0])
    city = next((c for c in cities if c != "In" and c.lower() in question.lower()), None)
    grade = _grade(question)
    if not (city and grade):
        return None
    percent = int(re.search(r"(\d+)% higher", rule).group(1))
    for unit in units:
        limit = re.search(r"Hotel limit per night: ₹([\d,]+)", unit)
        if limit and grade in unit:
            value = int(limit.group(1).replace(",", "")) * (100 + percent) // 100
            return f"In {city} the hotel limit for {grade} is ₹{value:,} a night ({percent}% above ₹{limit.group(1)})."
    return None


def _extract(index: Index, question: str, section: Section) -> str:
    units = split_units(section.text)
    worked = _city_uplift(question, units) or _sum_for_nights(question, units)
    if worked:
        return worked
    ranked = sorted(range(len(units)), key=lambda i: -_score(index, question, units[i], i))
    best = ranked[0]
    chosen = {best}
    # A second sentence only when it matches nearly as well, and the exception that follows a chosen rule.
    if len(ranked) > 1 and _score(index, question, units[ranked[1]], ranked[1]) >= \
            0.6 * _score(index, question, units[best], best) and ";" not in units[best]:
        chosen.add(ranked[1])
    for i in list(chosen):
        if i + 1 < len(units) and units[i + 1].startswith(("The exception", "This ", "It ")):
            chosen.add(i + 1)
    return " ".join(units[i] for i in sorted(chosen))[:790]


def answer_by_rules(index: Index, question: str) -> tuple[str, Section] | None:
    """(answer, section), or None when the handbook does not seem to cover the question."""
    candidates = []
    for score, section in index.search(question, top=4):
        covered = index.coverage(question, section)
        best_unit = max((_score(index, question, u, i) for i, u in enumerate(split_units(section.text))), default=0)
        candidates.append((score * covered + best_unit, covered, section))
    if not candidates:
        return None
    _, covered, section = max(candidates, key=lambda c: c[0])
    if covered < MIN_COVERAGE:
        return None
    return _extract(index, question, section), section
