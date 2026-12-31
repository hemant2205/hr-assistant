"""Keyword retrieval (BM25) over sections, with a small table of everyday words -> handbook words."""
from __future__ import annotations

import math
import re
from collections import Counter

from .chunking import Section

STOPWORDS = set("""a about after all also am an and any are as at be been before being but by can could company day days
did do does doing for from get gets getting give given gives got had has have having how i if in into is it its long
many may me much my need no not of off on one or our out over please say shall she should so some take tell
than that the their them then there these they this those time to under up us use want was we were what when where
which while who whom will with within without would you your allowed rule rules policy work working works year
yearly month monthly week weekly pay paid pays new make entitled receive limit number amount everyone every per
employee employees staff handbook money kind much soon often big we are annual annually max maximum min minimum go
date credited put must still also away side budget couple two three four five six seven ten he she his her them""".split())

# Everyday words and abbreviations, mapped to the words the handbook uses. This is about HR English in general:
# no values from any particular handbook belong here.
SYNONYMS = {
    "el": "earned leave", "cl": "casual leave", "sl": "sick leave", "lwp": "leave without pay",
    "wfh": "work from home", "remote": "from home", "remotely": "from home", "f&f": "full final settlement",
    "fnf": "full final settlement", "pf": "provident fund", "ctc": "cost company",
    "vacation": "earned leave", "annually": "year", "annual": "year", "ill": "sick", "unwell": "sick",
    "quit": "resign notice", "resign": "resignation notice", "resigning": "resignation notice",
    "leaving": "leaving last", "broadband": "internet", "wifi": "internet", "bill": "receipt",
    "claim": "claim submit", "reimburse": "claim expense", "reimbursement": "claim expense",
    "dinner": "meal", "lunch": "meal", "stolen": "stolen lost",
    "small": "smaller", "comp": "compensatory", "scooter": "two wheeler", "bike": "two wheeler",
    "broke": "damaged", "broken": "damaged", "careless": "carelessness", "friend": "someone refer", "referring": "refer referral", "vendor": "vendor client", "present": "gift",
    "wedding": "marriage", "married": "marriage", "father": "parents paternity", "mother": "parents maternity",
    "pregnant": "maternity pregnancy", "died": "dies bereavement", "death": "dies bereavement",
    "passed": "dies bereavement", "funeral": "bereavement", "phone": "mobile phone", "cab": "cab taxi",
    "flight": "flights", "fly": "flights", "train": "trains", "holiday": "holiday holidays",
    "carry": "carry forward", "encash": "encashed paid out", "wear": "dress", "clothes": "dress",
    "jeans": "jeans dress", "counsellor": "counselling", "therapist": "counselling",
    "doctor": "medical certificate", "course": "courses learning", "certification": "certification exam",
}


def stem(word: str) -> str:
    """A deliberately tiny stemmer: enough to match plurals and -ing/-ed forms."""
    for suffix, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: -len(suffix)] + replacement
            break
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:&[a-z]+)?|\d+", text.lower().replace("-", " "))


def terms(text: str) -> list[str]:
    """The content words of a text, stemmed."""
    return [stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 1]


PHRASES = {"leave without pay": "leave lwp", "in one go": "at a stretch", "in a row": "in a row at a stretch"}

def query_groups(question: str) -> list[set[str]]:
    """One group per content word of the question: the word itself and its handbook synonyms."""
    for phrase, replacement in PHRASES.items():
        question = re.sub(rf"\b{phrase}\b", replacement, question, flags=re.I)
    groups = []
    for word in words(question):
        synonyms = SYNONYMS.get(word, "")
        if word in STOPWORDS and not synonyms:
            continue
        group = set(terms(f"{word} {synonyms}"))
        if group:
            groups.append(group)
    return groups


class Index:
    """BM25 over sections. The title is counted three times: headings are strong clues in a handbook."""

    K1, B = 1.5, 0.75

    def __init__(self, sections: list[Section]):
        self.sections = sections
        self.counts = [Counter(terms(f"{(s.title + ' ') * 3}{s.chapter} {s.text}")) for s in sections]
        self.average = sum(sum(c.values()) for c in self.counts) / max(len(sections), 1)
        self.document_frequency = Counter(t for c in self.counts for t in c)

    def idf(self, term: str) -> float:
        n, df = len(self.sections), self.document_frequency[term]
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, question: str, top: int = 5) -> list[tuple[float, Section]]:
        query = set().union(*query_groups(question), set())
        results = []
        for counts, section in zip(self.counts, self.sections):
            length = self.K1 * (1 - self.B + self.B * sum(counts.values()) / self.average)
            score = sum(self.idf(t) * counts[t] * (self.K1 + 1) / (counts[t] + length) for t in query if counts[t])
            if score:
                results.append((score, section))
        results.sort(key=lambda r: -r[0])
        return results[:top]

    def coverage(self, question: str, section: Section) -> float:
        """Share of the question's words (rarer words weigh more) that the section accounts for, 0 to 1.

        A word the handbook never uses ("gym") gets the highest weight, which is what triggers "Please ask HR".
        """
        counts = self.counts[self.sections.index(section)]
        total = found = 0.0
        for group in query_groups(question):
            hits = [t for t in group if counts[t]]
            weight = self.idf(max(hits, key=self.idf)) if hits else max(self.idf(t) for t in group)
            total += weight
            found += weight if hits else 0.0
        return found / total if total else 0.0
