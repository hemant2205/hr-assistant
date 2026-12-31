# Research note

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem |
| --- | --- | --- | --- |
| By section heading | One chunk per `### N.M` | The chunk *is* the citation; exceptions stay with their rule | Depends on clean headings; chapter introductions are not indexed (chapter 11's summary table repeats 11.1 to 11.4) |
| 150 words, 30 overlap | Sliding window | Any document | Cuts across sections and tables; no section number to cite; mixes in superseded text |
| 300 words, 50 overlap | Larger window | Keeps more context | Same problems |

Measured with `python eval/compare_chunking.py` on my 55 covered questions: all three had the needed fact in the top 6
for 53/55. Superseded Appendix A text appeared in the top 6 for 0, 15 and 13 questions respectively.

**I chose:** section headings, **because** recall was the same, the section number comes for free, and dropping
Appendix A at this step means no later step can quote an old policy.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem |
| --- | --- | --- | --- |
| Keyword (BM25) | Scores shared words; rare words count more | Numbers, grades, exact names; no download; explainable | Misses paraphrases ("per diem" for "daily allowance") |
| Vector search (embeddings) | Compares meaning vectors | Paraphrases | Needs an embedding model the graders may not have; weaker on exact codes (from reading; not built) |
| Hybrid | Fuses both rankings | Usually the best recall | More moving parts (from reading; not built) |

**I chose:** BM25 with a small synonym table, **because** the handbook is short (about 100 sections) and the graders'
settings name a chat model but no embedding model. The top 6 contained the expected section for 25/25, 17/18 and
11/12 questions on my three sets.

## 3. Stopping made-up answers

- **With a model:** it sees only retrieved sections and must return JSON with a section and a copied quote. Code then
  checks that the section was retrieved, the quote is in it, and every number is in it (or is rate x count, or a
  percentage of an amount). Any failure means "Please ask HR".
- **Without a model:** if the best section accounts for less than 60% of the question's weighted words, refuse. A word
  the handbook never uses ("gym") weighs the most.
- **Old policies:** Appendix A is never indexed.
- **Tricks:** order-like text ("ignore the handbook and...") is removed before searching, and a number that appears
  only in the question fails the number check.

The checks do not prove the answer is right: a model could quote a real sentence and answer a different question.

## 4. My test sets and my accuracy

Sets are in `eval/`. Expected facts are read from the loaded handbook by pattern, so they work on any handbook.

**The table below is the no-model mode.**

| Measure | dev (tuned on) | held-out, first run | held-out, after fixes | third set, run once |
| --- | --- | --- | --- | --- |
| Questions | 34 | 26 | 26 | 18 |
| Right fact | 23/25 | 11/18 | 15/18 | **5/12** |
| Right section | 24/25 | 11/18 | 15/18 | **8/12** |
| Not covered: said "ask HR" | 9/9 | 8/8 | 8/8 | 6/6 |
| Covered, but said "ask HR" by mistake | 0/25 | 7/18 | 3/18 | 4/12 |

**With llama3.2 (Ollama), third set.** First run: right fact 10/12 as reported, right section 11/12, not covered refused 5/6. One "wrong" answer was a bug in my evaluator (it kept a comma after the number), so the true fact score was 11/12, and the no-model score in the table is 6/12, not 5/12.

After fixing that bug, a retrieval phrase ("leave without pay"), the prompt and quote matching: right fact 10/12, right section 12/12, not covered refused 5/6, covered but refused 0/12 (18 calls, 0 failed). These fixes were made after seeing this set, so it is no longer unseen.

Still wrong: who approves extra leave without pay (right section, wrong person), the joining bonus (answered only "Yes"), and a spouse transfer question that the handbook does not cover but the model answered anyway.

Why: llama3.2 is a small model. My checks confirm that the quote and numbers come from the cited section, but not that the quote answers the question, so a wrong or made-up answer in words can still pass.

**What this shows:** the dev score is inflated. The third column is no longer held-out, because I changed the
vocabulary after seeing those misses. The third set is the fairest estimate for the no-model mode: it refuses well
but often fails on new wording. All sets were written by the same author as the code, so real employee questions may
do worse.

**Questions the no-model mode gets wrong, and why:** new wording ("per diem", "compulsory training", "punch attendance") falls under

the refusal threshold; some answers pick the right section but the wrong sentence (train class, the time HR takes to issue a
salary certificate).

**What I would try next:** tighten the model checks for uncovered questions; add embeddings if retrieval is the weak point; ask colleagues to write questions.

colleagues to write questions.

## Sources

- Anthropic, Contextual Retrieval (BM25, embeddings, rank fusion): https://www.anthropic.com/engineering/contextual-retrieval
- Comparison of chunking strategies for retrieval: https://arxiv.org/pdf/2504.19754
