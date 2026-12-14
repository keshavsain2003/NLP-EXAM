# Documentation of AI Usage

The examination allows generative AI if its use is documented. This document explains how I used an AI assistant
in my project, which parts it helped with, and how I checked and corrected its output. I am responsible for the
design, the decisions and the correctness of everything I submit.

## 1. My role and how I worked

I defined the problem, chose the domain and made the design decisions. The idea comes from my own situation as
an international student and from our group project (an international-office chatbot): while collecting data I
noticed that even SRH's own FAQ gives outdated rules (120 working days, €11,208 blocked account), and I wanted a
system that does not just repeat such figures but investigates and explains them.

I used an AI assistant (Claude, Anthropic) as a programming and writing assistant. I worked through the exam one
part at a time (A → G). For each part I:

1. decided what the component should do and which course methods it should build on (BM25, MiniLM, hybrid
   retrieval, BERT fine-tuning, Qwen, ChromaDB, spaCy);
2. asked the assistant for a code draft and for the alternatives and limitations of each option;
3. ran the code on my own MacBook, inspected the outputs and the numbers;
4. asked for corrections when something was wrong, or changed the plan when a measurement contradicted it;
5. committed the result to GitHub (the commit history shows the order of the work, 13–14 Dec 2026).

## 2. Tools

| Tool | Used for |
|---|---|
| Claude (Anthropic), assistant with code execution and access to my project folder | code drafts, debugging help, test runs, documentation drafts, explanations of design options |
| VS Code, Python 3.11, Jupyter, Streamlit | running and inspecting everything on my machine |
| Git / GitHub | version control and submission |

## 3. Significant prompts (summarised)

- "Read the examination document and the submission instructions and give me an overview of what I need to do, before building anything."
- "Read my lecture notebooks: the project should build on what we learned in class."
- "Help me connect this exam with my group project; I want a domain where real contradictions exist."
- For each part: "Draft this component; explain why, what the alternatives are, and what its limitations are."
- "Run the evaluation and tell me honestly where my system fails."
- "Expand the dataset with more topics international students ask about (housing, registration, visa, insurance, fees)."

## 4. What I checked, found and changed

| Area | What I checked | What I found / changed |
|---|---|---|
| Data collection | Ran the scraper; read the downloaded texts | 6 of 25 pages failed (blocked or JavaScript). I saved the two official pages manually as PDF. I noticed the Federal Foreign Office page states no amount, and made "missing information" part of the output |
| Ingestion | Inspected the extracted facts | Found wrong links (SRH's €4,500 fee marked as insurance; "students who do **not** come from the EU" read as EU) → fixed and re-checked |
| BM25 | Compared my from-scratch BM25 with `rank_bm25` | Identical scores; I chose the Lucene IDF because classic IDF becomes negative for common words |
| Retrieval demo | Ran the real MiniLM model | The first example did not show the claimed effect → replaced with examples that do; fixed a routing bug |
| Fine-tuning | Compared with three baselines on unseen templates and real questions | Fine-tuning was **not** clearly better → reported as such instead of claiming an improvement |
| NLI | Built 30 test pairs from the corpus | The model fails on numbers → I added a numeric rule (60% → 80%) |
| LLM | Compared Qwen 0.5B (class) and 1.5B | 0.5B unusable → 1.5B. Found a hallucination that the verifier catches; used it as a demo example |
| Evaluation | 76 questions (20 added in round 2; their required facts were checked automatically against the documents); checked every question and reference answer against the sources *(tick when done: ☐)* | v1 reached 56% fact accuracy → analysed failures → changed the answer composition (v2: 74%); found and fixed two bugs (verifier-off crash, wrong attribute from the word "semester") |
| Experiments | Chunk size, embeddings, index, LLM size | The measurement contradicted my first choice (120 words) → final setting 200 words |
| Round 2 data | Read the relation table after adding 23 sources | Found new extraction errors (ranges split into two values, a semester fee read as the visa fee, "1,500.00" read as 500, state-university fees flagged as contradicting SRH's fee) → added range detection, label rules and the *different institution* conflict type |
| Round 2 retrieval | Compared the router with fixed RRF on the new questions | The router got worse (structured index ranked by recency when the question named no attribute) → scaled that signal down, measured 4 factors in G1b, and reported that fixed RRF is still as good overall |
| Demo test before the defence | Asked the demo questions as a "friend from outside Europe" | Found four wrong answers (visa fee answered with the tuition fee, 7 vs 14 days for registration, SRH's insurance figure wrongly called outdated, no abstention for an unrelated question) → changed the conflict ranking, added the extracted value to the answer and a stricter abstention rule; the evaluation then showed that a single old page could be repeated as current → added a support threshold |
| Course scope | Compared the models I use with the class notebooks | Removed two embedding models that were not taught (mpnet, multilingual MiniLM); Part G3 now compares MiniLM with Word2Vec |
| Curated data | `key_facts.csv`, `nli_pairs.csv` checked against sources *(tick when done: ☐)* | |
| Documentation | Read and edited README, design decisions, report | |

## 5. Which parts were drafted with AI assistance

Code in `src/`, `scraper/`, `app.py` and the notebooks was drafted with the assistant and then run, inspected and
corrected by me as described above. The evaluation questions, NLI pairs, intent-classifier templates and the curated
facts table were drafted from sentences of the collected sources and checked by me against those sources. The
documentation was drafted with the assistant from my decisions and results, and edited by me.

## 6. Limits

AI-drafted code can contain subtle mistakes; that is why every component was executed and its outputs were
inspected, and the errors listed above were found this way. All reported numbers come from code executed for this
project; none were invented or copied.

*(Add a few sentences in your own words: what surprised you, what you would do differently, what you learned.)*
