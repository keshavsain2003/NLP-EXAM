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

My real prompts were often long and informal; below they are shortened, grouped by the situation I was in, and
kept true to what I asked.

**Planning and scope**
- "Before you build anything, read the exam and the submission rules and give me a blueprint. Don't hide any missing
  points: for every requirement tell me how we cover it, why this way, and why not the alternatives."
- "This has to build on what we did in class: read my lecture notebooks and use those methods, so that I can explain
  every part."
- "Find common ground between this exam and our group project, the international-office chatbot. Is it doable in the
  time, and what are the catches?"

**When results did not match my expectations**
- "The fine-tuned model is not better than the rules on the real questions. Should I report that, or is my baseline
  unfair?" (I reported it.)
- "Notebook 05 finished in 20 seconds; that cannot be a real run." (It had reused cached answers; we fixed the cache
  check.)
- "The demo answered the visa-fee question with the tuition fee, and it calls the two-week registration rule
  'outdated'. Find out why, don't just patch the demo." (It was the ranking of competing values.)
- "Is my system really more than a basic RAG pipeline, as the exam requires? Show me the evidence, not a claim."

**When I was stuck or confused**
- "I am confused between the models: which of them did we actually learn in class? mpnet and multilingual MiniLM
  are not from my lectures. Does removing them change my project?" (Removed; the final system never used them.)
- "Qwen 0.5B is the class model. Why do we use 1.5B, and is that still true after the new results?" (Round 2 showed
  the same score on 12 questions; this is now stated in the report.)
- "The notebook seems stuck and prints nothing. Is it running or has it stopped?"
- "Explain the German-language limitation: what exactly would break, and what would it take to support German?"

**Making it useful**
- "The demo should feel like a friend from outside Europe asking me how to come to Germany: visa, money,
  registration, housing, work. Make the system answer those questions, including short follow-ups."
- "Expand the dataset along that journey, but respect robots.txt and record where every page comes from."

## 4. What I checked, found and changed

| Area | What I checked | What I found / changed |
|---|---|---|
| Data collection | Ran the scraper; read the downloaded texts | 6 of 25 pages failed (blocked or JavaScript). I saved the two official pages manually as PDF. I noticed the Federal Foreign Office page states no amount, and made "missing information" part of the output |
| Ingestion | Inspected the extracted facts | Found wrong links (SRH's €4,500 fee marked as insurance; "students who do **not** come from the EU" read as EU) → fixed and re-checked |
| BM25 | Compared my from-scratch BM25 with `rank_bm25` | Identical scores; I chose the Lucene IDF because classic IDF becomes negative for common words |
| Retrieval demo | Ran the real MiniLM model | The first example did not show the claimed effect → replaced with examples that do; fixed a routing bug |
| Fine-tuning | Compared with three baselines on unseen templates and real questions | Fine-tuning was **not** clearly better → reported as such instead of claiming an improvement |
| NLI | Built 30 test pairs from the corpus | The model fails on numbers → I added a numeric rule (60% → 80%) |
| LLM | Compared Qwen 0.5B (class) and 1.5B | In round 1 the 0.5B drafts were unusable ("Not found", only "[1]") → 1.5B. In round 2, on 12 questions, both scored the same (0.73), because the value line and the verifier now compensate for weak drafts; I kept 1.5B and wrote in the report that 12 questions are too few to decide. Found a hallucination that the verifier catches; used it as a demo example |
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

## 7. What I learned

**From the lectures, applied to a real problem.** In class we used BM25, MiniLM and hybrid retrieval on small
examples. Here I saw why we learned more than one: BM25 finds "§16b AufenthG" exactly, but for "Who pays my doctor
visits?" it fails, because the documents say "health insurance". MiniLM finds that, but it confuses numbers and
paragraph names. Putting both together with RRF was better than either alone in both rounds. Writing BM25 myself
and comparing it with `rank_bm25` made the formula clear to me: the IDF rewards rare words, k1 stops a word that
appears ten times from counting ten times as much, and b punishes long chunks. I also understood why the class
version of IDF can become negative, and why Lucene adds 1 inside the logarithm.

**Fine-tuning is not automatically better.** Like the BertSentiment notebook, I fine-tuned a BERT-type model
(DistilBERT) for intent classification. On my template data it reached 0.91, but on the real test questions it was
slightly worse than simple keyword rules (0.62 vs 0.63). This taught me that the training data must look like the
real input, and that a baseline is necessary: without it I would have reported 0.91 and believed it.

**Things I learned outside the lectures, because the project needed them:**

- **Natural language inference (NLI).** I needed a way to check whether a sentence of the answer is supported by a
  source, without asking the LLM about itself. An NLI cross-encoder gives entailment / contradiction / neutral for a
  pair of sentences. I learned that it is bad with numbers ("140 days" vs "120 days" can look like entailment),
  so I combined it with a simple number rule: accuracy went from 60% to 80% on my 30 test pairs, and the verifier
  reaches 90% on 30 hand-made claims.
- **Reciprocal Rank Fusion.** BM25 scores (0–25) and cosine scores (0–1) cannot be added directly. RRF only uses the
  rank of a document in each list, 1 / (60 + rank), so no normalisation is needed and a third retriever can be added
  easily. I compared it with the min-max fusion from class and RRF was better.
- **Scraping responsibly.** I learned to check robots.txt, to wait between requests and to store where and when each
  page was collected. Two pages forbid scraping, so I did not use them, even though they were useful.
- **Evaluation design.** The hardest part was not the code but deciding what "correct" means: required facts per
  question, expected conflicts, unanswerable questions, and counting outdated values stated as current. The number
  that convinced me the verifier is worth it was not accuracy (basic RAG is almost as accurate) but the outdated
  values: 3 for basic RAG, 0 for my system.
- **Working with measurements instead of first choices.** I started with 120-word chunks because of MiniLM's input
  limit; the experiment showed 200 words is better, so I changed it. After expanding the data, my router got worse
  and my demo gave wrong answers (the visa fee was answered with the tuition fee, an old page from 2017 beat three
  current pages). Every fix was found by testing, not by thinking.

**What surprised me.** That real sources disagree so much: even SRH's own FAQ still says 120 days and €11,208. And
that a smaller LLM (0.5B) can be almost as good as 1.5B once the system around it checks the answers.

**What I would do differently.** Collect real questions from students (for example from our group-project chatbot)
before writing the test set, include German sources from the start, and keep a separate set of questions that I
never look at until the very end, because some of my fixes were found on the test questions.
