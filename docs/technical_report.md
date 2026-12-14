# Technical Report: International Student Rules Investigator

**NLP Examination WS 2026 · SRH University Heidelberg · Keshav Sain · December 2026**
Repository: `https://github.com/keshavsain2003/NLP-EXAM`

---

## 1. Problem and motivation

International students in Germany collect rules about visas, blocked accounts, work limits, health insurance and
fees from many sources: their university, government portals, other universities' international offices, and
commercial providers. These sources often disagree. While collecting the data for this project I found that
**SRH's own exchange-student FAQ still states a work limit of 120 days and a blocked account of €11,208**, while the
current rules (since March 2024 and for 2026) are **140 days** and **€11,904**. A chatbot that simply retrieves the
nearest passage and lets an LLM phrase an answer would repeat whichever figure it happens to find.

The task: given a question, investigate a heterogeneous collection, reason across documents, detect and explain
conflicts, check its own answer, and present **facts, conflicts, inferences, missing information and uncertainty
separately, with sources**. Domain: *legal intelligence* (residence, work and study regulations).

This project builds on our group project (an international-office chatbot) by adding the investigation layer a
plain chatbot lacks.

## 2. Data

| | |
|---|---|
| Sources | 48 public URLs (`data/sources.csv`). Round 1 (25): SRH (6 pages + Admission and Enrolment Regulations PDF), Federal Foreign Office, Make it in Germany, DAAD, Study in Germany, Heidelberg University, Marburg (2), LMU, HS Kempten, CBS (2), Expatrio, study.eu, Expatica. Round 2 (+23, the journey of a student from outside Europe): visa (DAAD, Study in Germany, Make it in Germany visa guide PDF, Heidelberg Graduate Academy), address registration and residence permit (Heidelberg University), housing (SRH, Heidelberg University, Studierendenwerk ServicePackage), health insurance (DAAD, TU Darmstadt), money (DAAD finances, Baden-Württemberg and Tübingen tuition fees, HS Heilbronn, The Local, educations.com), semester ticket |
| Collected | 13 Dec 2026 (round 1) and 13/14 Dec 2026 (round 2), `scraper/scrape.py` (robots.txt check, 2 s delay, trafilatura for main-text extraction; incremental: already downloaded sources are skipped) |
| Result | 38 downloaded automatically, 2 official pages saved manually as browser PDF (script-blocking sites), 10 failed and dropped (404, script-only pages, 2 pages whose robots.txt forbids scraping, which was respected) |
| Formats | HTML (36), PDF (4), CSV (1 curated table of 10 facts, each with its source URL) + TXT/PDF/HTML/CSV uploads |
| Processed | 41 documents → 224 chunks (≈200 words, final setting), 154 relation triples, 1 near-duplicate (round 1: 22 documents, 151 chunks, 103 triples) |
| Provenance | URL, organisation, source type, fetch date / collection method per document (`data/metadata.csv`) |

Commercial and older pages were included **deliberately**: they are where outdated and conflicting values appear,
which is the phenomenon the system must handle. The data is a snapshot; the report and the app state that it is
not legal advice.

## 3. System architecture

```
question → intent (fine-tuned DistilBERT) → router weights
         → sub-questions (rules + LLM fallback)
         → hop 1: BM25 (from scratch) + MiniLM + structured index, weighted RRF, per sub-question
         → hop 2: search again with bridge entities from hop-1 evidence
         → evidence sentences (MiniLM similarity, ≥ 1 per sub-question)
         → value conflicts over all sources + NLI textual conflicts → classified
         → Qwen2.5-1.5B draft → claim-level verification (NLI + numeric rule)
         → answer / retrieve again (k × 2) / abstain
         → facts · conflicts · inferences · missing information · uncertainty · sources
```

Implementation: one Python module per exam part in `src/`, one notebook per part in `notebooks/`, Streamlit demo in
`app.py`. Everything runs locally on a MacBook (Apple M5, MPS backend).

## 4. Methodology and design decisions

The full rationale for every decision, with alternatives and limitations, is in `docs/design_decisions.md`. The most
important points:

### 4.1 Document processing (Part A)
- **Sentence-based chunks with one sentence of overlap.** Whole pages (as in class) exceed MiniLM's ≈256 word-piece
  input. I started with 120 words to stay inside that window; the Part G experiment showed that **200-word chunks
  retrieve better** (round 1: adaptive MRR 0.830 vs 0.759) because values stay together with their conditions, so the
  final setting is 200 words. Re-measured after the corpus expansion, 200 words is still the best setting for the
  adaptive strategy (0.733 vs 0.693 for 120 words).
- **No stopword removal or lowercasing in the stored text**: the same chunks feed MiniLM and NLI, which need full
  sentences (negations are stopwords). Normalisation happens only inside BM25.
- **Exact (MD5) and near-duplicate (TF-IDF cosine ≥ 0.85) detection** at chunk level. Levenshtein/Hamming
  (Lecture 3) are character-level and suited to short strings; MinHash only pays off at millions of documents.
- **NER = spaCy + regex.** spaCy labels "140 full days" and "16b" as DATE (the domain-shift effect from the Week 2
  exercise); regex patterns label money, days, hours per week, years, laws and student groups (including negations
  such as "students who do not come from the EU").
- **Relation extraction by keyword proximity** → (attribute, value, unit, year, student group, sentence). The first
  version linked SRH's €4,500 tuition fee to "health insurance" and read "do not come from the EU" as EU; both were
  found by inspecting the output and fixed.
- **Document-type classifier** (TF-IDF + logistic regression, majority vote over chunks), evaluated with GroupKFold
  by document: 63% document accuracy vs 26% majority baseline; the *official* class (3 documents) is never
  recognised, which is a documented limitation.
- **Incremental addition**: `add_document()` processes one file and appends it; the indexes are updated in place.
- **Round 2 extraction fixes.** The cost pages added in round 2 broke the first relation extractor in new ways, found by
  reading the relation table: ranges ("€141-146", "between 120 and 130 euros") were read as two values → ranges are
  now marked `is_range` and kept out of conflict detection; label lists ("Rent: … Food: … Health insurance: …")
  attached a value to the wrong label → a keyword is skipped when another "Label:" lies between it and the value, and
  labels such as food, phone or deposit now act as stop labels; "1,500.00" was read as 500 → number pattern fixed.
  New attributes: visa fee, residence-permit fee, address-registration deadline ("within two weeks" → 14 days), rent,
  living costs, semester contribution.

### 4.2 Retrieval (Part B)
- **BM25 implemented from scratch** (k1 = 1.5, b = 0.75, Lucene IDF). Verified against `rank_bm25` in Okapi mode
  (`np.allclose` = True). The Lucene IDF avoids negative IDF for terms in more than half of the chunks.
- **Dense retrieval** with all-MiniLM-L6-v2 (as in class), normalised embeddings, exact dot-product search.
- **Structured retriever**: scores chunks by extracted attributes, years / recency, student groups and named
  organisations. It handles temporal ("current", "2026") and relationship ("SRH vs DAAD") questions that depend on
  metadata rather than wording.
- **Router + weighted RRF**: the query intent (5 classes) selects per-retriever weights; fusion by reciprocal rank
  (k = 60) needs no score normalisation, unlike min-max alpha fusion from class (kept as a comparison strategy).
- **Weak structured signal.** After the expansion, the router lost to fixed RRF on questions such as *"How long is a
  prospective student visa valid?"*: it chose *temporal*, so the structured index got the highest weight, but the
  question names no attribute or year, so the index could only rank by recency. Now, without an attribute or year,
  the structured weight is multiplied by 0.3 (measured in Notebook 06, G1b).
- Observed: BM25 matches "doctor" with "doctorate" (dense wins); dense misses the exact Schengen FAQ for a paraphrase
  (BM25 wins). Neither dominates, hence fusion.

### 4.3 Transformer components (Part C)
- **Intent classification, fine-tuned DistilBERT** (encoder + linear head on [CLS], all layers, 3 epochs, AdamW
  5e-5), the `BertSentiment` recipe from class. Training data: 1,200 template-generated queries (12 templates × 20
  topics × 5 intents; AI-assisted, declared), **split by template** so test sentences have unseen patterns; plus 20
  hand-written natural queries.
- **Honest result:** on unseen templates the frozen [CLS] + LogReg baseline (≈0.94) was as good as fine-tuning
  (≈0.91); on natural queries fine-tuning was best (20/20 vs 19/20), but one question is not a significant
  difference. Fine-tuning brings at most a small gain here.
- **NLI** with `cross-encoder/nli-deberta-v3-xsmall`. Measured on 30 hand-labelled domain pairs: plain NLI **60%**;
  it judges "120 days" as entailing "140 days" and "€11,904" as contradicting "11,904 euros". Adding a **numeric
  rule** (values and units from our regex NER) gives **80%**. This hybrid is used for conflicts and verification.

### 4.4 Multi-step reasoning (Part D)
Rule-based decomposition (questions, conjunctions, conditions, comparisons), LLM fallback for unsplittable multi-hop
questions; hop 1 per sub-question, hop 2 with bridge entities (laws, authorities) from the hop-1 evidence; evidence
merged and at least one sentence per sub-question passed on.

### 4.5 Contradiction intelligence (Part E)
For every attribute in the question, **all** values in the collection are collected and ranked by (1) a recent year written in the
sentence next to the value ("since January 2026"), (2) the number of independent documents, (3) authority
official > university > guide, (4) the latest year anywhere in the document. Round 1 ranked by the document year first;
with more pages that let an old page that mentions "2017" beat three current pages (registration within 7 vs 14
days), so in round 2 only an explicit, recent date can override the majority. Each disagreement is classified as
*different student group*, *equivalent units* (€992/month = €11,904/year), *different period* (explicitly dated
earlier value), *different institution* (tuition fees, semester contribution, rent and living costs legitimately differ
between universities and cities, so €1,500 at a state university vs SRH's fee is not a contradiction), *likely
outdated* (undated, while the preferred value is explicitly dated recently), *minority* (stated by at most half as many
documents, e.g. SRH's 120 days vs six sources with 140), or *genuine* (nothing in the sources decides it, e.g. health
insurance €110 at SRH vs €148 at The Local: both are shown). Textual conflicts between evidence sentences from different
documents are detected with the hybrid NLI.

**Round 2 answer composition.** When the question asks for a value (a fee, a deadline, a limit) and the extracted
facts contain a well-supported value (an official source, two or more documents, or a recent explicit date), the
answer states it with its source. This fixed answers where the 1.5B model answered a neighbouring question (visa
fee → tuition fee). When the model says the documents contain nothing relevant and nothing could be verified, the
system abstains instead of quoting the closest sentence. Textual NLI conflicts are no longer computed on list or table
fragments longer than 45 words.

### 4.6 Self-verification (Part F)
The LLM output is a draft. Each sentence is checked against every evidence sentence (NLI + numeric rule);
supported → *Facts* with the citation of the best supporting sentence (citations are assigned by the verifier);
unsupported → *Inferences*; contradicted → *Rejected*. If fewer than half of the claims are supported, the system
retrieves again with twice the k; after the second attempt it gives a partial answer or **abstains**.

## 5. Model selection (summary)

| Component | Selected | Alternatives tested | Evidence |
|---|---|---|---|
| Embeddings | all-MiniLM-L6-v2 (class model) | Word2Vec average (Lecture 4) | NB 06 G3 |
| Index | exact numpy | Chroma HNSW | NB 06 G4 |
| Intent | fine-tuned DistilBERT | rules, TF-IDF + LR, frozen [CLS] + LR | NB 03 |
| NLI | deberta-v3-xsmall + numeric rule | deberta-v3-small, overlap baseline | NB 03 |
| Generator | Qwen2.5-1.5B-Instruct | Qwen2.5-0.5B (from class) | NB 04, NB 06 G5 |

## 6. Experimental results

All numbers come from `notebooks/05_evaluation.ipynb` and `notebooks/06_experiments.ipynb`. Re-running on another
machine can change them slightly because GPU operations are not fully deterministic.

**Two rounds.** Round 1 used 22 documents and 56 questions. In round 2 I expanded the collection to 41 documents so the
system covers the whole journey of a student from outside Europe (admission → money → visa → arrival → work), and added
20 questions on the new topics (q57–q76). Both rounds are reported, because the expansion changed some conclusions.

### 6.1 Test set
76 questions written for this project from the collected sources; the required facts of every question were checked
automatically against its relevant documents. Never used for training models: exact (13), semantic (15), temporal (9),
relationship (10), multi-hop (11), contradiction (10), missing information (1), unanswerable (7). Each answerable
question lists its relevant documents, the required facts (e.g. `140`, `11,904`), the expected conflict and a
reference answer.

### 6.2 Retrieval (document level, round 2: 41 documents, 69 answerable questions)

| Strategy | Hit@1 | Recall@5 | MRR | nDCG@5 | ms / query |
|---|---|---|---|---|---|
| hybrid RRF (BM25 + MiniLM, fixed) | 0.62 | **0.827** | 0.755 | **0.730** | 9 |
| adaptive (fine-tuned router, final) | 0.61 | 0.825 | 0.733 | 0.704 | 44 |
| adaptive (rule router) | **0.67** | 0.810 | **0.771** | 0.727 | 10 |
| hybrid min-max α = 0.5 (class method) | 0.61 | 0.826 | 0.735 | 0.722 | 8 |
| BM25 (from scratch) | 0.58 | 0.825 | 0.712 | 0.707 | 8 |
| dense (MiniLM) | 0.58 | 0.762 | 0.717 | 0.678 | 8 |
| structured only | 0.39 | 0.528 | 0.511 | 0.465 | 8 |

Round 1 (22 documents, 50 answerable questions): hybrid RRF MRR 0.780, adaptive 0.779, rule router 0.772, min-max
0.755, BM25 0.741, dense 0.689, structured 0.590.

- **Fusion beats every single retriever** in both rounds; RRF beats min-max fusion.
- **The router brings no overall gain** over fixed RRF. Per category it helps on *contradiction* (MRR 0.72 vs 0.62)
  and *relationship* questions (0.77 vs 0.64), where the structured index finds every chunk that states the asked
  value, and loses on *semantic* (0.69 vs 0.83) questions that the classifier routes wrongly.
- **Intent accuracy on the 76 test questions: fine-tuned DistilBERT 0.62, rules 0.63** (round 1: 0.71 vs 0.73). The new
  questions ("I am from India. Do I need a visa…?") are further from the training templates, and the fine-tuned model
  drops more than the rules. This confirms the cautious reading of Notebook 03: template training data does not
  transfer well to real questions.
- Recall@5, which decides what the generator actually receives, is practically equal for RRF and the router (0.827 vs
  0.825). I keep the router in the final system because it is the automatic selection asked for in Part B and it is
  better on the conflict questions the project is about, and I report that fixed RRF is equally good overall.

### 6.3 Multi-step retrieval (Part D)
Evidence recall (share of relevant documents in the evidence), single retrieval vs decomposition + hop 2, k = 4:
multi-hop **0.77 → 0.92**, relationship 0.52 → 0.59, contradiction 0.56 → 0.56; at the cost of more chunks
(multi-hop: 6.6 instead of 4). Example q38: single retrieval finds none of the needed evidence, multi-step finds it.

### 6.4 End-to-end answers (round 1: 22 documents, 56 questions)

Round 2 (41 documents, 76 questions): see §6.7.

| System | Fact accuracy (50) | Answers when answerable | **Abstains when unanswerable (6)** | **Outdated value stated as current** | Citation precision | s / question |
|---|---|---|---|---|---|---|
| **Full system, final (iteration 2, 200-word chunks)** | **0.76** | 1.00 | **6 / 6** | **0** | **0.61** | 20.1 |
| Full system, iteration 2, 120-word chunks | 0.74 | 1.00 | 6 / 6 | 0 | 0.56 | 20.0 |
| Full system, iteration 1, 120-word chunks | 0.56 | 0.90 | 6 / 6 | 3 | 0.56 | 21.8 |
| Without verifier | 0.64 | 1.00 | 5 / 6 | 5 | 0.52 | 12.4 |
| Basic RAG (fixed hybrid, no D/E/F in the answer) | 0.70 | 1.00 | 5 / 6 | 4 | 0.62 | 11.6 |
| Extractive, no LLM | 0.70 | 1.00 | **0 / 6** | 0 | 0.54 | 0.7 |

*Fact accuracy*: all required facts appear in the final answer (strict substring check). *Outdated value stated as
current*: the answer contains a value known to be outdated (120 days, €11,208, €10,332, 538 €) without marking it.
Conflict detection by the analysis module: 0.79 of the questions with an expected value conflict.

Rows without a chunk size were run with 120-word chunks (before the Part G decision); re-running them with the
final setting is done in Notebook 05. Fact accuracy per category (final system): contradiction 1.00, relationship 0.88,
temporal 0.88, exact 0.75, multi-hop 0.62 (0.38 with 120-word chunks), semantic 0.60, missing 0/1.

**Reading the ablations honestly**
- The full system is the only variant that is accurate, abstains on all unanswerable questions **and never presents
  an outdated figure as current**. Basic RAG answers e.g. *"the current work limit … is 120 full days"* and
  *"the current tax-free minijob limit is approximately 538 euros"*, which is exactly the failure this project targets.
- On fact accuracy alone, basic RAG (0.70) is close to the full system (0.74), and better on multi-hop (0.75 vs
  0.38): for the 1.5B model, a single well-ranked evidence set is easier to use than evidence for several
  sub-questions. Decomposition helps retrieval (§6.3) but not the small generator.
- **The LLM adds little**: the extractive variant reaches 0.70 at 0.7 s per question (30× faster), but it can never
  abstain. The value of the system lies in retrieval, conflict analysis and verification, not in the 1.5B generator.
- Iteration 2 (+0.18 fact accuracy) was motivated by failures on this test set, so its numbers are optimistic.

### 6.5 Verifier and NLI on their own
- NLI on 30 hand-labelled domain pairs: NLI alone 0.60, **NLI + numeric rule 0.80** (numeric pairs 0.61 → 0.87).
- Claim verification on 30 true and corrupted claims: see Notebook 05 §4 (precision / recall for detecting
  unsupported claims).

### 6.6 Optimisation and resources (Part G)

| Experiment | Result | Decision |
|---|---|---|
| G1 chunk size (adaptive MRR) | round 1: 80 w 0.787 · 120 w 0.759 · **200 w 0.830**; round 2: 80 w 0.734 · 120 w 0.715 · **200 w 0.735** (fixed RRF: 0.765 / 0.720 / 0.755) | **200 words** (changed from my first choice of 120); fewer chunks (224 vs 672 at 80 words) |
| G1b structured weight without attribute / year | factor 1.0: MRR 0.722 · 0.5: 0.721 · **0.3: 0.735 / R@5 0.832** · 0: 0.728 | × 0.3 (found on the test questions, so slightly optimistic) |
| G2 top-k (adaptive recall@k, documents) | round 2: k=1 0.36 · k=3 0.66 · k=4 0.76 · k=5 0.83 · k=10 0.98 | k = 4 chunks per sub-question (≈ 5 documents after multi-step) |
| G3 embeddings (dense MRR / recall@5) | Word2Vec trained on the corpus 0.653 / 0.790 · **MiniLM 0.717 / 0.762** (round 1: 0.656 vs 0.689) | MiniLM. I only compared the two embedding methods taught in class; inside the adaptive system both give 0.735, because BM25 and the structured index carry much of the ranking |
| G4 exact vs HNSW (224 vectors) | numpy 0.009 ms / query · Chroma HNSW 0.149 ms, top-10 agreement 1.0 | exact numpy (an approximate index only pays off at 10⁵+ vectors) |
| G5 generator (12-question subset) | Qwen 0.5B: 0.73 at 0.7 s · Qwen 1.5B: 0.73 at 3.0 s (round 1: 0.5B answered "Not found" or only "[1]", Notebook 04) | Qwen 1.5B kept; honest note: on 12 questions the two sizes are equal, because the extracted value line and the verifier compensate for weak drafts. 12 questions are too few to decide; a full run with 0.5B is the next check |
| G6 context length (1.5B) | 4 sentences 0.73 · 8 sentences 0.73 · 12 sentences 0.64 | 8 evidence sentences |
| G7 resources | MiniLM 23M · DistilBERT 66M · NLI 71M · Qwen 1.5B 1,544M parameters (≈ 3.1 GB fp16) | runs on a MacBook Air M5, 3.2 s per question |

### 6.7 Round 2: end-to-end answers on the expanded collection (41 documents, 76 questions)

| Variant | Fact accuracy (69) | Abstained (7 unanswerable) | Outdated value as current | Citation precision | s / question (M5) |
|---|---|---|---|---|---|
| **full (final)** | **0.68** | **7/7** | **0** | 0.45 | 3.2 |
| without verifier | 0.61 | 6/7 | 5 | 0.56 | 2.2 |
| basic RAG (top-5 chunks → LLM) | 0.67 | 5/7 | 3 | 0.61 | 1.9 |
| extractive (no LLM) | 0.61 | 0/7 | 1 | 0.54 | 0.1 |

Conflict detection (expected conflict found and explained): 0.75 for every variant, because it comes from the shared
Part E module. On the first 56 questions the final system reaches 0.70 (round 1: 0.76 with 22 documents), so the
larger collection made the task harder: more pages mean more distractors and more competing values.

Per category (full system): contradiction 1.00 · temporal 0.67 · exact 0.69 · multi-hop 0.64 · relationship 0.60 ·
semantic 0.60. Without the verifier, contradiction questions drop to 0.50.

**Reading.** Basic RAG is almost as accurate (0.67), but it states three outdated values as current and answers two
of the seven unanswerable questions. The verifier costs about one second per question and is what turns the system
into an investigator: it is the only variant with all abstentions correct and no outdated value presented as current.
Citation precision is lower for the full system because the verifier assigns citations sentence by sentence, and a
supporting sentence often comes from a second document that is not in the "relevant documents" list.

Verifier on 30 hand-made claims (15 true, 15 corrupted): accuracy 0.90; errors: one true claim rejected ("register
within 2 weeks", NLI 0.56 contradiction), two corrupted claims accepted (numbers matched / high NLI score).

## 7. Failure analysis

Round 2 (76 questions): 22 wrong or missing answers. Automatic diagnosis (Notebook 05 §5): generation 11 (the
evidence contained the fact, the draft did not), verifier removed a correct fact 6, retrieval found no relevant document
4, abstained although answerable 1. Compared with round 1 the verifier errors grew (1 → 6): on the new pages the true
sentence is often worded differently from the draft (e.g. q61 *"three months … can be extended"*).

Round 1, automatic diagnosis of the 13 wrong answers of the final system:

| Cause | Count | Example |
|---|---|---|
| Generation: the evidence contained the fact, the LLM draft did not | 11 | q04 *§ 13 = exmatriculation*: draft says "covers admission and enrolment processes" |
| Verifier removed a correct fact | 1 | q15: the draft was about a different topic and partly correct |
| Retrieval: no relevant document found | 1 | q26 (*"since 2005"*, LMU): the year is in a sentence that both retrievers rank low |

Patterns:
1. **Multi-hop questions are the weakest category (0.38)**: evidence is found (recall 0.92) but the 1.5B model does
   not combine it; e.g. q35 needs "20 h/week = 2.5 days" *and* "no approval up to 140 days".
2. **Tables** lose their structure in text extraction (Expatrio's year table becomes one long line).
3. **Conflict typing without visa purpose**: Expatrio's €1,091/month (Opportunity Card for job seekers) is
   labelled "likely outdated".
4. **Verifier leniency**: when numbers match and words overlap, a vague sentence can pass (e.g. "there seems to be
   some discrepancy…"); when wording differs, a true statement can be rejected ("…do not require approval from the
   Federal Employment Agency").
5. **Partial answers**: q53 (Psychology deadline 2027, unanswerable) got a quoted sentence about exchange-semester
   deadlines instead of a clean abstention.

## 8. Limitations

- **Small collection** (41 English documents) and a test set of 76 questions written by one person (me); a difference of
  one question is about 1.4 percentage points. No inter-annotator agreement.
- **English only.** Many official German rules (e.g. the local immigration office) are not covered. Extension: language
  detection (already in the metadata), a multilingual embedding model (not tested here), German Snowball stemmer for BM25.
- **Rule-based** relation extraction, conflict classification and authority ranking (official > university > guide is an
  assumption: an official page can be outdated too).
- **Small generator**: the 1.5B model is the main source of errors; the verifier limits the damage but also removes
  some correct statements.
- **Fine-tuned router**: no gain over rules on realistic questions (intent accuracy 0.62 vs 0.63 on the 76 test
  questions); trained on template data.
- **Snapshot**: rules change; the system shows dates and sources, but the collection must be re-scraped. Not legal advice.
- Iteration 2 was informed by the test set; a fresh held-out set would be needed for an unbiased estimate.

## 9. Conclusion and final recommendations

The system answers questions about studying in Germany from 41 heterogeneous sources and, unlike a plain RAG
pipeline, **explains disagreements between sources** (outdated values, different years, different student groups,
genuine conflicts), **verifies** its own statements with an independent NLI model plus numeric rules, and
**abstains** when it cannot verify an answer. On the expanded collection (41 documents, 76 questions) it is the only variant
that combines 0.68 fact accuracy, 7/7 correct abstentions and no outdated figure presented as current (round 1: 0.76,
6/6, 0). The evaluation also showed clear
limits: the fine-tuned router does not beat simple rules on realistic questions, multi-hop questions remain hard
for a 1.5B generator, and an extractive answer is almost as accurate at a fraction of the cost. The most valuable
next steps are real user questions for evaluation, German-language sources, and a stronger (or better-prompted)
generator for multi-hop answers.

**Final recommendations** (what I would tell someone who builds on this system, based on the measurements):

1. **Keep verification and abstention, even at the cost of speed.** It is the component that separates this system
   from basic RAG: about one second more per question buys 7/7 correct abstentions and no outdated value presented as
   current (basic RAG: 5/7 and 3).
2. **Use a fixed hybrid (BM25 + MiniLM with RRF) as the default retriever.** The adaptive router only helps on
   conflict and relationship questions; overall it is not better (MRR 0.735 vs 0.755). Router training data should be
   real student questions, not templates (intent accuracy 0.62 vs rules 0.63).
3. **Rank competing values by an explicit recent date, then by the number of independent sources, then by authority.**
   Ranking by the year a document mentions anywhere made an old page win (7 vs 14 days for address registration).
4. **Invest in the generator before anything else for multi-hop questions.** Eleven of 22 errors happen after
   retrieval found the right evidence. A stronger model, or a prompt that lists the sub-answers explicitly, is the next
   step. On 12 questions Qwen 0.5B and 1.5B scored the same, so a full comparison on all 76 questions comes first.
5. **Re-scrape regularly and add German sources.** Rules change (the work limit changed in 2024, the blocked account
   every year), and many local rules exist only in German.
6. **For deployment, show the conflicts to the user instead of hiding them.** In the demo, "€110 at SRH vs €148 at
   The Local, nothing in the sources decides it" is more useful to a student than one confident number.

## 10. References and external resources

**Models (Hugging Face):** `sentence-transformers/all-MiniLM-L6-v2` (Reimers & Gurevych, Sentence-BERT, 2019) ·
`distilbert-base-uncased` (Sanh et al., 2019) · `cross-encoder/nli-deberta-v3-xsmall` (He et al., DeBERTa-v3, 2021;
trained on SNLI / MultiNLI) · `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (Qwen team, Alibaba, 2024) ·
spaCy `en_core_web_sm` (Explosion).

**Methods:** BM25: Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009); Lucene IDF
variant. Reciprocal Rank Fusion: Cormack, Clarke & Büttcher (SIGIR 2009). Word2Vec: Mikolov et al. (2013). Course
notebooks of the NLP lecture WS 2026 (BM25, MiniLM, hybrid retrieval, BERT fine-tuning, Qwen, ChromaDB, spaCy, TF-IDF,
Word2Vec), which this project builds on.

**Libraries:** PyTorch, Hugging Face Transformers, sentence-transformers, scikit-learn, gensim, spaCy, rank_bm25 (only
to check my own BM25), ChromaDB, trafilatura, pypdf, BeautifulSoup, pandas, NumPy, matplotlib, Streamlit, Jupyter.

**Data:** 48 public web pages listed with URL, organisation and retrieval date in `data/sources.csv` and
`data/metadata.csv` (collected 13–14 Dec 2026). They are the property of their publishers; copies are kept only to
reproduce the results. Not legal advice.

**AI assistance:** Claude (Anthropic) was used as a programming and writing assistant; see `docs/ai_usage.md`.
