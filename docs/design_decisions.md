# Design Decisions: What, Why, Why Not, Limitations

This file records the design decisions I made in this project: for each one, the reason, the alternatives I
considered, and the known limitations. Several decisions were changed after a measurement showed that my first
choice was not the best (chunk size, generator size, answer composition); those changes are marked.
It feeds the "design rationale" section of the technical report.

---

## 0. Problem and domain

**What:** "International Student Rules Investigator". Questions about studying in Germany / at SRH Heidelberg
(visa, residence permit, blocked account, work limits, insurance, enrolment, fees) answered from multiple sources,
with conflicts, reporting periods and missing information shown separately.

**Why this domain (legal intelligence):**

- Real need: international students get conflicting information from university pages, government portals and commercial blogs.
- Natural contradictions exist in the data. Found during collection: SRH's exchange page says students may work
  **120 full days** and need a blocked account of **€11,208**, while DAAD / Heidelberg University / others state
  **140 days** and **€11,904 (2026)**. Expatrio's table shows €11,208 was the **2023** figure, so this is a
  reporting-period conflict, which is exactly Part E of the exam.
- It extends our group project (a simple international-office chatbot) with the investigation layer a plain chatbot lacks.

**Why not finance / scientific literature?** Finance would need financial-domain knowledge for verifying 50 answers;
scientific abstracts rarely contradict each other in checkable, numeric ways.

---

## 1. Data collection (`scraper/scrape.py`, `data/sources.csv`)

| Decision | Why | Why not the alternative |
| --- | --- | --- |
| Hand-picked list of public URLs (25 in round 1, 48 after round 2) | Every source is known, relevant and legally usable; ground truth can be verified | Crawling whole sites: lots of irrelevant pages, harder to verify, more legal risk |
| Mix of official, university and commercial sources | Conflicts come from mixing source types; the system must weigh them | Only official sources: almost no conflicts, so nothing to investigate |
| robots.txt check + 2 s delay + identifying user agent | Polite, lawful scraping |  |
| `trafilatura` for HTML text | Removes menus, cookie banners and footers better than raw BeautifulSoup `get_text()` | BeautifulSoup alone keeps navigation text, which pollutes retrieval |
| Store URL + organisation + fetch date per source | Provenance (exam requirement) and reporting-period reasoning |  |
| Blocked pages saved manually as browser PDF, marked `manual_browser_pdf` | Two important official pages block scripts / use JavaScript | Headless browser (Selenium): more setup, same result for 2 pages |

| **Round 2: expanded along a student's journey** (visa, registration, residence permit, housing, health insurance, money, semester ticket) | The first collection only answered work and blocked-account questions. A student from outside Europe asks about the whole path from admission to arrival, so I added the official / university page for each step, plus two cost guides that give different numbers | Adding more pages on the same topics: more of the same, no new questions answered |
| Scraper made incremental | Adding sources should not re-download (and re-hit) the existing 25 sites | Full re-scrape each time: slower, and older pages could change under the evaluation |
| Respect robots.txt even when a page is useful | Two Heidelberg student-union pages (semester ticket) forbid scraping → dropped; the semester ticket is covered by another page | Ignoring robots.txt: not lawful/polite scraping |

**Limitations:** snapshot of 13–14 Dec 2026; 10 of 48 sources failed (removed pages, JavaScript-only pages, 2 pages
forbidden by robots.txt); English pages only; 41 documents is small, so it shows the design rather than scale.

---

## 2. Ingestion (`src/ingest.py`, `notebooks/01_ingestion.ipynb`)

| Step | Decision | Why | Why not | Limitation |
| --- | --- | --- | --- | --- |
| Formats | HTML, PDF, CSV (+ TXT upload) | Exam needs ≥ 3; each is natural for this domain (web pages, regulation PDFs, structured fact table) | DOCX: not needed for our sources | CSV is a small hand-curated table (each row cites its source), not a scraped dataset |
| Cleaning | Unicode normalisation, table cells → `;`, drop cookie lines | Keep sentences natural for MiniLM / NLI | Lowercasing / stopword removal here would destroy meaning ("**not** more than 20 hours"); done only inside BM25 |  |
| Chunking | Sentence-based, **≈200 words** (first 120), 1-sentence overlap | Started at 120 to stay inside MiniLM's ~256 word-piece window; **Part G measured 80 / 120 / 200: 200 gives the best adaptive retrieval (round 1: MRR 0.830 vs 0.759; round 2 with 41 documents: 0.733 vs 0.693)** because facts stay with their context, so the final setting is 200 | One page = one document (as in class): too long. Fixed-character chunks: split facts mid-sentence | The end of some chunks is outside MiniLM's window (BM25 and the structured index still see it) |
| Duplicates | MD5 (exact) + TF-IDF cosine ≥ 0.85 (near) | Cheap, explainable, fine at our scale | Levenshtein / Hamming: character-level, made for short strings. MinHash / LSH: needed only at millions of documents | Threshold chosen by inspection; lower values merged _independent_ sources on the same topic, which must stay separate as evidence |
| NER | spaCy + regex NER (money, days, hours/week, year, semester, law, student group incl. negations) | spaCy mislabels "140 full days" and "16b" as DATE (domain shift, Week 2 Ex. 3.3); regex is precise for formatted values | Training a custom NER model: no labelled data, no time | Regex only finds patterns we wrote (no "one hundred forty days", no German) |
| Relations | Keyword-proximity rules → (attribute, value, unit, year, student group) | Transparent: every triple traces to one sentence; no training data needed | Trained relation-extraction model / LLM extraction: no labels; LLM output is hard to verify and slow | Errors in long multi-fact lines; undated pages have no year. Precision checked by hand on a sample in evaluation |
| Year | Year written before the value in the sentence, otherwise the latest year in the document | Handles table rows ("2023 ; €934 ; €11,208") |  | Heuristic (LMU gets 2005 from an old law citation) |
| Doc-type classifier | TF-IDF + LogReg on chunks, majority vote per document; GroupKFold by document | Needed for uploads with no label; evidence weighting (official > guide) | Fine-tuned BERT: only ~19 labelled documents, would overfit. Random split: leaks chunks of the same document | 63% document accuracy vs 26% majority baseline; the "official" class (3 docs) is never predicted correctly |
| Round-2 relation fixes | Ranges ("€141-146", "between 120 and 130 euros") marked `is_range` and kept out of conflicts; a keyword is not linked to a value if another "Label:" lies between them; stop labels (food, phone, deposit, …); "1,500.00" parsed correctly; new attributes (visa fee, residence-permit fee, registration deadline "within two weeks" → 14 days, rent, living costs, semester contribution) | The new cost pages are written as lists of labels and ranges; the first extractor produced wrong triples (e.g. a semester fee read as the visa fee), found by reading the relation table | A learned extractor: still no labelled data | Each fix is a rule for a pattern I saw; new page layouts can need new rules |
| Incremental addition | `add_document()` appends chunks / relations / duplicate check; type predicted | Exam requirement; the examiner can upload during the demo | Rebuilding everything per upload | TF-IDF for duplicate check is refit per upload (fine at our size) |

### Likely questions

- **"Why chunk at all, in class one page was one document?"** MiniLM silently truncates after ~256 word-pieces; long pages would lose their second half.
- **"Why 200 words if MiniLM reads ~180?"** I first used 120 for exactly that reason, but the experiment showed 200 retrieves better: keeping a value together with its condition matters more than embedding the last sentences. A measured result overruled my assumption.
- **"Why not remove stopwords?"** The chunks also feed MiniLM and NLI, which need full sentences; negations are stopwords.
- **"Is the classifier good?"** It beats the majority baseline clearly, but with 19 documents the estimate is uncertain and the official class fails. Stated as a limitation.
- **"How is this not just a chatbot?"** Ingestion already extracts structured, dated, group-specific facts; that is what lets the system detect and explain conflicts later.

---

## 3. Retrieval (`src/retrieval.py`, `notebooks/02_retrieval.ipynb`)

| Decision | Why | Why not | Limitation |
| --- | --- | --- | --- |
| **BM25 written from scratch** (k1 = 1.5, b = 0.75, Lucene IDF) | Exam: one algorithm from scratch. BM25 = TF-IDF + term saturation + length normalisation; strong for exact terms, numbers and § references | Writing dense retrieval from scratch: meaningless (we'd still use a pretrained model) | Standard k1/b values, tuned only lightly (Part G) |
| Verified against `rank_bm25` (okapi mode, `np.allclose` = True) | Proves the from-scratch code is correct, like `bert2.ipynb` checking the hand-built layer against BERT |  |  |
| Lucene IDF `ln((N−df+0.5)/(df+0.5)+1)` | Classic Okapi IDF becomes **negative** for terms in > 50% of chunks ("student"), which would punish matching chunks | Okapi + epsilon floor (rank_bm25): a patch, not a fix |  |
| BM25 tokenizer: lowercase, number normalisation (11,904 → 11904), stopwords removed **except negations**, Snowball stemmer | `lower().split()` (class) leaves "days;" ≠ "day", "€11,904" as one token | Lemmatiser (spaCy): slower, almost no gain for retrieval | English stemming only |
| **Dense: MiniLM** (`all-MiniLM-L6-v2`, 384-d, normalised, exact dot product) | Same model as in class; small, fast on a laptop; handles paraphrases ("part-time job" ↔ "work") | Other pretrained embedding models: not covered in class, so I compared only the two embedding methods we learned: MiniLM vs averaged Word2Vec trained on my corpus (Part G3) | Reads only ~256 word-pieces per chunk |
| **Third retriever: structured** (relations, years, groups, organisations from Part A) | Temporal ("current", "2026") and relationship ("SRH vs DAAD") questions need metadata, not wording | Graph database (Neo4j): overkill for ~250 chunks. Learned sparse (SPLADE) / ColBERT: heavy, and they still don't know years or organisations | Only as good as Part A's rule-based extraction |
| **Router**: intent → weights per retriever | Different question types need different evidence (exam requirement) | One fixed hybrid for everything: measured as a baseline (`hybrid_rrf`) | Weights set by reasoning, not learned; their effect is measured in the ablation |
| **Weighted RRF** (k = 60) for fusion | Uses ranks only, so no score normalisation is needed; extends to 3 retrievers; robust to one extreme score | Min-max + alpha (class): kept as the `hybrid_minmax` strategy for comparison; sensitive to outliers and to the score distributions |  |
| **Weak structured signal scaled down** (× 0.3 when the question names no attribute and no year) | Round 2 failure analysis: for _"How long is a prospective student visa valid?"_ the router chose temporal, the structured index (weight 1.0) could only rank by recency and pushed unrelated recent chunks up | Removing the structured index for such questions (factor 0): best on the new questions, but worse on the first 56; factor 0.3 was best overall (Notebook 06, G1b) | Chosen on the test questions, so slightly optimistic |
| Incremental index update | Exam requirement; an upload during the demo is searchable immediately | Rebuilding all indexes per upload | IDF recomputed lazily on the next query (one pass over the vocabulary) |

### Likely questions

- **"Explain BM25."** Use the formula table in Notebook 02: tf saturation (k1), length normalisation (b), IDF rewards rare terms. Example: "eu" has IDF 2.19, "student" only 0.49.
- **"Why is BM25 still useful if you have MiniLM?"** "§16b AufenthG" or "€11,904": dense models blur exact identifiers; BM25 matches them exactly. Notebook 02 shows one query where each wins.
- **"Why RRF and not your alpha fusion from class?"** BM25 scores range 0–25 and cosine 0–1, so the alpha result depends on normalisation choices (her notebook compared 4 normalisations). RRF avoids that and handles 3 retrievers.
- **"How did you choose the router weights?"** By what each query type needs. The ablation (router vs fixed hybrid) measures whether it actually helps; if it doesn't, we say so.
- **"Is the third retriever really a retriever?"** Yes: it ranks chunks by a score from structured features (attribute match, year, group, organisation), independent of wording.

---

## 4. Transformer components (`src/intent_model.py`, `src/nli.py`, `notebooks/03_transformers.ipynb`)

| Decision | Why | Why not | Limitation |
| --- | --- | --- | --- |
| Tasks: intent classification (fine-tuned), NLI, contradiction detection (+ NER, semantic similarity) | Each one is used by the pipeline: router, verifier, conflict module | Sentiment / summarisation: not needed for the problem |  |
| **Fine-tune DistilBERT for intent** (encoder + linear head on [CLS], all layers, 3 epochs, AdamW 5e-5) | Same recipe as `BertSentiment` in class; short queries; trains in minutes on a laptop | BERT-base: 40% larger and slower for little gain on short texts. LLM prompting: slow, non-deterministic, not a trained component | Over-confident (probabilities ≈ 1.0) |
| Generated training data: 12 templates × 20 topics × 5 intents = 1,200 queries | No public dataset for this domain's query types | Hand-labelling 1,000 real queries: no time, no real users yet | Template data is cleaner than real questions; AI-assisted, declared |
| **Split by template** (train 35 / val 10 / test 15 templates) + 20 hand-written natural queries | A random split leaks: the same sentence pattern would appear in train and test | Random split: inflated accuracy | Natural test set is small (1 query = 5%) |
| Baselines: rules, TF-IDF + LogReg, frozen [CLS] + LogReg | Shows what fine-tuning adds over cheaper options |  |  |
| **Result (honest):** frozen [CLS] ≈ 0.94 vs fine-tuned ≈ 0.91 on unseen templates; fine-tuned 20/20 vs 19/20 on natural queries | Fine-tuning gives at most a small gain; kept because it is best on natural wording, costs the same at inference, and the exam asks for a trained component |  | Effect on retrieval measured in the router ablation |
| **NLI: `cross-encoder/nli-deberta-v3-xsmall`** (pretrained on SNLI + MNLI) | A cross-encoder reads claim and evidence together (full attention between them), which suits fine-grained judgements | Bi-encoder similarity (MiniLM): measures topic similarity, cannot detect negation or contradiction | Not fine-tuned on our domain |
| xsmall instead of small | Same accuracy after the numeric rule (0.80 vs 0.77), ~2× faster (15 vs 25 ms per pair) |  |  |
| **Hybrid: numeric rule + NLI** | Measured: plain NLI says 120 days _entails_ 140 days, and €11,904 _contradicts_ 11,904 euros. Numbers are compared by rules (value + unit), meaning by NLI. 0.60 → 0.80 accuracy | NLI alone: 0.60. Rules alone: cannot handle negations or permissions | Group / entity is not checked by this rule (p22: €4,500 is for EU students) → handled in Part E |
| NLI test set: 30 hand-labelled pairs from real corpus sentences | Measures the real failure modes in our domain | Using SNLI test data: says nothing about numbers in administrative text | Small; shows the direction, not a precise accuracy |

### Likely questions

- **"Why did fine-tuning not clearly win?"** The template training data is clean and repetitive, so frozen pretrained features plus a linear classifier already separate it well. Fine-tuning overfits the templates (loss → 0 after one epoch). It helps on natural wording, but 20 queries are too few to prove a difference. Real proof would need real user queries.
- **"Explain how fine-tuning works."** Add a Linear(768 → 5) layer on the [CLS] output, compute cross-entropy on the labels, backpropagate through **all** 6 transformer layers with a small learning rate (5e-5) so the pretrained knowledge is adjusted, not destroyed.
- **"Why is the NLI model bad at numbers?"** It was trained on SNLI / MNLI, where contradictions come from words (not, never, different subjects), rarely from different numbers. Tokenisation also splits numbers into pieces ("11", ",", "904"), so it does not compare quantities.
- **"Is your hybrid rule cheating?"** No. It is a documented, tested design decision; NLI still decides every pair without comparable numbers and every negation case.

---

## 5. Multi-step reasoning: Part D (`src/decompose.py`)

| Decision | Why | Why not | Limitation |
| --- | --- | --- | --- |
| Rule-based decomposition (split at `?`, conjunctions starting a new question, "If X, …" conditions, comparisons of two named organisations), LLM only as fallback | Instant, explainable, covers the common patterns in our test set | LLM for everything: Qwen 1.5B produced fluent but off-topic sub-questions and costs 2–5 s per call | Implicit multi-hop questions ("Can I afford Heidelberg on a minijob?") are not split |
| Condition becomes context of every sub-question + its own sub-question | "If I work 20 h/week" changes the meaning of both follow-up questions | Dropping the condition | Long sub-questions |
| **Hop 2 on bridge entities** (laws / organisations found in hop-1 evidence but not in the question) | Real multi-hop: e.g. hop 1 finds "…without approval of the Federal Employment Agency", hop 2 searches with it and finds the approval rules | Only hop 1: misses evidence connected through another document | Bridge entities can be irrelevant (generic organisation names) |
| Evidence merged at chunk level, then the best sentences per sub-question go to the LLM (at least one per sub-question) | Each sub-question is represented in the prompt | Concatenating whole chunks: long prompt, slow on a laptop | Sentence splitting can cut context ("This amount…") |

## 6. Contradictions: Part E (`src/contradictions.py`)

| Decision | Why | Why not | Limitation |
| --- | --- | --- | --- |
| **Value conflicts over the whole collection** (all relations of the asked attribute, not only retrieved chunks) | The system _investigates_: an outdated page is found even if it was not in the top-k | Only top-k: misses most conflicts | Depends on Part A's extraction |
| Ranking of values by (recent year written next to the value, number of independent documents, authority, document year) | An explicit recent date ("since January 2026") is the best evidence of being current; otherwise the value most independent sources agree on | Round 1 used the document year first: an old page that mentions "2017" then beat three current pages (7 vs 14 days for address registration), found in the round-2 demo test. Majority vote only: an outdated figure copied by many blogs would win, which is why a recent explicit date still overrides it (minimum wage 13.90 € from DAAD vs 12.82 € on two guides) | Authority order is an assumption; a page can state a date without being current |
| Classification: different student group / equivalent units / different period / **different institution** / likely outdated / **minority** / genuine | The exam asks to separate true from apparent contradictions | Flagging every difference: SRH's €4,500 vs €5,500 (EU vs non-EU) would wrongly look like a contradiction | Rules do not know the visa purpose (Expatrio's €1,091 job-seeker amount is labelled "outdated") |
| _Different institution_ for tuition fee, semester contribution, rent, living costs | Added in round 2: Baden-Württemberg's €1,500 for state universities vs SRH's private fee, or rent in Heidelberg vs Heilbronn, are different facts, not contradictions | Treating them as outdated / genuine: the system would "correct" SRH's fee with a state-university fee | Uses organisation names; two sources about the same institution under different names would not be matched |
| Answer states the extracted value only if it is well supported (official source, ≥ 2 documents, or a recent explicit date) | The 1.5B model sometimes answers a neighbouring question (visa fee → tuition fee); the extracted facts already hold the asked value | Always stating it: one old Marburg page (538 € minijob limit, 2024) was then repeated as current; found in the evaluation and fixed | A correct value from a single university page is not stated (it can still appear in the verified LLM answer) |
| Ranges excluded from value conflicts | "€120-130 per month" is an estimate band, not a competing value |  |  |
| Curated `key_facts.csv` excluded from conflict counting | It repeats other sources and would count them twice |  |  |
| Textual conflicts with NLI between sentences of **different** documents; numeric differences skipped there | Catches "needs permission" vs "no approval needed"; numbers are already handled by value conflicts | NLI on all pairs: quadratic cost and many false positives | Only the top evidence sentences are compared (max 20 pairs) |

**Real findings in our data:** SRH's FAQ states 120 days and €11,208 (outdated); Marburg's older page 120 days and a 538 € minijob limit (pre-2024); Kempten says permission is needed for the 140 days, while Make it in Germany and Heidelberg University say no approval is needed (genuine textual disagreement); LMU / Kempten say non-EU students cannot work freelance, while DAAD / Make it in Germany say it is possible with approval. The Federal Foreign Office page states **no amount** for the blocked account (it refers to the missions abroad), so the amount in the collection only comes from non-official sources, and the system reports this under _missing information_.

**Round 2 findings:** Heidelberg University and SRH say register your address _within two weeks_, while the Graduate
Academy page says _within a week_; health insurance per month is €110 (SRH), €120–130 (DAAD) or about €148 (The
Local); the minimum wage is 13.90 € since January 2026 (DAAD), while educations.com and CBS still show 12.82 €.

## 7. Self-verification: Part F (`src/verify.py`, `src/pipeline.py`)

| Decision | Why | Why not | Limitation |
| --- | --- | --- | --- |
| Generator **Qwen2.5-1.5B-Instruct** | Runs locally (privacy, no cost, reproducible); 0.5B (used in class) answered "Not found" / only "[1]" even with the answer in the evidence | GPT-4 class API: not local, costs, not reproducible; 3B+: too slow / too much memory on a laptop | Still mixes up sources or adds unsupported statements |
| LLM output is only a **draft**; each sentence is a claim checked against **every** evidence sentence with NLI + numeric rule | Different model than the generator → independent check; the exam excludes self-confidence prompting | "Are you sure?" prompting: same model, same blind spots | Lenient when numbers match and words overlap; too strict with paraphrases |
| **Citations assigned by the verifier** (best supporting sentence), not by the LLM | The 1.5B model often omits or misplaces citation numbers | Trusting LLM citations |  |
| Decision rule: ≥ 50% claims supported and a sub-question covered → answer; else retrieve again with k × 2; after the 2nd attempt → partial answer or **abstain** | Gives the system a way to say "I don't know" | Always answering: hallucinations on unanswerable questions | Thresholds chosen by reasoning, checked on the evaluation set |
| Unsupported claims → _Inferences_; contradicted claims → _Rejected_ (shown, not hidden) | Transparency: the user sees what the model said and why it was not accepted | Silently dropping them |  |
| Report sections facts / conflicts / inferences / missing / uncertainty | Required by the scenario | Free-text answer | Uncertainty level is rule-based (low / medium / high) |

### Likely questions

- **"Why not just use a bigger LLM?"** The value of the system is in the investigation layers (multi-source evidence, conflict analysis, verification), not in the generator. Those layers stay valid with any LLM; the generator is one line in `src/verify.py`. A local 1.5B model keeps everything on the laptop.
- **"How do you know the verifier works?"** It is evaluated separately on 30 true and corrupted claims (Notebook 05 §4), and its cost is measured in the ablation _full vs no_verifier_.
- **"Show me a hallucination your system caught."** Qwen wrote _"A student assistant position typically counts towards this allowance"_; Heidelberg University and Marburg say such jobs are _in addition to_ the 140 days. The claim was not supported, so it was moved out of the facts.
- **"What is the difference between a true and an apparent contradiction?"** SRH €4,500 vs €5,500: different student groups, so apparent. 120 vs 140 days: different time period, so apparent (outdated). Kempten "permission needed" vs Make it in Germany "no approval needed": same group, same period, so a genuine disagreement, which the official source decides.
