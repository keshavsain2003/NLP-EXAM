# Design Decisions: What, Why, Why Not, Limitations

This file records every design decision with its reason, the alternatives considered and the known limitations.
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
|---|---|---|
| Hand-picked list of 25 public URLs | Every source is known, relevant and legally usable; ground truth can be verified | Crawling whole sites: lots of irrelevant pages, harder to verify, more legal risk |
| Mix of official, university and commercial sources | Conflicts come from mixing source types; the system must weigh them | Only official sources: almost no conflicts, so nothing to investigate |
| robots.txt check + 2 s delay + identifying user agent | Polite, lawful scraping | |
| `trafilatura` for HTML text | Removes menus, cookie banners and footers better than raw BeautifulSoup `get_text()` | BeautifulSoup alone keeps navigation text, which pollutes retrieval |
| Store URL + organisation + fetch date per source | Provenance (exam requirement) and reporting-period reasoning | |
| Blocked pages saved manually as browser PDF, marked `manual_browser_pdf` | Two important official pages block scripts / use JavaScript | Headless browser (Selenium): more setup, same result for 2 pages |

**Limitations:** snapshot of 13 Dec 2026; 6 of 25 sources failed (1 removed page, blocked or JavaScript pages);
English pages only; ~20 documents is small, so it shows the design rather than scale.

---

## 2. Ingestion (`src/ingest.py`, `notebooks/01_ingestion.ipynb`)

| Step | Decision | Why | Why not | Limitation |
|---|---|---|---|---|
| Formats | HTML, PDF, CSV (+ TXT upload) | Exam needs ≥ 3; each is natural for this domain (web pages, regulation PDFs, structured fact table) | DOCX: not needed for our sources | CSV is a small hand-curated table (each row cites its source), not a scraped dataset |
| Cleaning | Unicode normalisation, table cells → `;`, drop cookie lines | Keep sentences natural for MiniLM / NLI | Lowercasing / stopword removal here would destroy meaning ("**not** more than 20 hours"); done only inside BM25 | |
| Chunking | Sentence-based, ≈120 words, 1-sentence overlap | MiniLM reads ≈256 word-pieces (≈180 words), so 120 leaves a margin; sentences are never cut | One page = one document (as in class): long pages get truncated by MiniLM. Fixed-character chunks: split facts mid-sentence | Size is a trade-off, tested in Part G (80 / 120 / 200) |
| Duplicates | MD5 (exact) + TF-IDF cosine ≥ 0.85 (near) | Cheap, explainable, fine at our scale | Levenshtein / Hamming: character-level, made for short strings. MinHash / LSH: needed only at millions of documents | Threshold chosen by inspection; lower values merged *independent* sources on the same topic, which must stay separate as evidence |
| NER | spaCy + regex NER (money, days, hours/week, year, semester, law, student group incl. negations) | spaCy mislabels "140 full days" and "16b" as DATE (domain shift, Week 2 Ex. 3.3); regex is precise for formatted values | Training a custom NER model: no labelled data, no time | Regex only finds patterns we wrote (no "one hundred forty days", no German) |
| Relations | Keyword-proximity rules → (attribute, value, unit, year, student group) | Transparent: every triple traces to one sentence; no training data needed | Trained relation-extraction model / LLM extraction: no labels; LLM output is hard to verify and slow | Errors in long multi-fact lines; undated pages have no year. Precision checked by hand on a sample in evaluation |
| Year | Year written before the value in the sentence, otherwise the latest year in the document | Handles table rows ("2023 ; €934 ; €11,208") | | Heuristic (LMU gets 2005 from an old law citation) |
| Doc-type classifier | TF-IDF + LogReg on chunks, majority vote per document; GroupKFold by document | Needed for uploads with no label; evidence weighting (official > guide) | Fine-tuned BERT: only ~19 labelled documents, would overfit. Random split: leaks chunks of the same document | 63% document accuracy vs 26% majority baseline; the "official" class (3 docs) is never predicted correctly |
| Incremental addition | `add_document()` appends chunks / relations / duplicate check; type predicted | Exam requirement; the examiner can upload during the demo | Rebuilding everything per upload | TF-IDF for duplicate check is refit per upload (fine at our size) |

### Likely questions

- **"Why chunk at all, in class one page was one document?"** MiniLM silently truncates after ~256 word-pieces; long pages would lose their second half.
- **"Why not remove stopwords?"** The chunks also feed MiniLM and NLI, which need full sentences; negations are stopwords.
- **"Is the classifier good?"** It beats the majority baseline clearly, but with 19 documents the estimate is uncertain and the official class fails. Stated as a limitation.
- **"How is this not just a chatbot?"** Ingestion already extracts structured, dated, group-specific facts; that is what lets the system detect and explain conflicts later.
