# International Student Rules Investigator

**NLP Examination WS 2026 · SRH University Heidelberg · Keshav Sain**

International students get information about visas, blocked accounts, work limits, insurance and fees from many places:
university pages, government portals, commercial guides. These sources often **disagree**: some are outdated, some apply
to a different group of students, some state no figure at all.

This system takes a question, collects evidence from all sources, reasons over several documents, checks its own answer
against the evidence, and returns the result in five separate parts, each with its sources:

> **Facts** (verified) · **Conflicts** (and *why* sources differ) · **Inferences** · **Missing information** · **Uncertainty**

Example: asked about the work limit for non-EU students, it answers *140 full / 280 half days per year* and flags that
SRH's own FAQ still states the **outdated 120 days** (the rule before March 2024).

Domain: **legal intelligence** (residence, work and enrolment rules for international students). It extends our group
project (a simple international-office chatbot) with the investigation layer that a plain chatbot lacks.

---

## Architecture

```
          ┌──────────── Part A: ingestion (src/ingest.py) ────────────┐
HTML/PDF/ │ clean → sentence chunks → duplicates (TF-IDF cosine)      │ → data/processed/
CSV/TXT → │ → spaCy + regex NER → relations (attribute, value, unit,  │   chunks, relations,
uploads   │   year, student group) → metadata → doc-type classifier   │   documents
          └────────────────────────────────────────────────────────────┘
question → intent: fine-tuned DistilBERT (Part C) → router weights
         → sub-questions (Part D)
         → per sub-question: BM25 (from scratch) + MiniLM + structured index → weighted RRF (Part B)
         → hop 2 on bridge entities (Part D)
         → evidence sentences
         → value conflicts over ALL sources + NLI textual conflicts → classified (Part E)
         → Qwen2.5-1.5B draft → claim-by-claim NLI + numeric verification
           → answer / retrieve again / abstain (Part F)
         → report: facts | conflicts | inferences | missing | uncertainty + sources
```

| Exam part | Where | Notebook |
|---|---|---|
| A: document processing | `src/ingest.py`, `scraper/scrape.py` | `01_ingestion` |
| B: adaptive retrieval (BM25 from scratch) | `src/retrieval.py` | `02_retrieval` |
| C: transformer tasks + fine-tuning | `src/intent_model.py`, `src/intent_data.py`, `src/nli.py` | `03_transformers` |
| D: multi-step reasoning | `src/decompose.py` | `04_reasoning_verification` |
| E: contradiction intelligence | `src/contradictions.py` | `04_reasoning_verification` |
| F: self-verification | `src/verify.py`, `src/pipeline.py` | `04_reasoning_verification` |
| G: optimisation experiments | — | `06_experiments` |
| Evaluation (76 questions) | `src/evaluation.py`, `data/eval/` | `05_evaluation` |
| Demo application | `app.py` | — |

Design rationale for every decision (with alternatives and limitations): [`docs/design_decisions.md`](docs/design_decisions.md).
Technical report: [`docs/technical_report.md`](docs/technical_report.md). AI usage: [`docs/ai_usage.md`](docs/ai_usage.md).

---

## Installation

Tested on macOS 26 (Apple Silicon M5) with Python 3.11. Works on Linux / Windows too (CPU is enough, just slower).

```bash
# 1. get the code
git clone https://github.com/keshavsain2003/<repository-name>.git
cd <repository-name>

# 2. Python 3.11 environment (uv installs Python 3.11 if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh        # macOS / Linux
uv venv --python 3.11
source .venv/bin/activate                              # Windows: .venv\Scripts\activate

# 3. dependencies + spaCy English model
uv pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Without `uv`: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

**Disk / memory:** ~2 GB for the environment, ~4 GB for the models (downloaded automatically from Hugging Face on first use).
The app needs ~6 GB RAM with the LLM loaded; untick "Use the LLM" in the sidebar for a light mode (~2 GB).

### Models (downloaded automatically, no account or token needed)

| Model | Size | Used for |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 90 MB | dense retrieval |
| `distilbert-base-uncased` → fine-tuned in Notebook 03 | 260 MB | query-intent router |
| `cross-encoder/nli-deberta-v3-xsmall` | 280 MB | verification and contradiction detection |
| `Qwen/Qwen2.5-1.5B-Instruct` | 3 GB | answer drafting |

---

## Running

Run once, in this order (each notebook: select the `.venv` kernel → *Run All*):

| Step | Command / notebook | What it produces | Time (M5) |
|---|---|---|---|
| 1 | `python scraper/scrape.py` *(optional, data is included)* | `data/raw`, `data/text`, `data/metadata.csv` | 1–2 min |
| 2 | `notebooks/01_ingestion.ipynb` | `data/processed/` (chunks, relations, classifier) | < 1 min |
| 3 | `notebooks/02_retrieval.ipynb` | `indexes/` (embedding cache) | 1 min |
| 4 | `notebooks/03_transformers.ipynb` | `models/intent_classifier/` (fine-tuned DistilBERT) | 3–5 min |
| 5 | `notebooks/04_reasoning_verification.ipynb` | demonstration of Parts D–F | 3–5 min |
| 6 | `notebooks/05_evaluation.ipynb` | `data/eval/results/` + all metrics | 15–30 min |
| 7 | `notebooks/06_experiments.ipynb` | Part G tables | 15–30 min |

Then start the demo:

```bash
source .venv/bin/activate
streamlit run app.py
```

The app is a chat. Ask what a friend from outside Europe would ask ("I'm from India, do I need a visa?", then
"and how much is the fee?"): short follow-ups are combined with the previous question. The sidebar has a
**student journey** (admission → money → visa → arrival → work → after graduation) with example questions, the settings
for live ablations (LLM, retrieval strategy, k, multi-step, verification) and **Add a document** (PDF / HTML / TXT /
CSV, indexed incrementally without rebuilding). The *Expert view* tab shows the full investigation report (facts,
conflicts, inferences, missing information, reasoning trace) and compares all retrieval strategies side by side.

To run all notebooks in one go (outputs are saved into the notebooks): `bash run_notebooks.sh`.

If step 4 has not been run, the router falls back to rule-based intent detection and the app still works.

### Configuration

Central settings in `src/config.py` (paths, chunk size 200 words chosen in Part G, near-duplicate threshold 0.85). Model names:
`src/retrieval.py` (embedding model), `src/nli.py` (NLI model), `src/verify.py` (LLM). The defaults are the
configuration selected in Notebook 06.

---

## Dataset

48 public web sources (listed in [`data/sources.csv`](data/sources.csv)), collected in two rounds. Round 1: SRH University
pages and its official Admission and Enrolment Regulations (PDF), the Federal Foreign Office, Make it in Germany
(federal portal), DAAD, Study in Germany, Heidelberg University, University of Marburg, LMU Munich, HS Kempten, CBS,
and commercial blocked-account guides (Expatrio, study.eu, Expatica). Round 2 covers the rest of a student's journey:
visa (DAAD, Study in Germany, Make it in Germany visa guide), address registration and residence permit (Heidelberg
University), housing (SRH, Heidelberg University, Studierendenwerk), health insurance (DAAD, TU Darmstadt), money and
tuition fees (DAAD, Baden-Württemberg, Tübingen, HS Heilbronn, The Local, educations.com) and the semester ticket. Commercial and older pages are included **on purpose**: they are where conflicting
and outdated figures appear.

* **Collection:** `scraper/scrape.py`: checks robots.txt, 2-second delay, identifying user agent; saves raw HTML/PDF,
  extracted text and `data/metadata.csv` (URL, organisation, fetch date, status). Collected on **13–14 Dec 2026**. The scraper is incremental: sources that are already downloaded are skipped.
* 38 of 48 sources were downloaded automatically. Two official pages that block scripts (Federal Foreign Office,
  Make it in Germany) were saved manually from the browser as PDF (`data/raw/*.pdf`, marked `manual_browser_pdf`);
  10 failed sources were dropped (removed pages, script-only pages, and 2 pages whose robots.txt forbids scraping).
  Result: 41 documents (36 HTML, 4 PDF, 1 CSV) → 224 chunks, 154 relation triples.
* `data/structured/key_facts.csv`: 10 facts copied from the scraped pages with their source URL (the CSV format).
* **Licence / redistribution:** all pages are publicly accessible; copies are included only for reproducing this
  academic project. Re-run the scraper to collect a fresh copy. Information changes over time: this is a snapshot,
  **not legal advice**.
* Evaluation data (written for this project): `data/eval/eval_queries.csv` (76 questions with ground truth),
  `data/eval/nli_pairs.csv` (30 labelled NLI pairs), `data/eval/verifier_claims.csv` (30 true / corrupted claims),
  `data/eval/intent_natural_queries.csv` (20 hand-written intent test queries).

---

## Repository layout

```
app.py                     Streamlit demo
scraper/scrape.py          data collection
src/                       pipeline code (one module per exam part)
notebooks/01 … 06          step-by-step explanation, evaluation and experiments
data/                      sources, raw + text, processed store, evaluation sets and results
docs/                      technical report, design decisions, AI usage
requirements.txt
```

`models/` and `indexes/` are created by the notebooks and are not in git (too large).

## Limitations (short)

English documents only · small collection (41 documents) · rule-based relation extraction and conflict typing ·
authority ranking (official > university > guide) is an assumption · 1.5B LLM drafts are imperfect (the verifier
removes unsupported statements, but can also remove correct ones) · single annotator for the test set.
Details and measurements: technical report.
