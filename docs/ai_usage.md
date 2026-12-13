# AI Usage Declaration

Generative AI was used during this project, as permitted by the examination rules.
This file documents which tools were used, for what, what they produced, and how the output was checked and corrected.
I remain responsible for the correctness of all submitted work.

## Tools

| Tool | Used for |
|---|---|
| Claude (Anthropic), chat assistant with code execution | Planning the architecture, drafting code and notebooks, debugging, drafting documentation |
| GitHub Copilot (VS Code) | Not used for generating project code *(edit if this changes)* |

## Significant prompts (summarised)

1. Understanding the task: "Go through the examination document and the submission instructions and tell me how to proceed."
2. Course alignment: "Go through my lecture notebooks; the work should build on what was taught in class."
3. Domain choice: connecting our group project (international-office chatbot) with the exam, giving the "International Student Rules Investigator".
4. Per component: "Build [scraper / ingestion / retrieval / intent classifier / NLI], explain why each decision was made, what the alternatives were and what the limitations are."

## AI-generated or AI-assisted components and how they were verified

| Component | What the AI produced | My verification / corrections |
|---|---|---|
| Source list (`data/sources.csv`) | Candidate URLs from web search | Checked that each URL is public and relevant; the scraper logged which ones failed |
| Scraper (`scraper/scrape.py`) | Code draft | Ran it on my Mac (19/25 OK); saved 2 blocked official pages manually as PDF |
| Ingestion (`src/ingest.py`, Notebook 01) | Code draft | Ran the notebook; inspected the extracted relations. The first version linked values to the wrong attribute (SRH's €4,500 fee was labelled health insurance) and misread "students who do **not** come from the EU" as EU students; both were fixed and re-checked |
| Curated facts table (`data/structured/key_facts.csv`) | 10 rows copied from scraped sentences, with source URLs | **To do: check each row against its source page** |
| Retrieval (`src/retrieval.py`, Notebook 02) | Code draft | BM25 verified against `rank_bm25` (`np.allclose` = True). Demo examples re-chosen after running the real MiniLM model, because the first example did not show what the notes claimed. Routing bug ("before" → temporal) found and fixed |
| Intent training data (`src/intent_data.py`) | Query templates (AI-drafted) | Reviewed; split by template to avoid leakage; kept separate from the evaluation queries |
| Intent classifier, NLI module (Notebook 03) | Code draft and test pairs | Ran the notebook; corrected the written interpretation where the results did not match the first expectation (frozen baseline ≈ fine-tuned on templates) |
| NLI test pairs (`data/eval/nli_pairs.csv`) | 30 pairs built from corpus sentences, with labels | **To do: re-check every label by hand** |
| Design notes (`docs/design_decisions.md`) | Drafted explanations | Read and discussed; to be used for the defence |

## What I did myself

- Chose the domain and connected it to our group project
- Ran every script and notebook on my own machine and reviewed the outputs
- Saved blocked official pages manually; set up the environment and the repository
- *(add: hand-verification of evaluation answers, corrections you make, your own analysis)*

## Limitations of AI assistance

AI-drafted code can contain subtle errors. Each component was run and its outputs inspected; several errors were found this way and corrected (listed above). Every reported number comes from code executed for this project, none is invented.
