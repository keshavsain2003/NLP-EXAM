"""
The whole investigation for one question (what the app calls):

  question
    -> intent (fine-tuned DistilBERT, Part C)                     -> router weights (Part B)
    -> sub-questions (Part D)
    -> multi-step retrieval: hop 1 per sub-question + hop 2 on bridge entities (Part D)
    -> evidence sentences (best sentences of the retrieved chunks, MiniLM similarity)
    -> value conflicts over ALL sources + textual conflicts in the evidence (Part E)
    -> LLM draft (Qwen) -> claim verification -> answer / retrieve again / abstain (Part F)
    -> report: facts | conflicts | inferences | missing information | uncertainty, every item with sources
"""

import re
import time

import numpy as np

from src import contradictions as C
from src import decompose as D
from src import nli, retrieval as R, verify as V
from src.contradictions import AUTHORITY


NOTHING_FOUND = re.compile(r"not found in the (?:documents|evidence)|(?:no|not) (?:any )?information|not (?:mentioned|stated|provided)"
                           r"|does not (?:say|mention|contain|provide|state)|no mention|cannot find|could not find|no evidence", re.I)
NOTE_WORDING = {"different_student_group": "applies to another student group", "different_period": "is an older value",
                "likely_outdated": "is probably outdated", "minority": "is stated by fewer sources and is probably outdated",
                "genuine": "differs (the sources disagree and nothing in them decides which is right)"}
BACKFILL_MIN_SIMILARITY = 0.55     # a source sentence must be this close to a sub-question to be quoted


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9€§\"(])", text) if len(s.split()) >= 5]


class Investigator:
    def __init__(self, engine=None, use_llm=True, llm_name=V.DEFAULT_LLM, nli_name=nli.DEFAULT_NLI_MODEL,
                 intent_fn=None, relations=None):
        if engine is None:
            from src.intent_model import load_router_intent_fn
            engine = R.SearchEngine(intent_fn=intent_fn or load_router_intent_fn()).build()
        self.engine = engine
        self.relations = relations if relations is not None else R._load_relations()
        self.nli = nli.NLIModel(nli_name)
        self.llm = V.Generator(llm_name) if use_llm else None

    # -------------------------------------------------------------------
    def add_uploaded(self, path, organisation="Uploaded by user"):
        """Part A incremental addition + Part B incremental index update, for the app's upload button."""
        from src import ingest
        doc, chunks, relations, dups = ingest.add_document(path, organisation=organisation)
        n = self.engine.add_chunks(chunks, relations)
        self.relations.extend({k: ("" if v is None else v) for k, v in r.items()} for r in relations)
        return doc, n, relations, dups

    def select_sentences(self, evidence, sub_questions, per_chunk=2, total=8):
        enc = self.engine.dense.encode
        q_emb = enc([sq["text"] for sq in sub_questions])
        cands = []
        for r in evidence.values():
            sents = split_sentences(r["text"]) or [r["text"]]
            s_emb = enc(sents)
            sims = s_emb @ q_emb.T                                   # sentence x sub-question cosine
            for si, s in enumerate(sents):
                best_q = int(np.argmax(sims[si]))
                cands.append({"text": s, "similarity": float(sims[si, best_q]), "sub_q": best_q,
                              "chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "organisation": r["organisation"],
                              "doc_type": r.get("doc_type"), "url": r.get("url"), "page": r.get("page"),
                              "year": r.get("reference_year")})
        # keep the best sentences per chunk, then the best overall, but at least one per sub-question
        by_chunk = {}
        for c in sorted(cands, key=lambda c: -c["similarity"]):
            by_chunk.setdefault(c["chunk_id"], [])
            if len(by_chunk[c["chunk_id"]]) < per_chunk:
                by_chunk[c["chunk_id"]].append(c)
        pool = sorted([c for v in by_chunk.values() for c in v], key=lambda c: -c["similarity"])
        chosen = []
        for i in range(len(sub_questions)):
            best = next((c for c in pool if c["sub_q"] == i), None)
            if best and best not in chosen:
                chosen.append(best)
        for c in pool:
            if len(chosen) >= total:
                break
            if c not in chosen and c["text"] not in {x["text"] for x in chosen}:
                chosen.append(c)
        return chosen

    # -------------------------------------------------------------------
    def investigate(self, question, k=4, strategy="adaptive", multi_step=True, use_verifier=True, text_conflicts=True, use_llm=True):
        t0 = time.perf_counter()
        timings, trace = {}, []
        intent = self.engine.intent_fn(question)
        subs = D.decompose(question, self.engine, intent, self.llm if use_llm else None) if multi_step else [{"text": question, "method": "none"}]
        timings["decompose"] = time.perf_counter() - t0

        analysis = R.StructuredIndex.analyse_query(question)
        attributes = list(dict.fromkeys(analysis["attributes"] + [a for s in subs for a in R.StructuredIndex.analyse_query(s["text"])["attributes"]]))

        attempt, decision = 1, None
        while True:
            t1 = time.perf_counter()
            evidence, rtrace = D.multi_step_retrieve(self.engine, subs, k=k, strategy=strategy, second_hop=multi_step)
            trace += [dict(t, attempt=attempt) for t in rtrace]
            sentences = self.select_sentences(evidence, subs)
            timings[f"retrieve_{attempt}"] = time.perf_counter() - t1

            t2 = time.perf_counter()
            draft = self.llm.answer(question, sentences) if (self.llm and use_llm) else V.extractive_answer(sentences, subs)
            timings[f"generate_{attempt}"] = time.perf_counter() - t2

            t3 = time.perf_counter()
            claims = V.split_claims(draft)
            records = V.verify_claims(claims, sentences, self.nli) if use_verifier else \
                [{"claim": c, "status": "unverified", "evidence": None, "score": 0, "reason": "verifier off", "contradicted_by": None} for c in claims]
            cov = V.coverage(subs, sentences)
            decision, ratio = V.decide(records, cov, attempt) if use_verifier else ("answer", 1.0)
            timings[f"verify_{attempt}"] = time.perf_counter() - t3
            trace.append({"step": f"verification (attempt {attempt})", "claims": len(records),
                          "supported": sum(r["status"] == "supported" for r in records), "decision": decision})
            if decision != "retrieve_again":
                break
            attempt += 1
            k, strategy = k * 2, ("adaptive" if strategy == "adaptive" else strategy)     # wider search, same strategy

        t4 = time.perf_counter()
        value_conflicts = C.find_value_conflicts(self.relations, attributes, analysis["groups"] or None)
        txt_conflicts = C.find_text_conflicts(sentences[:6], self.nli) if text_conflicts else []
        timings["conflicts"] = time.perf_counter() - t4

        report = self.build_report(question, intent, subs, sentences, draft, records, cov, decision, ratio,
                                   value_conflicts, txt_conflicts, attributes, evidence, verified=use_verifier)
        report["trace"] = trace
        report["timings"] = {k: round(v, 2) for k, v in timings.items()}
        report["timings"]["total"] = round(time.perf_counter() - t0, 2)
        return report

    # -------------------------------------------------------------------
    def build_report(self, question, intent, subs, sentences, draft, records, cov, decision, ratio,
                     value_conflicts, txt_conflicts, attributes, evidence, verified=True):
        sources, src_index = [], {}

        def cite(s):
            key = (s["doc_id"], s.get("page"))
            if key not in src_index:
                src_index[key] = len(sources) + 1
                sources.append({"n": src_index[key], "organisation": s["organisation"], "doc_type": s.get("doc_type"),
                                "url": s.get("url"), "page": s.get("page"), "year": s.get("year"), "doc_id": s["doc_id"]})
            return src_index[key]

        facts, inferences, unsupported = [], [], []
        for r in records:
            if r["status"] == "unverified":              # ablation without verifier: the draft is taken as it is
                facts.append({"text": r["claim"], "source": None, "evidence": None, "reason": "not verified"})
            elif r["status"] == "supported":
                ev = sentences[r["evidence"]]
                facts.append({"text": r["claim"], "source": cite(ev), "evidence": ev["text"], "reason": r["reason"]})
            elif r["status"] == "contradicted":
                ev = sentences[r["contradicted_by"]]
                unsupported.append({"text": r["claim"], "contradicted_by": ev["text"], "source": cite(ev), "reason": r["reason"]})
            else:
                inferences.append({"text": r["claim"], "note": "not directly stated in the evidence (model inference)"})

        conflicts = []
        for e in value_conflicts:
            for o in e["others"]:
                conflicts.append({
                    "attribute": e["attribute_label"], "unit": e["unit_label"], "type": o["type"], "explanation": o["explanation"],
                    "preferred_value": e["preferred"]["value"],
                    "preferred_sources": sorted({s["organisation"] for s in e["preferred"]["sources"]}),
                    "other_value": o["value"], "other_sources": sorted({s["organisation"] for s in o["sources"]}),
                    "other_sentence": o["sources"][0]["sentence"],
                })
        for t in txt_conflicts:
            conflicts.append({"attribute": "statement", "type": "textual (NLI)", "explanation": t["reason"],
                              "a": f"{t['a']['organisation']}: {t['a']['text']}", "b": f"{t['b']['organisation']}: {t['b']['text']}"})

        missing = []
        for i, (sq, ok) in enumerate(zip(subs, cov)):
            if not ok:
                missing.append(f"No evidence close enough to answer: \"{sq['text']}\"")
        for a in attributes:
            entries = [e for e in value_conflicts if e["attribute"] == a]
            if not entries:
                missing.append(f"No source in the collection states a value for the {C.ATTRIBUTE_LABEL.get(a, a)}.")
            elif not any(e["official_source_states_value"] for e in entries):
                missing.append(f"No official (government / regulation) source in the collection states the {C.ATTRIBUTE_LABEL.get(a, a)}; "
                               f"the value comes from university or commercial pages.")

        uncertainty = []
        genuine = [c for c in conflicts if c["type"] in ("genuine", "textual (NLI)")]
        if genuine:
            uncertainty.append(f"{len(genuine)} unresolved contradiction(s) between sources.")
        if [c for c in conflicts if c["type"] in ("likely_outdated", "different_period", "minority")]:
            uncertainty.append("Some sources contain outdated values; the answer follows the newest / most authoritative ones.")
        if records and ratio < 1:
            uncertainty.append(f"{len(records) - int(round(ratio * len(records)))} of {len(records)} drafted statements could not be verified and were moved out of the facts.")
        if len({f['source'] for f in facts if f['source']}) == 1:
            uncertainty.append("All verified facts come from a single source.")
        if facts and all(f["source"] and sources[f["source"] - 1]["doc_type"] == "guide" for f in facts):
            uncertainty.append("Verified facts rely only on commercial / blog sources.")
        if decision == "abstain":
            uncertainty.insert(0, "No verifiable answer was found after two retrieval attempts, so the system abstains.")
        level = "high" if decision == "abstain" or genuine else ("medium" if uncertainty else "low")

        # ---- compose the final answer (iteration 2, after the failure analysis in Notebook 05) ----
        # (1) verified LLM statements; (2) for every sub-question not covered by them, the best source sentence
        # verbatim (extractive back-fill); (3) the system's own conflict findings for the asked attributes.
        parts = [f"{f['text']} [{f['source']}]" for f in facts if f["source"]]
        covered_subq = {sentences[r["evidence"]]["sub_q"] for r in records if r["status"] == "supported"}
        backfill = []
        # the LLM read the evidence and judged it irrelevant (it words this in many ways, so a pattern, not one phrase)
        llm_found_nothing = bool(NOTHING_FOUND.search(draft))
        for i, _ in enumerate(subs):
            if i in covered_subq or llm_found_nothing:
                continue
            best = max((s for s in sentences if s["sub_q"] == i and not s["text"].rstrip().endswith("?")),
                       key=lambda s: s["similarity"], default=None)
            if best and best["similarity"] >= BACKFILL_MIN_SIMILARITY:
                backfill.append(best)
                parts.append(f"According to {best['organisation']}: \"{best['text']}\" [{cite(best)}]")
        # (0) the value the system itself extracted for the asked attribute (Part A relations + Part E ranking).
        # Added in round 2: the 1.5B model sometimes answers a neighbouring question (visa fee -> tuition fee), while
        # the structured facts already contain the asked value with its source.
        value_lines = []
        for e in value_conflicts:
            if e["attribute"] in C.INSTITUTION_SPECIFIC and e["others"]:
                continue                       # several institutions: no single value answers the question
            p = e["preferred"]
            strength = p["strength"]          # (recent explicit year, documents, authority, explicit year, document year)
            if not (strength[0] or strength[1] >= 2 or strength[2] >= 3):
                continue                       # one undated university / guide page is not enough to state a value
                                               # (found in round 2: an old 2024 page was the only source for the minijob limit)
            value_text = re.escape(format(p["value"], "g"))
            if re.search(r"(?<![\d.])" + value_text + r"(?!\d)", " ".join(parts).replace(",", "")):
                continue                       # the verified answer already states it
            best = max(p["sources"], key=lambda r: C.AUTHORITY.get(r["doc_type"], 1))
            orgs = ", ".join(sorted({r["organisation"] for r in p["sources"]})[:3])
            value_lines.append(f"Value stated in the documents for the {e['attribute_label']}: {p['value']:g} {e['unit_label']} "
                               f"({orgs}) [{cite(best)}]")
        parts = value_lines + parts
        notes = []
        for c in conflicts:
            if "other_value" in c and c["type"] in NOTE_WORDING:
                notes.append(f"Note on the {c['attribute']}: {', '.join(c['other_sources'])} state{'s' if len(c['other_sources']) == 1 else ''} "
                             f"{c['other_value']:g}, which {NOTE_WORDING[c['type']]}; "
                             f"{'the best-supported value is' if c['type'] != 'genuine' else 'the system follows'} {c['preferred_value']:g} "
                             f"({', '.join(c['preferred_sources'][:3])}).")
        notes += [f"Note: sources disagree: {c['a']} ↔ {c['b']}" for c in conflicts if c["type"] == "textual (NLI)"]
        notes = [n for n in notes if "another student group" not in n or len(notes) == 1]       # group notes only if nothing else
        if llm_found_nothing and not facts and not backfill and not value_lines:
            decision = "abstain"               # nothing verified, nothing quoted: say so instead of guessing
        if decision == "abstain" and backfill:
            decision = "answer_partial"
            uncertainty = [u for u in uncertainty if "abstains" not in u] + \
                ["No drafted statement could be verified; the answer quotes the closest source sentences instead."]
            level = "medium" if not genuine else "high"
        if not verified:
            final = draft                                 # no verification -> plain draft (ablation / basic RAG)
        elif decision == "abstain":
            final = "I could not find a verifiable answer in the documents."
        else:
            final = " ".join(parts + notes[:2]) or draft

        return {"question": question, "intent": intent, "sub_questions": subs, "decision": decision,
                "support_ratio": round(ratio, 2), "answer": final, "draft": draft, "facts": facts,
                "quoted_evidence": [{"text": b["text"], "organisation": b["organisation"]} for b in backfill],
                "conflicts": conflicts, "inferences": inferences, "rejected_claims": unsupported,
                "missing": missing, "uncertainty": {"level": level, "reasons": uncertainty},
                "sources": sources, "evidence_sentences": sentences, "attributes": attributes,
                "evidence_chunks": list(evidence.keys())}
