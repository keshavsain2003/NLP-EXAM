"""Evaluation helpers: retrieval metrics, answer checks, verifier evaluation, failure classification."""

import csv
import json
import math
import re
import time

import numpy as np

from src import config

EVAL_DIR = config.DATA_DIR / "eval"
RESULTS_DIR = EVAL_DIR / "results"


def load_queries():
    with open(EVAL_DIR / "eval_queries.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["answerable"] = r["answerable"] == "1"
        r["relevant"] = [d for d in r["relevant_docs"].split(";") if d]
        r["fact_groups"] = [[a.lower() for a in g.split("|")] for g in r["required_facts"].split(";") if g]
    return rows


# ---------------------------------------------------------------- retrieval (document level)

def ranked_docs(results):
    """Chunk ranking -> document ranking (first occurrence)."""
    seen, out = set(), []
    for r in results:
        if r["doc_id"] not in seen:
            seen.add(r["doc_id"]); out.append(r["doc_id"])
    return out


def retrieval_metrics(docs, relevant, k=5):
    rel = set(relevant)
    top = docs[:k]
    hits = [1 if d in rel else 0 for d in top]
    recall = sum(hits) / len(rel) if rel else 0.0
    mrr = next((1 / (i + 1) for i, d in enumerate(docs) if d in rel), 0.0)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return {"hit@1": float(bool(docs) and docs[0] in rel), f"recall@{k}": recall, "mrr": mrr, f"ndcg@{k}": dcg / idcg if idcg else 0.0}


def evaluate_retrieval(engine, queries, strategy, k_docs=5, k_chunks=15):
    rows = []
    for q in queries:
        if not q["answerable"]:
            continue
        t0 = time.perf_counter()
        res = engine.search(q["question"], k=k_chunks, strategy=strategy)
        ms = (time.perf_counter() - t0) * 1000
        m = retrieval_metrics(ranked_docs(res["results"]), q["relevant"], k_docs)
        rows.append({"qid": q["qid"], "category": q["category"], "strategy": strategy, "intent": res["intent"], "ms": ms, **m})
    return rows


# ---------------------------------------------------------------- answers

def norm(text):
    t = text.lower().replace(" ", " ")
    return t


def facts_found(answer, fact_groups):
    """Every group must be matched by at least one alternative (case-insensitive substring)."""
    a = norm(answer)
    return [any(alt in a for alt in g) for g in fact_groups]


# Values in the collection that are known to be outdated (found by the conflict analysis and checked by hand):
# 120 / 240 days (pre-March 2024), €11,208 (2023), €10,332 (2022), 538 € minijob limit (pre-2024)
OUTDATED_VALUES = [r"\b120 (?:full )?(?:working )?days", r"\b240 half", r"11[,.]?208", r"10[,.]?332", r"\b538\b"]
FLAG_WORDS = r"outdated|older value|old value|earlier|previous|before march 2024|probably|no longer|2022|2023"


def outdated_unflagged(answer):
    """True if the answer states a known outdated value without marking it as outdated / older."""
    a = norm(answer)
    has_old = any(re.search(p, a) for p in OUTDATED_VALUES)
    return bool(has_old and not re.search(FLAG_WORDS, a))


def answer_record(q, rep):
    abstained = rep["decision"] == "abstain"
    rec = {"qid": q["qid"], "category": q["category"], "answerable": q["answerable"], "decision": rep["decision"],
           "abstained": abstained, "support_ratio": rep["support_ratio"], "seconds": rep["timings"]["total"],
           "intent": rep["intent"], "n_subq": len(rep["sub_questions"])}
    if q["answerable"]:
        found = facts_found(rep["answer"], q["fact_groups"]) if not abstained else [False] * len(q["fact_groups"])
        in_draft = facts_found(rep["draft"], q["fact_groups"])
        rec["fact_correct"] = all(found)
        rec["fact_recall"] = float(np.mean(found)) if found else 0.0
        rec["facts_in_draft"] = all(in_draft)
        rec["abstain_correct"] = not abstained
        cited = {s["doc_id"] for s in rep["sources"]}
        rec["citation_precision"] = (len(cited & set(q["relevant"])) / len(cited)) if cited else None
        rec["evidence_recall"] = len(set(q["relevant"]) & {c.split("::")[0] for c in rep["evidence_chunks"]}) / len(q["relevant"])
        rec["retrieved_any_relevant"] = rec["evidence_recall"] > 0
        rec["outdated_unflagged"] = outdated_unflagged(rep["answer"])
    else:
        rec["fact_correct"] = None
        rec["abstain_correct"] = abstained or not rep["facts"]
    if q["expected_conflict"]:
        from src.contradictions import ATTRIBUTE_LABEL
        label = ATTRIBUTE_LABEL.get(q["expected_conflict"], q["expected_conflict"])
        rec["conflict_detected"] = any(c.get("attribute") == label for c in rep["conflicts"])
    return rec


def run_system(investigator, queries, name, cache=True, **kwargs):
    """Runs the investigator on all queries; results cached as JSON so re-running the notebook is fast."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    if cache and path.exists():
        cached = json.loads(path.read_text())
        # only reuse the cache if it was made for exactly this question set
        if [r.get("qid") for r in cached] == [q["qid"] for q in queries]:
            return cached
        print(f"{name}: question set changed, running again")
    out = []
    for i, q in enumerate(queries, start=1):
        rep = investigator.investigate(q["question"], **kwargs)
        rec = answer_record(q, rep)
        rec["answer"], rec["draft"] = rep["answer"], rep["draft"]
        rec["conflicts"] = [{k: v for k, v in c.items() if k in ("attribute", "type", "other_value", "preferred_value", "a", "b")} for c in rep["conflicts"]]
        rec["missing"] = rep["missing"]
        out.append(rec)
        print(f"\r{name}: {i}/{len(queries)}", end="")
    print()
    path.write_text(json.dumps(out, indent=1, default=str))
    return out


# ---------------------------------------------------------------- failure analysis

def classify_failure(rec):
    if not rec["answerable"]:
        return "answered an unanswerable question" if not rec["abstain_correct"] else None
    if rec["fact_correct"]:
        return None
    if rec["abstained"]:
        return "abstained although answerable" + ("" if rec.get("retrieved_any_relevant") else " (retrieval miss)")
    if not rec.get("retrieved_any_relevant"):
        return "retrieval: no relevant document found"
    if rec.get("facts_in_draft"):
        return "verifier removed a correct fact"
    return "generation: the draft does not contain the required fact"
