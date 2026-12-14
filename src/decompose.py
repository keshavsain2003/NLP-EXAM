"""
PART D: MULTI-STEP REASONING AND RETRIEVAL

1. decompose(): split a complex question into simpler sub-questions
   - several questions in one ("... ? ...?")
   - conjunctions joining two questions (", and do I need ...")
   - conditions ("If I work 20 hours a week, ...") -> the condition becomes context for every sub-question
   - comparisons ("SRH vs DAAD on X") -> "X according to SRH", "X according to DAAD"
   - optional LLM fallback for multi-hop questions the rules cannot split
2. multi_step_retrieve(): retrieve for every sub-question (hop 1), then follow "bridge" entities found in
   the hop-1 evidence (laws, authorities, organisations not mentioned in the question) in a second search (hop 2).
"""

import re

from src import retrieval as R

QUESTION_START = r"(?:do|does|did|can|could|is|are|was|were|what|how|which|where|when|will|would|should|must|who|why|am|have|has)"


def _clean(s):
    s = re.sub(r"\s+", " ", s).strip(" ,;")
    return s[0].upper() + s[1:] if s else s


def known_organisations(engine):
    """Organisation aliases that exist in the collection, e.g. {'srh': 'SRH University', 'daad': 'DAAD'}."""
    out = {}
    for c in engine.chunks:
        for alias in R.org_aliases(c.get("organisation")):
            out.setdefault(alias, c.get("organisation"))
    return out


def decompose(question, engine=None, intent=None, llm=None, max_sub=4):
    q = question.strip()
    subs = []

    # (a) condition: "If X, Y" -> context X, main part Y
    context = None
    m = re.match(r"^(?:if|when|assuming|suppose)\s+(.+?),\s*(.+)$", q, re.I)
    if m:
        context, q = m.group(1).strip(), m.group(2).strip()

    # (b) several questions in one string
    parts = [p.strip() for p in re.split(r"\?\s+", q) if p.strip()]

    # (c) conjunctions that start a new question
    for p in parts:
        pieces = re.split(rf",?\s+(?:and|also|plus|or)\s+(?={QUESTION_START}\b)", p, flags=re.I)
        subs.extend(x.rstrip("?") + "?" for x in pieces if len(x.split()) >= 3)

    # (d) comparison between two named organisations
    if engine is not None and len(subs) == 1:
        orgs = known_organisations(engine)
        named = [a for a in orgs if re.search(rf"\b{re.escape(a)}\b", q, re.I)]
        if len(named) >= 2 and re.search(r"compare|same|differ|vs|versus|agree|contradict|both|while|whereas|when .* says", q, re.I):
            topic = q
            for a in named:
                topic = re.sub(rf"\b{re.escape(a)}\b(?:\s+(?:university|page|website))?", " ", topic, flags=re.I)
            topic = re.sub(r"\b(compare|is|are|the|same|as|on|differ(?:ent)?|vs\.?|versus|agree|with|and|both|what|do|does|say|says|about|stated|by|whereas|while|when|why|page|website)\b", " ", topic, flags=re.I)
            topic = re.sub(r"[?,]", " ", topic)
            topic = _clean(topic) or "this topic"
            subs = [f"What does {orgs[a]} say about {topic.lower()}?" for a in named[:3]]

    # (e) the condition itself is worth retrieving too
    if context:
        subs = [f"{s.rstrip('?')} (given that {context})?" for s in subs]
        subs.append(f"What are the rules if {context}?")

    # (f) LLM fallback for multi-hop questions the rules could not split
    if len(subs) <= 1 and intent == "multi_hop" and llm is not None:
        try:
            llm_subs = llm.decompose(question)
            if len(llm_subs) >= 2:
                return [{"text": s, "method": "llm"} for s in llm_subs[:max_sub]]
        except Exception:
            pass

    subs = [_clean(s) for s in subs][:max_sub] or [question]
    method = "rules" if len(subs) > 1 else "none"
    return [{"text": s, "method": method} for s in subs]


# ---------------------------------------------------------------------------
# multi-step retrieval
# ---------------------------------------------------------------------------

BRIDGE_LABELS = {"LAW", "ORG"}
GENERIC = {"eu", "eea", "srh", "daad", "the federal foreign office", "germany", "university", "srh university"}


def bridge_terms(results, query, max_terms=2):
    """Entities in the hop-1 evidence that the question did not mention (e.g. '§16b', 'Federal Employment Agency')."""
    q = query.lower()
    seen, terms = set(), []
    for r in results[:2]:
        for e in r.get("entities", []):
            t = e["text"].strip()
            tl = t.lower()
            if e["label"] in BRIDGE_LABELS and len(t) > 3 and tl not in q and tl not in GENERIC and tl not in seen:
                seen.add(tl); terms.append(t)
    return terms[:max_terms]


def multi_step_retrieve(engine, sub_questions, k=4, strategy="adaptive", second_hop=True):
    """Returns (evidence: {chunk_id: result + 'found_by'}, trace: list of steps)."""
    evidence, trace = {}, []

    def add(results, label):
        for rank, r in enumerate(results, start=1):
            r = dict(r, entities=engine.by_id[r["chunk_id"]].get("entities", []))
            if r["chunk_id"] not in evidence:
                evidence[r["chunk_id"]] = {**r, "found_by": [label], "best_rank": rank}
            else:
                evidence[r["chunk_id"]]["found_by"].append(label)
                evidence[r["chunk_id"]]["best_rank"] = min(evidence[r["chunk_id"]]["best_rank"], rank)

    for i, sq in enumerate(sub_questions, start=1):
        res = engine.search(sq["text"], k=k, strategy=strategy)
        hop1 = [dict(r, entities=engine.by_id[r["chunk_id"]].get("entities", [])) for r in res["results"]]
        add(hop1, f"Q{i}")
        trace.append({"step": f"Q{i} hop 1", "query": sq["text"], "intent": res["intent"],
                      "found": [r["chunk_id"] for r in hop1]})
        if second_hop:
            terms = bridge_terms(hop1, sq["text"])
            if terms:
                q2 = sq["text"] + " " + " ".join(terms)
                res2 = engine.search(q2, k=2, strategy=strategy)
                new = [r for r in res2["results"] if r["chunk_id"] not in evidence]
                add(res2["results"], f"Q{i}-hop2")
                trace.append({"step": f"Q{i} hop 2", "query": q2, "bridge_terms": terms,
                              "found": [r["chunk_id"] for r in new]})
    return evidence, trace
