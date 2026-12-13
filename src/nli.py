"""
PART C (task 2 + 3): NATURAL LANGUAGE INFERENCE / CONTRADICTION DETECTION

Given evidence (premise) and a claim (hypothesis): entailment / contradiction / neutral.

Finding (Notebook 03): pretrained NLI models are unreliable with NUMBERS
("120 days" vs "140 days" -> 'entailment'; "€11,904" vs "11,904 euros" -> 'contradiction').
Therefore the final judgement is HYBRID:
   1. numeric check (rules): numbers + units in the claim are compared with the evidence
   2. NLI cross-encoder for the meaning (negations, permissions, scope)
"""

import re

import numpy as np

from src import ingest

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"   # chosen in Notebook 03: as accurate as "small" here, 2x smaller
LABELS = ["contradiction", "entailment", "neutral"]


class NLIModel:
    def __init__(self, model_name=DEFAULT_NLI_MODEL):
        from sentence_transformers import CrossEncoder
        self.model_name = model_name
        self.model = CrossEncoder(model_name)
        self.id2label = {int(k): v.lower() for k, v in self.model.model.config.id2label.items()}

    def predict(self, pairs, batch_size=16):
        """pairs = [(premise, hypothesis), ...] -> list of {label: prob}"""
        probs = self.model.predict(pairs, apply_softmax=True, batch_size=batch_size, show_progress_bar=False)
        return [{self.id2label[i]: float(p) for i, p in enumerate(row)} for row in np.atleast_2d(probs)]


# ---------------------------------------------------------------------------
# numeric consistency (rules)
# ---------------------------------------------------------------------------

def quantities(text):
    """Extract (value, kind) pairs: kind in {eur, days, hours_per_week, year, number}."""
    out = []
    for e in ingest.regex_entities(text):
        if e["label"] in ("MONEY_EUR", "DAYS", "HOURS_PER_WEEK"):
            v = ingest.to_number(re.search(r"\d[\d.,]*", e["text"]).group(0))
            kind = {"MONEY_EUR": "eur", "DAYS": "days", "HOURS_PER_WEEK": "hours_per_week"}[e["label"]]
            if kind == "days" and "half" in e["text"].lower():
                kind = "half_days"
            out.append((v, kind))
    # bare numbers next to a unit word that the regex NER missed ("within 30 days of arriving" is caught; "30 hours a week" too)
    return out


def numeric_check(premise, hypothesis):
    """Returns 'match', 'mismatch' or 'none'.
    match    : every quantity in the claim appears in the evidence (same value and unit)
    mismatch : the claim has a quantity whose UNIT appears in the evidence but with a different value
    none     : no comparable quantities (the numeric rule has nothing to say)"""
    claim_q, evid_q = quantities(hypothesis), quantities(premise)
    if not claim_q:
        return "none"
    evid_by_kind = {}
    for v, k in evid_q:
        evid_by_kind.setdefault(k, set()).add(v)
    status = []
    for v, k in claim_q:
        if k not in evid_by_kind:
            status.append("unknown")
        elif v in evid_by_kind[k]:
            status.append("match")
        else:
            status.append("mismatch")
    if "mismatch" in status:
        return "mismatch"
    if status and all(s == "match" for s in status):
        return "match"
    return "none"


def content_overlap(premise, hypothesis):
    """Share of the claim's content words (stemmed, no stopwords) that occur in the evidence."""
    from src.retrieval import tokenize
    h, p = set(tokenize(hypothesis)), set(tokenize(premise))
    h = {t for t in h if not t.isdigit()}
    return len(h & p) / max(len(h), 1)


def hybrid_judgement(premise, hypothesis, nli_probs):
    """Combine the NLI probabilities with the numeric rule. Returns (label, reason)."""
    num = numeric_check(premise, hypothesis)
    nli_label = max(nli_probs, key=nli_probs.get)
    if num == "mismatch":
        return "contradiction", "numeric mismatch (same unit, different value)"
    if num == "match":
        # numbers agree: NLI 'contradiction' is often a formatting artefact (€11,904 vs 11,904 euros);
        # trust it only if the claim also flips the meaning (negation words)
        negation = re.search(r"\b(not|no|never|without|only|cannot|can't|free)\b", hypothesis.lower()) and \
                   not re.search(r"\b(not|no|never|without|only|cannot|can't|free)\b", premise.lower())
        if nli_label == "contradiction" and negation:
            return "contradiction", "numbers match but the claim negates the evidence"
        if content_overlap(premise, hypothesis) >= 0.4 or nli_label == "entailment":
            return "entailment", "numbers match and content overlaps"
        return "neutral", "numbers match but topic differs"
    return nli_label, f"NLI ({nli_probs[nli_label]:.2f})"
