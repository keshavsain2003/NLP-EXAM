"""
PART F: SELF-VERIFICATION AND UNCERTAINTY

The LLM only DRAFTS an answer. We do not trust it:
  1. split the draft into claims (sentences)
  2. check every claim against every evidence sentence with the hybrid judge (NLI + numeric rule, Part C)
       supported    : at least one evidence sentence entails the claim
       contradicted : evidence contradicts it and nothing supports it
       unsupported  : neither (the LLM added something that is not in the evidence)
  3. citations are attached BY THE VERIFIER (best supporting sentence), not taken from the LLM
  4. decision:  answer  /  retrieve again (once, wider search)  /  abstain

Why not ask the LLM "are you sure?" -> the exam excludes it, and a model checking itself shares its own blind spots.
"""

import re

import numpy as np

from src import nli

DEFAULT_LLM = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM_PROMPT = (
    "You are a careful assistant for international students in Germany. Write a short answer (2-4 sentences) "
    "to the question using the evidence below. Put the evidence number in brackets after each sentence, e.g. [1]. "
    "Only use facts from the evidence. If the sources give different numbers, mention both and say which source "
    "says what. Name organisations, never write the word 'evidence'. "
    "Only if no evidence is relevant, answer exactly: Not found in the documents."
)


class Generator:
    """Small instruction-tuned LLM (Qwen2.5). 1.5B by default: the 0.5B model from class answered
    'Not found' even when the evidence contained the answer (Notebook 04)."""

    def __init__(self, model_name=DEFAULT_LLM):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name = model_name
        if torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.float16
        elif torch.cuda.is_available():
            self.device, dtype = "cuda", torch.float16
        else:
            self.device, dtype = "cpu", torch.bfloat16
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, low_cpu_mem_usage=True).to(self.device).eval()

    def chat(self, system, user, max_new_tokens=160):
        import torch
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        inp = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1)
        return self.tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def answer(self, question, evidence_sentences):
        ev = "\n".join(f"[{i}] {s['organisation']}{' (' + str(s['year']) + ')' if s.get('year') else ''}: {s['text']}"
                       for i, s in enumerate(evidence_sentences, start=1))
        return self.chat(SYSTEM_PROMPT, f"Evidence:\n{ev}\n\nQuestion: {question}\nAnswer:")

    def decompose(self, question):
        text = self.chat("Split the user's question into 2 or 3 simple, self-contained sub-questions. "
                         "Write one sub-question per line and nothing else.", question, max_new_tokens=80)
        return [re.sub(r"^\s*(?:\d+[.)]|-)\s*", "", l).strip() for l in text.splitlines() if l.strip().endswith("?")]


def extractive_answer(evidence_sentences, sub_questions, n=1):
    """Fallback / baseline without an LLM: the best evidence sentence for each sub-question."""
    picked, seen = [], set()
    for sq in range(len(sub_questions)):
        cands = sorted([s for s in evidence_sentences if s.get("sub_q") == sq and not s["text"].rstrip().endswith("?")],
                       key=lambda s: -s["similarity"])
        for s in cands[:n]:
            if s["text"] not in seen:
                seen.add(s["text"]); picked.append(s["text"])
    return " ".join(picked)


# ---------------------------------------------------------------------------
# claim verification
# ---------------------------------------------------------------------------

def split_claims(answer):
    answer = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", answer)                 # drop the LLM's own citations
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9€§])", answer.strip())
    return [p.strip() for p in parts if len(p.split()) >= 4 and "not found in the documents" not in p.lower()]


def verify_claims(claims, evidence_sentences, nli_model):
    """Returns one record per claim with status, best evidence (index into evidence_sentences) and reason."""
    if not claims:
        return []
    pairs, index = [], []
    for ci, c in enumerate(claims):
        for ei, e in enumerate(evidence_sentences):
            pairs.append((e["text"], c)); index.append((ci, ei))
    probs = nli_model.predict(pairs)
    records = [{"claim": c, "status": "unsupported", "evidence": None, "score": 0.0, "reason": "no evidence sentence entails it",
                "contradicted_by": None} for c in claims]
    for (ci, ei), p in zip(index, probs):
        label, reason = nli.hybrid_judgement(evidence_sentences[ei]["text"], claims[ci], p)
        rec = records[ci]
        if label == "entailment":
            score = p["entailment"] + (0.5 if "numbers match" in reason else 0)
            if rec["status"] != "supported" or score > rec["score"]:
                rec.update(status="supported", evidence=ei, score=score, reason=reason)
        elif label == "contradiction" and rec["status"] != "supported":
            rec.update(status="contradicted", contradicted_by=ei, reason=reason)
    return records


def coverage(sub_questions, evidence_sentences, threshold=0.45):
    """A sub-question counts as covered if some evidence sentence is semantically close to it."""
    cov = []
    for i, _ in enumerate(sub_questions):
        sims = [s["similarity"] for s in evidence_sentences if s.get("sub_q") == i]
        cov.append(bool(sims) and max(sims) >= threshold)
    return cov


def decide(records, cov, attempt):
    n = len(records)
    supported = sum(r["status"] == "supported" for r in records)
    ratio = supported / n if n else 0.0
    if n and ratio >= 0.5 and any(cov):
        return "answer", ratio
    if attempt == 1:
        return "retrieve_again", ratio
    return ("answer_partial" if supported else "abstain"), ratio
