"""
PART B: ADAPTIVE RETRIEVAL ENGINE

Three retrievers:
  1. BM25  (lexical, written from scratch)          -> exact terms, numbers, paragraph names (§16b)
  2. Dense (MiniLM sentence embeddings + cosine)    -> paraphrases, meaning
  3. Structured (entity / year / group / relation index built in Part A)
                                                    -> temporal and relationship-oriented queries
A router looks at the query and decides how much each retriever counts.
Results are combined with weighted Reciprocal Rank Fusion (RRF).

All indexes can be updated incrementally (new chunks are appended, nothing is rebuilt).
"""

import math
import re
import time
from collections import Counter, defaultdict

import numpy as np
from nltk.stem import SnowballStemmer

from src import config, ingest

INDEX_DIR = config.ROOT / "indexes"
EMB_FILE = INDEX_DIR / "embeddings.npy"
EMB_IDS_FILE = INDEX_DIR / "embedding_ids.txt"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ===========================================================================
# 1. BM25 FROM SCRATCH
# ===========================================================================
#
# score(q, d) = Σ_{t in q}  IDF(t) · tf(t,d)·(k1+1) / ( tf(t,d) + k1·(1 − b + b·|d|/avgdl) )
#
#   tf(t,d)  how often term t occurs in chunk d
#   |d|      length of chunk d (in tokens);  avgdl = average chunk length
#   k1       term-frequency saturation (1.2-2.0). The 2nd, 3rd ... occurrence adds less and less.
#   b        length normalisation (0 = none, 1 = full). Long chunks are not favoured just for being long.
#   IDF(t)   = ln( (N − df + 0.5) / (df + 0.5) + 1 )        (N chunks, df = chunks containing t)
#            rare terms ("sperrkonto", "16b") weigh much more than common ones ("student").
#            The "+1" inside the log (Lucene variant) keeps IDF positive even for very common terms.
#            variant="okapi" reproduces rank_bm25's BM25Okapi exactly (used to verify our code).

# Stopwords: removed for BM25 only. Negations are KEPT on purpose ("not", "no", "without"),
# because "students WITHOUT EU citizenship" must not match "students with EU citizenship" equally.
STOPWORDS = set("""a an the and or of to in on at for from by with as is are was were be been being this that these those
it its into about can could may might will would shall should do does did have has had you your we our they their
he she his her them i me my there here than then so if also any all such which who whom what when where how why
up out over under again further once only own same too very just both each few more most other some""".split())
_stemmer = SnowballStemmer("english")      # same stemmer family as in Lecture 2


def tokenize(text):
    """lowercase -> keep words, numbers, €/§ -> drop stopwords -> Snowball stem.
    Numbers like '11,904' become '11904' so '11.904' and '11,904' match."""
    text = text.lower()
    text = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)          # 11,904 -> 11904
    tokens = re.findall(r"§?\d+[a-z]?|[a-zäöüß€]+", text)
    return [_stemmer.stem(t) for t in tokens if t not in STOPWORDS and len(t) > 1 or t.isdigit()]


class BM25:
    def __init__(self, k1=1.5, b=0.75, variant="lucene"):
        self.k1, self.b, self.variant = k1, b, variant
        self.doc_tf = []            # list of Counter, one per chunk
        self.doc_len = []
        self.df = Counter()         # document frequency per term
        self.ids = []
        self._idf = None

    # --- indexing (also used for incremental updates) ---
    def add(self, ids, token_lists):
        for cid, toks in zip(ids, token_lists):
            tf = Counter(toks)
            self.ids.append(cid)
            self.doc_tf.append(tf)
            self.doc_len.append(len(toks))
            self.df.update(tf.keys())
        self._idf = None            # IDF depends on N and df -> recompute lazily (cheap: one pass over vocabulary)
        return self

    @property
    def N(self):
        return len(self.doc_tf)

    @property
    def avgdl(self):
        return sum(self.doc_len) / max(self.N, 1)

    def idf(self):
        if self._idf is None:
            N = self.N
            if self.variant == "okapi":                 # exactly like rank_bm25.BM25Okapi
                raw = {t: math.log(N - n + 0.5) - math.log(n + 0.5) for t, n in self.df.items()}
                eps = 0.25 * (sum(raw.values()) / len(raw))
                self._idf = {t: (v if v >= 0 else eps) for t, v in raw.items()}
            else:                                        # Lucene: always positive
                self._idf = {t: math.log((N - n + 0.5) / (n + 0.5) + 1) for t, n in self.df.items()}
        return self._idf

    def get_scores(self, query_tokens):
        idf, k1, b, avgdl = self.idf(), self.k1, self.b, self.avgdl
        scores = np.zeros(self.N)
        for t in query_tokens:
            if t not in idf:
                continue
            for i, tf in enumerate(self.doc_tf):
                f = tf.get(t, 0)
                if f:
                    scores[i] += idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * self.doc_len[i] / avgdl))
        return scores

    def explain(self, query_tokens, i):
        """Contribution of each query term to the score of chunk i (for the UI / the defence)."""
        idf, k1, b, avgdl = self.idf(), self.k1, self.b, self.avgdl
        out = {}
        for t in query_tokens:
            f = self.doc_tf[i].get(t, 0)
            if f and t in idf:
                out[t] = round(idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * self.doc_len[i] / avgdl)), 3)
        return out


# ===========================================================================
# 2. DENSE RETRIEVAL (MiniLM, as in the DenseRetrieval / RAG lectures)
# ===========================================================================

class DenseIndex:
    """Embeddings are L2-normalised, so cosine similarity = dot product.
    Exact search = one matrix-vector product (numpy). Approximate HNSW search (Chroma) is compared in Part G."""

    def __init__(self, model_name=DEFAULT_EMBEDDING_MODEL, encoder=None):
        self.model_name = model_name
        self._model = encoder                      # an object with .encode(list_of_texts) -> array (for tests)
        self.ids, self.emb = [], None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts, batch_size=32):
        e = np.asarray(self.model.encode(texts, batch_size=batch_size, show_progress_bar=False), dtype=np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)

    def add(self, ids, texts):
        new = self.encode(texts)
        self.ids.extend(ids)
        self.emb = new if self.emb is None else np.vstack([self.emb, new])
        return self

    def get_scores(self, query):
        q = self.encode([query])[0]
        return self.emb @ q

    def save(self):
        INDEX_DIR.mkdir(exist_ok=True)
        np.save(EMB_FILE, self.emb)
        EMB_IDS_FILE.write_text("\n".join(self.ids) + "\n" + f"#model={self.model_name}")

    def load(self):
        if not (EMB_FILE.exists() and EMB_IDS_FILE.exists()):
            return False
        lines = EMB_IDS_FILE.read_text().splitlines()
        if not lines or lines[-1] != f"#model={self.model_name}":
            return False                            # cached for a different model -> re-encode
        self.ids, self.emb = lines[:-1], np.load(EMB_FILE)
        return True


# ===========================================================================
# 3. STRUCTURED RETRIEVAL (entities, years, student groups, relations from Part A)
# ===========================================================================

GROUP_WORDS = {
    "non_eu": r"non[- ]?eu|third[- ]countr|outside (?:of )?the eu|international student|indian|from india|visa",
    "eu_eea": r"(?<!non-)(?<!non )\beu (?:citizen|student|national)|(?<!non-)\beu/eea|(?<!non-)\beea\b|european union",
    "swiss": r"swiss|switzerland",
}
TEMPORAL_WORDS = r"\b(current(?:ly)?|latest|now|today|still|this year|changed?|change|previous(?:ly)?|since|until|anymore|updated?|outdated|valid in)\b"


GENERIC_ORG_WORDS = {"university", "of", "the", "international", "business", "school", "office", "federal",
                     "in", "it", "make", "germany", "study", "curated", "facts", "table", "sources", "per", "row", "by"}

def org_aliases(org):
    """'SRH University' -> {'srh'}, 'University of Marburg' -> {'marburg'}, 'DAAD' -> {'daad'}"""
    words = re.findall(r"[a-zA-Z]+", org or "")
    return {w.lower() for w in words if w.lower() not in GENERIC_ORG_WORDS and len(w) > 2}


class StructuredIndex:
    def __init__(self):
        self.chunks = []
        self.rel_by_chunk = defaultdict(set)

    def add(self, chunks, relations):
        self.chunks.extend(chunks)
        for r in relations:
            self.rel_by_chunk[r["chunk_id"]].add(r["attribute"])
        return self

    @staticmethod
    def analyse_query(query):
        q = query.lower()
        attrs = [a for a, (kw, _) in ingest.ATTRIBUTES.items() if re.search(kw, q, re.I)]
        # in a QUESTION, "semester" alone does not mean the weekly work limit (it does in documents next to an hours value)
        if "work_hours_per_week" in attrs and not re.search(r"\bwork|\bjob|\bhours?\b", q):
            attrs.remove("work_hours_per_week")
        if "work_days_limit" in attrs and not re.search(r"\bwork|\bjob|\bdays?\b|internship", q):
            attrs.remove("work_days_limit")
        if re.search(r"how (?:many|long).*work|work.*(?:days|hours|limit)|allowed to work", q) and "work_days_limit" not in attrs:
            attrs.append("work_days_limit")
        if re.search(r"how much money|amount|proof of (?:funds|finan)", q) and "blocked_account_amount" not in attrs and "block" in q:
            attrs.append("blocked_account_amount")
        if "work_hours_per_week" in attrs and "work_days_limit" in attrs:     # a question asks about days OR hours
            if re.search(r"\bdays?\b", q) and not re.search(r"\bhours?\b", q):
                attrs.remove("work_hours_per_week")
            elif re.search(r"\bhours?\b", q) and not re.search(r"\bdays?\b", q):
                attrs.remove("work_days_limit")
        asks_cost = re.search(r"\bcost|\bfees?\b|how much|price|pay\b", q)
        if "residence permit" in q and asks_cost:          # "how much does a residence permit cost" asks the fee, not the deadline
            attrs = [a for a in attrs if a != "residence_permit_deadline"] + ["residence_permit_fee"]
        if re.search(r"\bvisa\b", q) and asks_cost and "visa_fee" not in attrs and "residence permit" not in q:
            attrs.append("visa_fee")
        attrs = list(dict.fromkeys(attrs))
        years = [int(y) for y in re.findall(r"\b(20\d{2})\b", q)]
        groups = [g for g, p in GROUP_WORDS.items() if re.search(p, q)]
        temporal = bool(years) or bool(re.search(TEMPORAL_WORDS, q))
        q_orgs = re.sub(r"srh(?: university)? heidelberg", "srh", q)        # "SRH Heidelberg" is SRH, not Heidelberg University
        org_words = set(re.findall(r"[a-z]+", q_orgs))
        return {"attributes": attrs, "years": years, "groups": groups, "temporal": temporal, "org_words": org_words}

    def get_scores(self, query, analysis=None):
        a = analysis or self.analyse_query(query)
        scores = np.zeros(len(self.chunks))
        latest = max((c.get("reference_year") or 0) for c in self.chunks) if self.chunks else 0
        for i, c in enumerate(self.chunks):
            s = 0.0
            s += 2.0 * len(self.rel_by_chunk[c["chunk_id"]] & set(a["attributes"]))       # chunk STATES the asked attribute
            if a["years"]:
                s += 1.0 * len(set(c.get("years", [])) & set(a["years"]))
            elif a["temporal"] and c.get("reference_year"):
                s += 0.5 * (1 - (latest - c["reference_year"]) / 5)                     # "current": prefer recent sources
            if a["groups"]:
                s += 0.5 * len(set(c.get("groups", [])) & set(a["groups"]))
            if org_aliases(c.get("organisation")) & a.get("org_words", set()):
                s += 1.0                                                                 # chunk comes from an organisation named in the query
            scores[i] = s
        return scores


# ===========================================================================
# 4. QUERY ROUTER (rules now; the fine-tuned intent classifier from Notebook 03 plugs in here)
# ===========================================================================

INTENTS = ["exact", "semantic", "temporal", "relationship", "multi_hop"]

def rule_based_intent(query):
    q = query.lower()
    if re.search(r"\b(and|also|both)\b.*\?|\bif\b.*\b(then|can|do|does|will)\b|\bwhat happens\b|, (?:and|but) ", q) and len(q.split()) > 12:
        return "multi_hop"
    if re.search(r"\b(compare|comparison|differ|difference|versus|vs\.?|between|same as|contradict|agree|disagree|conflict)\b", q):
        return "relationship"
    if re.search(r"\b20\d{2}\b", q) or re.search(TEMPORAL_WORDS, q):
        return "temporal"
    if re.search(r"\"[^\"]+\"|§|\bsection \d|\b\d{2,}\b|\b(sperrkonto|esmv|10er|aufenthg|campus-net|ausländerbehörde)\b", q):
        return "exact"
    return "semantic"


# weight of each retriever per intent (used in weighted RRF)
ROUTER_WEIGHTS = {
    "exact":        {"bm25": 1.0, "dense": 0.4, "structured": 0.3},
    "semantic":     {"bm25": 0.4, "dense": 1.0, "structured": 0.3},
    "temporal":     {"bm25": 0.6, "dense": 0.6, "structured": 1.0},
    "relationship": {"bm25": 0.6, "dense": 0.8, "structured": 1.0},
    "multi_hop":    {"bm25": 0.7, "dense": 1.0, "structured": 0.7},
}


# ===========================================================================
# 5. FUSION
# ===========================================================================

def to_ranks(scores):
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


WEAK_STRUCTURED_FACTOR = 0.3


def weighted_rrf(score_dict, weights, k=60):
    """RRF(d) = Σ_r  w_r / (k + rank_r(d)). Uses ranks only, so BM25 (0-25) and cosine (0-1)
    need no normalisation. Retrievers whose scores are all zero (no signal) are skipped."""
    total = None
    for name, s in score_dict.items():
        w = weights.get(name, 0)
        if w == 0 or not np.any(s > 0):
            continue
        part = w / (k + to_ranks(s))
        part[s <= 0] = 0                                   # a chunk with no match gets nothing from this retriever
        total = part if total is None else total + part
    return total if total is not None else np.zeros(len(next(iter(score_dict.values()))))


def min_max(s):
    s = np.asarray(s, dtype=float)
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


# ===========================================================================
# 6. THE SEARCH ENGINE (what the app and the evaluation use)
# ===========================================================================

STRATEGIES = ["adaptive", "hybrid_rrf", "hybrid_minmax", "bm25", "dense", "structured"]


class SearchEngine:
    def __init__(self, embedding_model=DEFAULT_EMBEDDING_MODEL, encoder=None, intent_fn=None, bm25_variant="lucene"):
        self.bm25 = BM25(variant=bm25_variant)
        self.dense = DenseIndex(embedding_model, encoder)
        self.structured = StructuredIndex()
        self.intent_fn = intent_fn or rule_based_intent
        self.chunks, self.by_id = [], {}

    # --- build / update ---
    def build(self, chunks=None, relations=None, use_cache=True):
        chunks = chunks if chunks is not None else ingest.load_jsonl(config.CHUNKS_FILE)
        relations = relations if relations is not None else _load_relations()
        chunks = [c for c in chunks if not c.get("duplicate_of")]       # duplicates are not searchable
        self.chunks, self.by_id = list(chunks), {c["chunk_id"]: c for c in chunks}
        ids = [c["chunk_id"] for c in chunks]
        self.bm25.add(ids, [tokenize(c["text"]) for c in chunks])
        cached = use_cache and self.dense.load() and self.dense.ids == ids
        if not cached:
            self.dense.ids, self.dense.emb = [], None
            self.dense.add(ids, [c["text"] for c in chunks])
            if use_cache:
                self.dense.save()
        self.structured.add(chunks, relations)
        return self

    def add_chunks(self, new_chunks, new_relations, save=True):
        """Incremental update: only the new chunks are tokenised and embedded."""
        new_chunks = [c for c in new_chunks if not c.get("duplicate_of")]
        if not new_chunks:
            return 0
        ids = [c["chunk_id"] for c in new_chunks]
        self.chunks.extend(new_chunks)
        self.by_id.update({c["chunk_id"]: c for c in new_chunks})
        self.bm25.add(ids, [tokenize(c["text"]) for c in new_chunks])
        self.dense.add(ids, [c["text"] for c in new_chunks])
        self.structured.add(new_chunks, new_relations)
        if save:
            self.dense.save()
        return len(new_chunks)

    # --- search ---
    def all_scores(self, query):
        analysis = self.structured.analyse_query(query)
        return {
            "bm25": self.bm25.get_scores(tokenize(query)),
            "dense": self.dense.get_scores(query),
            "structured": self.structured.get_scores(query, analysis),
        }, analysis

    def search(self, query, k=5, strategy="adaptive", alpha=0.5, filters=None):
        t0 = time.perf_counter()
        scores, analysis = self.all_scores(query)
        intent = self.intent_fn(query) if strategy == "adaptive" else None

        if strategy == "adaptive":
            weights = dict(ROUTER_WEIGHTS[intent])
            # The structured index is only precise when the question names an attribute (fee, work limit, ...)
            # or a year. Without one it only knows recency / organisation / group, which ranks many chunks
            # equally, so its vote is scaled down (found in the failure analysis after the corpus expansion).
            if not analysis["attributes"] and not analysis["years"]:
                weights["structured"] *= WEAK_STRUCTURED_FACTOR
            final = weighted_rrf(scores, weights)
        elif strategy == "hybrid_rrf":                      # fixed, equal weights (baseline for the router)
            weights = {"bm25": 1, "dense": 1, "structured": 0}
            final = weighted_rrf(scores, weights)
        elif strategy == "hybrid_minmax":                   # her alpha-fusion: alpha·dense + (1-alpha)·BM25
            weights = {"bm25": 1 - alpha, "dense": alpha, "structured": 0}
            final = alpha * min_max(scores["dense"]) + (1 - alpha) * min_max(scores["bm25"])
        elif strategy in ("bm25", "dense", "structured"):
            weights = {strategy: 1}
            final = scores[strategy].astype(float)
        else:
            raise ValueError(f"unknown strategy {strategy}")

        if filters:                                         # e.g. {"doc_type": "official"} or {"min_year": 2025}
            for i, c in enumerate(self.chunks):
                if filters.get("doc_type") and c.get("doc_type") != filters["doc_type"]:
                    final[i] = -1
                if filters.get("min_year") and (c.get("reference_year") or 0) < filters["min_year"]:
                    final[i] = -1

        order = np.argsort(-final, kind="stable")[:k]
        ranks = {name: to_ranks(s) for name, s in scores.items()}
        q_tokens = tokenize(query)
        results = []
        for pos in order:
            if final[pos] <= 0 and strategy != "dense":
                continue
            c = self.chunks[pos]
            results.append({
                "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "text": c["text"], "score": float(final[pos]),
                "organisation": c.get("organisation"), "url": c.get("url"), "doc_type": c.get("doc_type"),
                "reference_year": c.get("reference_year"), "page": c.get("page"),
                "ranks": {n: int(r[pos]) for n, r in ranks.items()},
                "bm25_terms": self.bm25.explain(q_tokens, pos),
            })
        return {"query": query, "strategy": strategy, "intent": intent, "weights": weights,
                "analysis": analysis, "results": results, "latency_ms": (time.perf_counter() - t0) * 1000}


def _load_relations():
    import csv
    if not config.RELATIONS_FILE.exists():
        return []
    with open(config.RELATIONS_FILE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
