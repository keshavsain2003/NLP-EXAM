"""
PART A: INTELLIGENT DOCUMENT PROCESSING

Pipeline for every document:
  1. extract text (HTML / PDF / CSV / TXT)
  2. clean text
  3. split into sentences (spaCy) and build overlapping chunks
  4. detect exact and near-duplicate chunks (TF-IDF cosine)
  5. named entities: spaCy NER + our own regex NER for money, days, hours, years, laws, student groups
  6. relation extraction: (attribute, value, unit, year, student group) triples
  7. metadata: source, organisation, date fetched, reference year, language, topic
  8. document-type classification (TF-IDF + Logistic Regression)

New documents are processed one at a time and appended (add_document),
so nothing already processed has to be rebuilt.
"""

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter

import joblib
import numpy as np
import spacy
import trafilatura
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline

from src import config

_nlp = None

def get_nlp():
    """Load spaCy once (it is slow to load)."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


# ---------------------------------------------------------------------------
# STEP 1: text extraction for each format
# ---------------------------------------------------------------------------

def extract_pdf(path):
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        t = page.extract_text() or ""
        if t.strip():
            pages.append(f"[PAGE {i}]\n{t.strip()}")
    return "\n\n".join(pages)


def extract_html(path):
    html = open(path, encoding="utf-8", errors="ignore").read()
    return trafilatura.extract(html, include_tables=True, favor_recall=True) or ""


def extract_csv(path):
    """Each CSV row becomes one sentence, e.g. 'attribute: work_days_limit; value: 140; ...'."""
    lines = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("statement"):
                lines.append(row["statement"].strip())
            else:
                lines.append("; ".join(f"{k}: {v}" for k, v in row.items() if v))
    return "\n".join(lines)


def extract_text(path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path), "pdf"
    if suffix in (".html", ".htm"):
        return extract_html(path), "html"
    if suffix == ".csv":
        return extract_csv(path), "csv"
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="ignore"), "txt"
    raise ValueError(f"Unsupported format: {suffix}")


# ---------------------------------------------------------------------------
# STEP 2: cleaning
# ---------------------------------------------------------------------------

BOILERPLATE = re.compile(
    r"(cookie|accept all|privacy settings|newsletter|share this|follow us|skip to content|"
    r"all rights reserved|back to top)", re.I)

def clean_text(text):
    text = unicodedata.normalize("NFKC", text)           # unify characters like non-breaking spaces
    text = text.replace("–", "-").replace("—", "-")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        line = re.sub(r"^[#>*\-|\s]+", "", line)          # markdown bullets / headings from the HTML extractor
        line = re.sub(r"\|", " ; ", line)                 # table cells -> readable separators
        line = re.sub(r"(\s;\s)+", " ; ", line).strip(" ;")
        if len(line) < 3 or (len(line) < 80 and BOILERPLATE.search(line)):
            continue
        # browser "Save as PDF" header/footer: "12/13/26, 1:27 PM <title>" and the page URL
        if re.match(r"^\d{1,2}/\d{1,2}/\d{2}, \d{1,2}:\d{2}\s?(AM|PM)", line) or re.match(r"^https?://\S+$", line):
            continue
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# STEP 3: sentences and chunks
# ---------------------------------------------------------------------------

def split_sentences(text):
    """Returns a list of (sentence, page_number). Page numbers come from [PAGE n] markers in PDFs."""
    nlp = get_nlp()
    out, page = [], None
    for block in text.split("\n"):
        m = re.match(r"\[PAGE (\d+)\]", block)
        if m:
            page = int(m.group(1))
            continue
        # A line that ends without punctuation is usually a heading or table row: keep it as one unit
        doc = nlp.make_doc(block) if len(block) < 60 else nlp(block, disable=["ner", "lemmatizer"])
        sents = [block] if len(block) < 60 else [s.text.strip() for s in doc.sents]
        out.extend((s, page) for s in sents if s)
    return out


def make_chunks(sentences, chunk_words=config.CHUNK_WORDS, overlap=config.CHUNK_OVERLAP_SENTENCES):
    """Group sentences into chunks of about `chunk_words` words; repeat `overlap` sentences
    at the start of the next chunk so a fact split across two chunks is not lost."""
    chunks, current, count = [], [], 0
    for sent, page in sentences:
        n = len(sent.split())
        if current and count + n > chunk_words:
            chunks.append(current)
            current = current[-overlap:] if overlap else []
            count = sum(len(s.split()) for s, _ in current)
        current.append((sent, page))
        count += n
    if current:
        chunks.append(current)
    return [{"text": " ".join(s for s, _ in c),
             "page": next((p for _, p in c if p), None)} for c in chunks]


# ---------------------------------------------------------------------------
# STEP 5: regex NER (domain entities that spaCy misses or labels wrongly)
# ---------------------------------------------------------------------------

NUM = r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{2})?|\d+(?:[.,]\d{1,2})?"
REGEX_ENTITIES = {
    "MONEY_EUR": re.compile(rf"€\s?(?:{NUM})|(?:{NUM})\s?(?:€|euros?\b|EUR\b)|EUR\s?(?:{NUM})", re.I),
    "DAYS": re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s+(?:full\s+|working\s+|half[- ])?(?:working\s+)?days?\b|(?<![\d.])\d+\s+full\b(?=\s+or)", re.I),
    "HOURS_PER_WEEK": re.compile(r"\b\d+\s+hours?\s+(?:per|a|each)\s+week\b", re.I),
    "DEADLINE": re.compile(r"\bwithin (?:the first |a |one )?(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|fourteen)\s+)?(?:working )?(?:days?|weeks?)\b", re.I),
    "YEAR": re.compile(r"\b(?:19|20)\d{2}(?:/\d{2,4})?\b"),
    "SEMESTER": re.compile(r"\b(?:winter|summer)\s+semester(?:\s+\d{4}(?:/\d{2,4})?)?\b", re.I),
    "LAW": re.compile(r"(?:Section|§)\s?\d+[a-z]?(?:\s?(?:AufenthG|of the Residence Act))?", re.I),
    "STUDENT_GROUP": re.compile(r"(?:\bnon-EU\b|\bthird[- ]countr(?:y|ies)\b|\boutside (?:of )?the EU\b|"
                                r"\b(?:do not|don't|not) come from the EU\b|\bwithout EU(?:/EEA)? citizenship\b|"
                                r"\bfrom other countries\b|\bEU/EEA\b|\bEU nationals\b|\bEU citizens\b|\bEU/EWR\b|"
                                r"\bEEA\b|\bSwiss nationals\b|\bSwitzerland\b)", re.I),
}

WORD_NUMBERS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "fourteen": 14}

def deadline_days(text):
    """'within two weeks' -> 14 ; 'within the first ten days' -> 10 ; 'within a week' -> 7"""
    t = text.lower()
    m = re.search(r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|fourteen)\s+(?:working )?(day|week)", t)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else WORD_NUMBERS[m.group(1)]
        return float(n * (7 if m.group(2) == "week" else 1))
    if re.search(r"within (?:a|one) week", t):
        return 7.0
    return None


def to_number(s):
    """'11,904' -> 11904 ; '208,80' -> 208.8 ; '11.904' -> 11904 ; '13.90' -> 13.9"""
    s = re.sub(r"[^\d.,]", "", s)
    if re.fullmatch(r"\d{1,3}(,\d{3})+\.\d{2}", s):          # 1,500.00
        return float(s.replace(",", ""))
    if re.fullmatch(r"\d{1,3}(,\d{3})+", s):
        return float(s.replace(",", ""))
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d{2})?", s):
        return float(s.replace(".", "").replace(",", "."))
    if re.fullmatch(r"\d+,\d{1,2}", s):
        return float(s.replace(",", "."))
    try:
        return float(s)
    except ValueError:
        return None


def regex_entities(text):
    found = []
    for label, pattern in REGEX_ENTITIES.items():
        for m in pattern.finditer(text):
            found.append({"text": m.group(0), "label": label, "start": m.start(), "end": m.end()})
    return found


def spacy_entities(text):
    keep = {"ORG", "GPE", "LAW", "DATE", "MONEY", "NORP", "PERSON"}
    return [{"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char}
            for e in get_nlp()(text).ents if e.label_ in keep]


def normalise_group(text):
    t = text.lower()
    if any(k in t for k in ["non-eu", "third", "outside the eu", "outside of the eu", "not come from",
                            "don't come from", "without eu", "other countries"]):
        return "non_eu"
    if "swiss" in t or "switzerland" in t:
        return "swiss"
    if "eu" in t or "eea" in t or "ewr" in t:
        return "eu_eea"
    return None


# ---------------------------------------------------------------------------
# STEP 6: relation extraction (attribute -> value)
# ---------------------------------------------------------------------------

# attribute name -> (keywords that must appear in the sentence, entity type that holds the value)
ATTRIBUTES = {
    "blocked_account_amount": (r"blocked (?:bank )?account|sperrkonto|proof of (?:funds|financial)|financial (?:means|resources)", "MONEY_EUR"),
    "work_days_limit":        (r"\bwork", "DAYS"),
    "work_hours_per_week":    (r"\bwork|lecture period|semester", "HOURS_PER_WEEK"),
    "health_insurance_cost":  (r"insurance", "MONEY_EUR"),
    "tuition_fee":            (r"tuition|per semester|semester fee", "MONEY_EUR"),
    "enrolment_fee":          (r"enrol?ment fee|registration fee|application fee", "MONEY_EUR"),
    "semester_ticket":        (r"ticket|public transport", "MONEY_EUR"),
    "minimum_wage":           (r"minimum wage", "MONEY_EUR"),
    "minijob_limit":          (r"minijob|mini-job", "MONEY_EUR"),
    "residence_permit_deadline": (r"residence permit", "DAYS"),
    # added with the dataset extension (housing, registration, visa, costs)
    "registration_deadline":  (r"regist(?:er|ration)|anmeldung|b(?:ü|ue)rgeramt|citizens?['’]? (?:office|centre)|place of residence", "DEADLINE"),
    "visa_fee":               (r"visa (?:application )?fees?|pay the visa fees", "MONEY_EUR"),
    "residence_permit_fee":   (r"fees may add up|new residence permit|extension of a residence permit|residence ordinance", "MONEY_EUR"),
    "living_costs":           (r"living (?:costs|expenses)|cost of living|need €?\d|budget", "MONEY_EUR"),
    "rent":                   (r"\brent\b|rental|accommodation|room|flat|housing", "MONEY_EUR"),
    "semester_contribution":  (r"semester (?:contribution|fee)|administration fee|student services|social fee|studierendenwerk|studentenwerk", "MONEY_EUR"),
    # not facts we track: a value next to one of these labels is NOT linked to a tracked attribute
    "_other":                 (r"groceries|food|broadcasting|gez|mobile|phone|internet|income|earn|deposit|excess|leisure|gym|books|materials|\bprivate (?:health )?insurance", "MONEY_EUR"),
}

def value_unit(entity_text, sentence, end_pos):
    after = sentence[end_pos:end_pos + 25].lower()
    t = entity_text.lower()
    if "half" in t:
        return "half_days"
    if "day" in t or re.search(r"\bfull\b", t):
        return "days"
    if "hour" in t:
        return "hours_per_week"
    if re.match(r"\s*(?:per|a|/)\s*month|\s*monthly", after):
        return "eur_per_month"
    if re.match(r"\s*(?:per|a|/)\s*semester", after):
        return "eur_per_semester"
    if re.match(r"\s*(?:per|a|/)\s*year|\s*(?:total|annually)", after):
        return "eur_per_year"
    if re.match(r"\s*(?:per|an|/)\s*hour", after):
        return "eur_per_hour"
    return "eur"


MAX_KEYWORD_BEFORE = 90   # characters a keyword may stand before the value
MAX_KEYWORD_AFTER = 25    # ... or after it (e.g. "€5500 per semester")

def _nearest_attribute(text, ent, value_type):
    """Link a value to the attribute keyword closest to it. Keywords after the value
    count 3x the distance, because in English the noun usually comes first."""
    best, best_d = None, 10**9
    for attr, (keywords, vtype) in ATTRIBUTES.items():
        if vtype != value_type:
            continue
        for m in re.finditer(keywords, text, re.I):
            if m.end() <= ent["start"]:
                d = ent["start"] - m.end()
                if d > MAX_KEYWORD_BEFORE:
                    continue
                if re.search(r"[A-Za-z]{3,}[A-Za-z ()/-]{0,30}:\s", text[m.end():ent["start"]]) and attr != "_other":
                    continue                                   # another "Label:" stands between keyword and value
            elif m.start() >= ent["end"]:
                d = (m.start() - ent["end"]) * 3 + 1      # +1: on a tie the keyword BEFORE wins
                # deadlines are often written first: "Within the first ten days ..., you have to register"
                limit = 120 * 3 if value_type == "DEADLINE" else MAX_KEYWORD_AFTER * 3
                if d > limit:
                    continue
            else:
                d = 0
            if d < best_d:
                best, best_d = attr, d
    return best


def extract_relations(sentence, doc_year, context=""):
    """Find (attribute, value) pairs in one sentence. `context` is the previous sentence or
    heading, used only to find the attribute keyword (e.g. heading 'Blocked account amount')."""
    offset = len(context) + 1 if context else 0
    text = (context + " " + sentence) if context else sentence
    ents = [e for e in regex_entities(text) if e["start"] >= offset]        # values only from this sentence
    years = [e for e in ents if e["label"] == "YEAR"]
    groups = [e for e in ents if e["label"] == "STUDENT_GROUP"]
    sentence_groups = sorted({normalise_group(g["text"]) for g in groups} - {None})
    rels = []
    money = sorted([e for e in ents if e["label"] == "MONEY_EUR"], key=lambda e: e["start"])
    in_range = set()
    for a, b in zip(money, money[1:]):
        if re.fullmatch(r"\s*(?:-|–|to|and)\s*", text[a["end"]:b["start"]], re.I):
            in_range.update({a["start"], b["start"]})
    # "€141-146" (second number without currency sign) and "between 125 and 150 euros"
    for m in re.finditer(r"(?:€\s?(\d[\d.,]*)\s*(?:-|–)\s*€?\s?(\d[\d.,]*))|(?:(\d[\d.,]*)\s*(?:-|–|to|and)\s*(?:€\s?)?(\d[\d.,]*)\s*(?:€|euros?|EUR))", text, re.I):
        for e in money:
            if e["start"] <= m.start(1) < e["end"] or e["start"] <= m.start(2) < e["end"] or m.start() <= e["start"] < m.end():
                in_range.add(e["start"])
    for e in ents:
        if e["label"] not in ("MONEY_EUR", "DAYS", "HOURS_PER_WEEK", "DEADLINE"):
            continue
        attr = _nearest_attribute(text, e, e["label"])
        if attr is None or attr == "_other":
            continue
        if e["label"] == "DEADLINE":
            value, unit = deadline_days(e["text"]), "days_deadline"
            if value is None:
                continue
        else:
            value = to_number(re.search(r"\d[\d.,]*", e["text"]).group(0))
            unit = value_unit(e["text"], text, e["end"])
        if attr == "tuition_fee" and value and value < 400 and unit in ("eur", "eur_per_semester"):
            attr = "semester_contribution"      # small "semester fees" (≈ 150-350 €) are administration / student-services fees, not tuition
        if attr == "residence_permit_deadline" and "within" not in text[max(0, e["start"] - 20):e["start"]].lower():
            continue
        if attr == "work_days_limit" and (unit not in ("days", "half_days")
                                          or re.match(r"\s*(?:per|a) week", text[e["end"]:e["end"] + 12], re.I)
                                          or "social security" in text.lower()):
            continue
        # year: the closest year written BEFORE the value in the same sentence (table rows: "2023 ; €934")
        prev_years = [y for y in years if y["end"] <= e["start"]]
        year = int(prev_years[-1]["text"][:4]) if prev_years else None
        # group: a group mentioned shortly before the value, otherwise all groups in the sentence
        near = [normalise_group(g["text"]) for g in groups if 0 <= e["start"] - g["end"] <= 80]
        # a negated phrase ("do not come from the EU, EEA or Switzerland") decides the group
        group = ("non_eu" if "non_eu" in near else near[-1]) if near else (",".join(sentence_groups) or "unspecified")
        rels.append({
            "attribute": attr, "value": value, "unit": unit, "value_text": e["text"],
            "year_in_sentence": year,
            "reference_year": year or doc_year,
            "student_group": group or "unspecified",
            "is_range": e["start"] in in_range,
            "sentence": sentence,
        })
    return rels


# ---------------------------------------------------------------------------
# STEP 7: document-level metadata
# ---------------------------------------------------------------------------

GERMAN_STOPWORDS = {"der", "die", "das", "und", "ist", "nicht", "mit", "für", "von", "auf", "sie", "ein", "eine", "werden"}
ENGLISH_STOPWORDS = {"the", "and", "is", "not", "with", "for", "of", "on", "you", "a", "an", "to", "are"}

def detect_language(text):
    words = re.findall(r"[a-zäöüß]+", text.lower())
    de = sum(w in GERMAN_STOPWORDS for w in words)
    en = sum(w in ENGLISH_STOPWORDS for w in words)
    return "de" if de > en else "en"


def reference_year(text, fetched_year=config.COLLECTION_YEAR):
    """The latest year a document talks about (not in the future). Used as its 'reporting period'."""
    years = [int(y[:4]) for y in REGEX_ENTITIES["YEAR"].findall(text)]
    years = [y for y in years if 2000 <= y <= fetched_year]
    return max(years) if years else None


TOPIC_KEYWORDS = {
    "visa_residence": r"visa|residence permit|aufenthalt|foreigners|immigration",
    "work": r"\bwork|job|employment|internship|working days",
    "finance": r"blocked account|sperrkonto|fee|tuition|€|euro|funds|cost",
    "health_insurance": r"health insurance|insurance",
    "admission_enrolment": r"admission|enrol|application|matriculation|certificate|language requirement",
}

def topic_tags(text):
    scores = {t: len(re.findall(p, text, re.I)) for t, p in TOPIC_KEYWORDS.items()}
    return [t for t, s in sorted(scores.items(), key=lambda x: -x[1]) if s > 0][:2]


# ---------------------------------------------------------------------------
# STEP 8: document-type classifier
# ---------------------------------------------------------------------------

DOC_TYPE_MAP = {"government": "official", "regulation": "official",
                "university": "university", "university_blog": "guide", "commercial": "guide",
                "curated": "official"}

def train_doc_classifier(chunks):
    texts = [c["text"] for c in chunks if c.get("doc_type") and not c.get("duplicate_of")]
    labels = [c["doc_type"] for c in chunks if c.get("doc_type") and not c.get("duplicate_of")]
    clf = make_pipeline(TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1, stop_words="english"),
                        LogisticRegression(max_iter=2000, class_weight="balanced"))
    clf.fit(texts, labels)
    return clf


def classify_document(clf, chunk_texts):
    """Classify each chunk, then let the chunks vote (majority) for the whole document."""
    preds = clf.predict(chunk_texts)
    probs = clf.predict_proba(chunk_texts).mean(axis=0)
    label = Counter(preds).most_common(1)[0][0]
    return str(label), {str(k): round(float(v), 3) for k, v in zip(clf.classes_, probs)}


# ---------------------------------------------------------------------------
# Processing one document (used for the initial build and for uploads)
# ---------------------------------------------------------------------------

def process_document(doc_id, text, meta, chunk_words=None):
    text = clean_text(text)
    sentences = split_sentences(text)
    chunks = make_chunks(sentences, chunk_words or config.CHUNK_WORDS)
    ref_year = reference_year(text)
    doc = {
        "doc_id": doc_id, **meta,
        "n_characters": len(text), "n_sentences": len(sentences), "n_chunks": len(chunks),
        "language": detect_language(text), "reference_year": ref_year,
        "topics": topic_tags(text),
    }
    out_chunks, relations = [], []
    for i, ch in enumerate(chunks):
        cid = f"{doc_id}::{i:03d}"
        ents = spacy_entities(ch["text"]) + regex_entities(ch["text"])
        out_chunks.append({
            "chunk_id": cid, "doc_id": doc_id, "position": i, "page": ch["page"], "text": ch["text"],
            "n_words": len(ch["text"].split()), "entities": ents,
            "years": sorted({int(e["text"][:4]) for e in ents if e["label"] == "YEAR"}),
            "groups": sorted({g for e in ents if e["label"] == "STUDENT_GROUP" for g in [normalise_group(e["text"])] if g}),
            "topics": topic_tags(ch["text"]),
            "doc_type": meta.get("doc_type"), "organisation": meta.get("organisation"),
            "url": meta.get("url"), "fetched_at": meta.get("fetched_at"), "reference_year": ref_year,
            "hash": hashlib.md5(re.sub(r"\W+", "", ch["text"].lower()).encode()).hexdigest(),
            "duplicate_of": None,
        })
        sents = [s.text for s in get_nlp()(ch["text"], disable=["ner", "lemmatizer"]).sents]
        for k, sent in enumerate(sents):
            for r in extract_relations(sent, ref_year, context=sents[k - 1] if k > 0 else ""):
                relations.append({"chunk_id": cid, "doc_id": doc_id, "organisation": meta.get("organisation"),
                                  "doc_type": meta.get("doc_type"), "url": meta.get("url"), **r})
    return doc, out_chunks, relations


def mark_duplicates(chunks, existing=None, threshold=config.NEAR_DUPLICATE_THRESHOLD):
    """Exact duplicates via hash, near-duplicates via TF-IDF cosine similarity.
    `existing` = chunks already in the store (for incremental uploads)."""
    existing = existing or []
    pool = [c for c in existing if not c.get("duplicate_of")]
    seen_hash = {c["hash"]: c["chunk_id"] for c in pool}
    dup_rows = []

    for c in chunks:
        if c["hash"] in seen_hash:
            c["duplicate_of"] = seen_hash[c["hash"]]
            dup_rows.append((c["chunk_id"], c["duplicate_of"], 1.0, "exact"))
        else:
            seen_hash[c["hash"]] = c["chunk_id"]

    candidates = pool + [c for c in chunks if not c["duplicate_of"]]
    if len(candidates) < 2:
        return dup_rows
    tfidf = TfidfVectorizer(sublinear_tf=True).fit_transform([c["text"] for c in candidates])
    sim = cosine_similarity(tfidf)
    n_old = len(pool)
    kept = set(range(n_old))                       # old chunks are always kept
    for i in range(n_old, len(candidates)):
        best_j, best_s = None, 0.0
        for j in kept:
            if sim[i, j] > best_s:
                best_j, best_s = j, sim[i, j]
        if best_j is not None and best_s >= threshold:
            candidates[i]["duplicate_of"] = candidates[best_j]["chunk_id"]
            dup_rows.append((candidates[i]["chunk_id"], candidates[best_j]["chunk_id"], round(float(best_s), 3), "near"))
        else:
            kept.add(i)
    return dup_rows


# ---------------------------------------------------------------------------
# Store (JSON lines on disk) and incremental addition
# ---------------------------------------------------------------------------

def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def append_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_csv(path, rows, fieldnames):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


RELATION_FIELDS = ["chunk_id", "doc_id", "organisation", "doc_type", "url", "attribute", "value", "unit",
                   "value_text", "year_in_sentence", "reference_year", "student_group", "is_range", "sentence"]


def add_document(path, organisation="Uploaded by user", url=None, doc_type=None):
    """INCREMENTAL ADDITION: process one new file and append it to the store.
    Nothing already stored is recomputed. If doc_type is unknown, the classifier predicts it."""
    from datetime import datetime, timezone
    text, fmt = extract_text(path)
    doc_id = re.sub(r"\W+", "_", path.stem.lower())[:50]
    existing_docs = {d["doc_id"] for d in load_jsonl(config.DOCS_FILE)}
    if doc_id in existing_docs:
        doc_id = f"{doc_id}_{len(existing_docs)}"
    meta = {"url": url or f"upload://{path.name}", "organisation": organisation, "source_type": "uploaded",
            "format": fmt, "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "collection": "manual_upload", "doc_type": doc_type}
    doc, chunks, relations = process_document(doc_id, text, meta)

    if doc_type is None and config.DOC_CLASSIFIER_FILE.exists() and chunks:
        clf = joblib.load(config.DOC_CLASSIFIER_FILE)
        label, probs = classify_document(clf, [c["text"] for c in chunks])
        doc["doc_type"], doc["doc_type_probs"], doc["doc_type_predicted"] = label, probs, True
        for c in chunks:
            c["doc_type"] = label
        for r in relations:
            r["doc_type"] = label

    dups = mark_duplicates(chunks, existing=load_jsonl(config.CHUNKS_FILE))
    append_jsonl(config.DOCS_FILE, [doc])
    append_jsonl(config.CHUNKS_FILE, chunks)
    append_csv(config.RELATIONS_FILE, relations, RELATION_FIELDS)
    append_csv(config.DUPLICATES_FILE, [dict(zip(["chunk_id", "duplicate_of", "similarity", "kind"], d)) for d in dups],
               ["chunk_id", "duplicate_of", "similarity", "kind"])
    return doc, chunks, relations, dups


# ---------------------------------------------------------------------------
# Full initial build from the scraped collection
# ---------------------------------------------------------------------------

def collection_inputs():
    """Yields (doc_id, path_or_text, meta) for every usable source:
    scraped text files, PDFs saved manually from the browser, and curated CSV files."""
    with open(config.METADATA_CSV, newline="", encoding="utf-8") as f:
        meta_rows = {r["source_id"]: r for r in csv.DictReader(f)}

    for sid, m in meta_rows.items():
        base = {"url": m["url"], "organisation": m["organisation"], "source_type": m["source_type"],
                "topic_hint": m["topic"], "fetched_at": m["fetched_at"],
                "doc_type": DOC_TYPE_MAP.get(m["source_type"], "guide")}
        manual_pdf = config.RAW_DIR / f"{sid}.pdf"
        if m["status"] == "ok":
            raw_pdf = m["format"] == "pdf"
            yield sid, (config.TEXT_DIR / f"{sid}.txt").read_text(encoding="utf-8"), \
                {**base, "format": "pdf" if raw_pdf else "html", "collection": "scraped"}
        elif manual_pdf.exists():
            yield sid, extract_pdf(manual_pdf), {**base, "format": "pdf", "collection": "manual_browser_pdf",
                                                 "fetched_at": "saved manually (see README)"}

    for csv_path in sorted(config.STRUCTURED_DIR.glob("*.csv")):
        yield csv_path.stem, extract_csv(csv_path), {
            "url": f"file://data/structured/{csv_path.name}", "organisation": "Curated facts table (sources per row)",
            "source_type": "curated", "topic_hint": "mixed", "fetched_at": "curated 2026-12-13",
            "doc_type": "official", "format": "csv", "collection": "curated_csv"}


def build_in_memory(chunk_words, overlap=config.CHUNK_OVERLAP_SENTENCES):
    """Same processing as build_all() but nothing is written to disk (used for the chunk-size experiment)."""
    old = config.CHUNK_OVERLAP_SENTENCES
    all_chunks, all_rels = [], []
    for doc_id, text, meta in collection_inputs():
        _, chunks, rels = process_document(doc_id, text, meta, chunk_words=chunk_words)
        all_chunks.extend(chunks); all_rels.extend(rels)
    mark_duplicates(all_chunks)
    return all_chunks, all_rels


def build_all(verbose=True):
    """Process the whole collection from scratch (only needed once)."""
    for p in [config.DOCS_FILE, config.CHUNKS_FILE, config.RELATIONS_FILE, config.DUPLICATES_FILE]:
        if p.exists():
            p.unlink()
    all_docs, all_chunks, all_rels = [], [], []
    for doc_id, text, meta in collection_inputs():
        doc, chunks, rels = process_document(doc_id, text, meta)
        all_docs.append(doc); all_chunks.extend(chunks); all_rels.extend(rels)
        if verbose:
            print(f"{doc_id:<28} {meta['format']:<5} {doc['n_chunks']:>3} chunks  {len(rels):>3} relations  "
                  f"year={doc['reference_year']}  lang={doc['language']}")

    dups = mark_duplicates(all_chunks)
    append_jsonl(config.DOCS_FILE, all_docs)
    append_jsonl(config.CHUNKS_FILE, all_chunks)
    append_csv(config.RELATIONS_FILE, all_rels, RELATION_FIELDS)
    append_csv(config.DUPLICATES_FILE, [dict(zip(["chunk_id", "duplicate_of", "similarity", "kind"], d)) for d in dups],
               ["chunk_id", "duplicate_of", "similarity", "kind"])

    clf = train_doc_classifier(all_chunks)
    joblib.dump(clf, config.DOC_CLASSIFIER_FILE)
    return all_docs, all_chunks, all_rels, dups
