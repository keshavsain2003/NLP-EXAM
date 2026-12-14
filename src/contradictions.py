"""
PART E: CONTRADICTION AND CONSISTENCY INTELLIGENCE

Two detectors:
  1. VALUE CONFLICTS (structured): the same attribute (e.g. work_days_limit) stated with different values.
     Uses the relation triples from Part A, so it looks at ALL sources in the collection, not only the
     retrieved chunks: the system *investigates* the attribute.
  2. TEXTUAL CONFLICTS (NLI): two evidence sentences from different sources that the hybrid NLI judges
     as contradicting, without a number explaining it (e.g. "Hiwi jobs count / do not count").

Every value conflict is classified (the exam asks to separate true from apparent contradictions):
  different_student_group : the values apply to different groups (EU vs non-EU)
  equivalent_units        : same fact in different units (€992 / month = €11,904 / year)
  different_period        : one value is explicitly tied to an earlier year
  likely_outdated         : an undated source disagrees with an explicitly dated newer value
  minority                : one document disagrees with two or more independent documents
  genuine                 : comparable sources disagree and nothing decides it
  genuine                 : same attribute, unit, group and period, and comparable authority -> real contradiction
"""

from collections import defaultdict

AUTHORITY = {"official": 3, "university": 2, "guide": 1}
UNIT_LABEL = {"eur_per_month": "€ per month", "eur_per_year": "€ per year", "eur_per_semester": "€ per semester",
              "eur": "€", "eur_per_hour": "€ per hour", "days": "full days per year", "half_days": "half days per year",
              "hours_per_week": "hours per week", "days_deadline": "days"}
ATTRIBUTE_LABEL = {
    "blocked_account_amount": "blocked account amount", "work_days_limit": "work limit (days per year)",
    "work_hours_per_week": "work limit during the semester (hours per week)", "health_insurance_cost": "health insurance cost",
    "tuition_fee": "tuition / semester fee", "enrolment_fee": "enrolment fee", "semester_ticket": "semester ticket price",
    "minimum_wage": "minimum wage", "minijob_limit": "minijob earnings limit", "residence_permit_deadline": "residence permit deadline",
    "registration_deadline": "deadline for registering your address", "visa_fee": "visa fee", "rent": "rent",
    "semester_contribution": "semester contribution (administration / student services)",
    "residence_permit_fee": "residence permit fee", "living_costs": "monthly living costs",
}


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _year(x):
    v = _f(x)
    return int(v) if v and v == v else None          # NaN-safe


def group_ok(row_group, wanted):
    if not wanted:
        return True
    g = set(str(row_group).split(","))
    return bool(g & set(wanted)) or g & {"unspecified", "all"}


def _resolve_plain_eur(rows):
    """A value written as plain '€992' has no unit. Assign it to the known unit of the same attribute whose
    typical value is closest (log scale): 992 -> per month (median 992), not per year (median 11,904)."""
    import math, statistics
    typical = defaultdict(list)
    for r in rows:
        v = _f(r["value"])
        if r["unit"].startswith("eur_") and v:
            typical[r["unit"]].append(v)
    med = {u: statistics.median(vs) for u, vs in typical.items()}
    out = []
    for r in rows:
        v = _f(r["value"])
        if r["unit"] == "eur" and v and med:
            r = dict(r, unit=min(med, key=lambda u: abs(math.log(v) - math.log(med[u]))), unit_inferred=True)
        out.append(r)
    return out


def collect_values(relations, attribute, groups=None):
    """All stated values of one attribute: {(unit, value): [source rows]}.
    The curated key_facts table is excluded: it repeats facts of other sources and would count them twice."""
    values = defaultdict(list)
    rows = [r for r in relations if r["attribute"] == attribute and r["doc_id"] != "key_facts"
            and str(r.get("is_range", "False")) not in ("True", "true", "1")]      # ranges ("€500-1,000") are estimates, not compared
    for r in _resolve_plain_eur(rows):
        if not group_ok(r.get("student_group"), groups):
            continue
        v = _f(r["value"])
        if not v:                                   # None or 0 (extraction artefact)
            continue
        values[(r["unit"], v)].append({
            "organisation": r.get("organisation"), "doc_type": r.get("doc_type") or "guide", "doc_id": r["doc_id"],
            "chunk_id": r["chunk_id"], "url": r.get("url"), "explicit_year": _year(r.get("year_in_sentence")),
            "reference_year": _year(r.get("reference_year")), "student_group": r.get("student_group"),
            "sentence": r.get("sentence"),
        })
    return values


CURRENT_FROM = 2025      # collection year 2026 minus one


def _strength(rows):
    """How much do we trust a value? Order of the criteria (changed in round 2, see the technical report):
    1. a recent year written IN THE SENTENCE next to the value ("since January 2026", year >= CURRENT_FROM): an
       explicit, recent date is the strongest evidence of being current;
    2. the number of independent documents that state it;
    3. the best authority (official > university > guide);
    4. the latest year found anywhere in the document (weak: an old page can mention a recent year and vice versa).
    In round 1 the document year came first; with more pages that made an old page that happens to mention "2017"
    beat three undated, current pages (registration deadline: 7 vs 14 days)."""
    explicit = max([r["explicit_year"] or 0 for r in rows])
    reference = max([r["reference_year"] or 0 for r in rows])
    current = explicit if explicit >= CURRENT_FROM else 0      # only a recent explicit date overrides the majority
    return (current, len({r["doc_id"] for r in rows}), max(AUTHORITY.get(r["doc_type"], 1) for r in rows), explicit, reference)


# fees and prices are set by each institution / landlord / city: different values between DIFFERENT institutions are expected
INSTITUTION_SPECIFIC = {"tuition_fee", "enrolment_fee", "semester_contribution", "semester_ticket", "rent", "living_costs"}


def classify_pair(pref_rows, other_rows, attribute=None):
    if attribute in INSTITUTION_SPECIFIC:
        po = {r["organisation"] for r in pref_rows}
        oo = {r["organisation"] for r in other_rows}
        if not (po & oo):
            return "different_institution", "fees and prices are set per institution / city, so different values are expected"
    pref_groups = {g for r in pref_rows for g in str(r["student_group"]).split(",")} - {"unspecified", "all"}
    oth_groups = {g for r in other_rows for g in str(r["student_group"]).split(",")} - {"unspecified", "all"}
    if pref_groups and oth_groups and not (pref_groups & oth_groups):
        return "different_student_group", f"applies to {', '.join(sorted(oth_groups))} instead of {', '.join(sorted(pref_groups))}"
    s_pref, s_oth = _strength(pref_rows), _strength(other_rows)
    if s_oth[3] and s_pref[3] and s_oth[3] < s_pref[3]:
        return "different_period", f"this is the value for {s_oth[3]}; the newest value ({s_pref[3]}) differs"
    if s_pref[0] and not s_oth[3]:
        return "likely_outdated", f"undated, while the preferred value is explicitly dated {s_pref[0]}"
    if s_pref[1] >= 2 and 2 * s_oth[1] <= s_pref[1]:
        return "minority", f"stated by {s_oth[1]} document(s) vs {s_pref[1]}"
    return "genuine", "comparable sources give different values; no date or majority decides it"


def find_value_conflicts(relations, attributes, groups=None):
    reports = []
    for attr in attributes:
        values = collect_values(relations, attr, groups)
        if not values:
            continue
        by_unit = defaultdict(dict)
        for (unit, v), rows in values.items():
            by_unit[unit][v] = rows

        # equivalent units: monthly x 12 == yearly (e.g. €992 / month and €11,904 / year)
        equivalences = []
        if "eur_per_month" in by_unit and "eur_per_year" in by_unit:
            for vm in by_unit["eur_per_month"]:
                for vy in by_unit["eur_per_year"]:
                    if abs(vm * 12 - vy) < 1:
                        equivalences.append(f"€{vm:,.0f} per month × 12 = €{vy:,.0f} per year (consistent)")

        for unit, vals in by_unit.items():
            ranked = sorted(vals.items(), key=lambda kv: _strength(kv[1]), reverse=True)
            preferred_value, pref_rows = ranked[0]
            entry = {
                "attribute": attr, "attribute_label": ATTRIBUTE_LABEL.get(attr, attr), "unit": unit,
                "unit_label": UNIT_LABEL.get(unit, unit),
                "preferred": {"value": preferred_value, "sources": pref_rows, "strength": _strength(pref_rows)},
                "others": [], "equivalences": equivalences,
                "official_source_states_value": any(AUTHORITY.get(r["doc_type"]) == 3 and r["doc_id"] != "key_facts"
                                                    for rows in vals.values() for r in rows),
            }
            pref_docs = {r["doc_id"] for r in pref_rows}
            for v, rows in ranked[1:]:
                pref_years = {r["explicit_year"] for r in pref_rows if r["explicit_year"]}
                other_years = {r["explicit_year"] for r in rows if r["explicit_year"]}
                if {r["doc_id"] for r in rows} <= pref_docs and not (other_years - pref_years):
                    continue        # the same document states both values (different conditions, e.g. "90 days without visa,
                                    # 90 or 180 days with visa"): not a conflict BETWEEN sources
                kind, why = classify_pair(pref_rows, rows, attr)
                entry["others"].append({"value": v, "sources": rows, "type": kind, "explanation": why,
                                        "strength": _strength(rows)})
            reports.append(entry)
    return reports


MAX_NLI_WORDS = 45


def find_text_conflicts(sentences, nli_model, max_pairs=20, threshold=0.9):
    """sentences: list of dicts with 'text', 'organisation', 'doc_id'. NLI on pairs from DIFFERENT documents."""
    from src import nli
    pairs, meta = [], []
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            a, b = sentences[i], sentences[j]
            if a["doc_id"] == b["doc_id"] or nli.content_overlap(a["text"], b["text"]) < 0.3:
                continue
            if max(len(a["text"].split()), len(b["text"].split())) > MAX_NLI_WORDS:
                # list / table fragments ("Prepare documents ▫ Pay the fees ▫ ...") are not one statement; NLI on them is noise
                continue
            pairs.append((a["text"], b["text"])); meta.append((a, b))
            if len(pairs) >= max_pairs:
                break
    if not pairs:
        return []
    out = []
    for (a, b), probs in zip(meta, nli_model.predict(pairs)):
        label, reason = nli.hybrid_judgement(a["text"], b["text"], probs)
        # numeric differences are already handled (and classified) by the value-conflict detector
        if label == "contradiction" and "numeric" not in reason and probs["contradiction"] >= threshold:
            out.append({"a": a, "b": b, "probability": round(probs["contradiction"], 3), "reason": reason})
    return out


def summarise_value_conflict(entry):
    """One readable line per conflict, used in the answer report."""
    p = entry["preferred"]
    lines = []
    for o in entry["others"]:
        srcs = ", ".join(sorted({s["organisation"] for s in o["sources"]}))
        psrcs = ", ".join(sorted({s["organisation"] for s in p["sources"]}))
        lines.append(f"{entry['attribute_label']}: {o['value']:g} {entry['unit_label']} ({srcs}) vs "
                     f"{p['value']:g} ({psrcs}) → {o['type'].replace('_', ' ')}: {o['explanation']}")
    return lines
