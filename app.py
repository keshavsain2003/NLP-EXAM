"""
International Student Rules Investigator: demo app

Run:   streamlit run app.py

Two views:
  • "Ask like a friend": a chat for someone from outside Europe who wants to study in Germany / Heidelberg.
    Questions follow the student journey; short follow-ups ("and how much does it cost?") use the previous question as context.
  • "Expert view": settings, the full five-part report, retrieval-strategy comparison, upload, reasoning trace.
"""

import re
import time

import pandas as pd
import streamlit as st

from src import config, retrieval as R

st.set_page_config(page_title="International Student Rules Investigator", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading models (search indexes, intent classifier, NLI, Qwen)… first start takes about a minute")
def load_investigator(use_llm):
    from src.pipeline import Investigator
    return Investigator(use_llm=use_llm)


JOURNEY = {
    "1 · Before applying": [
        "What do I need to study at SRH Heidelberg as an international student?",
        "Which English test scores does SRH accept?",
        "How much are the tuition fees for non-EU students?",
        "What are the steps of the SRH application process?",
    ],
    "2 · Money": [
        "How much money do I need in my blocked account in 2026?",
        "What is a Sperrkonto and how does it work?",
        "How much does it cost to live in Germany as a student per month?",
        "How much does student health insurance cost?",
    ],
    "3 · Visa": [
        "Do I need a visa to study in Germany and how do I apply?",
        "How much is the visa fee?",
        "Can I enter Germany with a tourist visa and change it later?",
        "Do I need health insurance for the visa and for enrolment?",
    ],
    "4 · Arriving in Heidelberg": [
        "When do I have to register my address after arriving?",
        "When do I have to apply for my residence permit?",
        "How do I find accommodation in Heidelberg?",
        "How do I get from Frankfurt Airport to Heidelberg?",
    ],
    "5 · Working while studying": [
        "How many days can a non-EU student work per year?",
        "Does a student assistant job count towards the 140 days?",
        "How many hours per week can I work during the semester?",
        "Can I work as a freelancer, and do the sources agree?",
    ],
    "6 · After graduation": [
        "What can I do after graduation if I want to look for a job in Germany?",
        "Can I travel to other Schengen countries with my residence permit?",
    ],
}

FOLLOW_UP = re.compile(r"^(and|also|what about|how about|plus|but|so|then|ok|okay)\b|^(how much|when|where|why|is it|does it|do i)\b.{0,25}\??$", re.I)


def contextualise(question, history):
    """Short follow-ups ("and how much does it cost?") are combined with the previous user question."""
    prev = next((m["content"] for m in reversed(history) if m["role"] == "user"), None)
    if prev and (FOLLOW_UP.search(question.strip()) or len(question.split()) <= 4):
        return f"{prev.rstrip('?')} — {question}", True
    return question, False


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🎓 Student journey")
st.sidebar.caption("Click a question, or type your own in the chat.")
for stage, qs in JOURNEY.items():
    with st.sidebar.expander(stage, expanded=stage.startswith("1")):
        for q in qs:
            if st.button(q, key=f"j_{q}", width="stretch"):
                st.session_state.pending = q

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Settings")
load_llm = st.sidebar.checkbox("Use the LLM (Qwen 1.5B) to write answers", value=True,
                               help="Off = the answer quotes the best source sentences (faster, cannot abstain).")
inv = load_investigator(load_llm)
strategy = st.sidebar.selectbox("Retrieval strategy", R.STRATEGIES, index=0)
k = st.sidebar.slider("Chunks per sub-question (k)", 2, 10, 4)
multi_step = st.sidebar.checkbox("Multi-step reasoning (Part D)", value=True)
use_verifier = st.sidebar.checkbox("Self-verification (Part F)", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("📄 Add a document")
up = st.sidebar.file_uploader("PDF, HTML, TXT or CSV", type=["pdf", "html", "htm", "txt", "csv"])
org = st.sidebar.text_input("Organisation / source name", value="Uploaded by user")
if up is not None and st.sidebar.button("Add to the collection"):
    path = config.UPLOAD_DIR / up.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(up.getvalue())
    t0 = time.time()
    doc, n, rels, dups = inv.add_uploaded(path, organisation=org)
    st.sidebar.success(f"Added '{doc['doc_id']}': {n} new chunks, {len(rels)} facts, {len(dups)} duplicates, "
                       f"type = {doc.get('doc_type')} ({time.time() - t0:.1f} s, no rebuild)")
n_docs = len({c["doc_id"] for c in inv.engine.chunks})
st.sidebar.caption(f"Collection: {n_docs} documents · {len(inv.engine.chunks)} chunks · router: {type(inv.engine.intent_fn).__name__}")


def run(question):
    return inv.investigate(question, k=k, strategy=strategy, multi_step=multi_step,
                           use_verifier=use_verifier, use_llm=load_llm)


def short_conflicts(rep):
    out = []
    for c in rep["conflicts"]:
        if "other_value" in c:
            out.append(f"**{c['attribute']}**: {', '.join(c['other_sources'])} say **{c['other_value']:g}**, "
                       f"{', '.join(c['preferred_sources'][:3])} say **{c['preferred_value']:g}** → "
                       f"*{c['type'].replace('_', ' ')}* ({c['explanation']})")
        else:
            out.append(f"**{c['type']}**: {c['a']} ↔ {c['b']}")
    return out


def render_answer(rep, compact=True):
    badge = {"answer": "🟢", "answer_partial": "🟡 partial answer", "abstain": "🔴 I couldn't verify an answer"}.get(rep["decision"], "")
    st.markdown(f"{badge} {rep['answer']}")
    if rep["sources"]:
        st.caption("Sources: " + " · ".join(f"[{s['n']}] {s['organisation']}" for s in rep["sources"]))
    conf = short_conflicts(rep)
    if conf:
        with st.expander(f"⚠️ Where sources disagree ({len(conf)})"):
            for c in conf:
                st.markdown(f"- {c}")
    if rep["missing"] or rep["uncertainty"]["reasons"]:
        with st.expander(f"❓ Missing information and uncertainty ({rep['uncertainty']['level']})"):
            for m in rep["missing"]:
                st.markdown(f"- {m}")
            for u in rep["uncertainty"]["reasons"]:
                st.markdown(f"- {u}")
    with st.expander("🔍 How I checked this"):
        st.markdown(f"Question type: `{rep['intent']}` · sub-questions: {[s['text'] for s in rep['sub_questions']]}")
        if rep["facts"]:
            st.markdown("**Verified statements**")
            for f in rep["facts"]:
                if f["source"]:
                    st.markdown(f"- ✔ {f['text']}  \n  <small>evidence: “{f['evidence']}”</small>", unsafe_allow_html=True)
                else:
                    st.markdown(f"- {f['text']} *(not verified)*")
        for i in rep["inferences"]:
            st.markdown(f"- ~ {i['text']} *(not directly stated in the sources → kept out of the answer)*")
        for r in rep["rejected_claims"]:
            st.markdown(f"- ✘ ~~{r['text']}~~ *(contradicted: “{r['contradicted_by']}”)*")
        st.caption(f"Draft by the language model before checking: {rep['draft']}")
        st.caption(f"⏱ {rep['timings']['total']} s")


# ---------------------------------------------------------------- main
st.title("🎓 International Student Rules Investigator")
st.caption("Ask what a friend from outside Europe would ask about studying in Germany / at SRH Heidelberg. "
           "Answers come from official, university and commercial sources, with conflicts and gaps shown. "
           "Not legal advice: rules change, always check the official source.")

tab_chat, tab_expert = st.tabs(["💬 Ask like a friend", "🔬 Expert view"])

with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []
    for m in st.session_state.history:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                render_answer(m["report"])

    typed = st.chat_input("e.g. How do I come to Germany to study, and what do I need?")
    question = typed or st.session_state.pop("pending", None)
    if question:
        full_q, is_follow_up = contextualise(question, st.session_state.history)
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Checking the sources…"):
                rep = run(full_q)
            if is_follow_up:
                st.caption(f"(understood as a follow-up: “{full_q}”)")
            render_answer(rep)
        st.session_state.history.append({"role": "assistant", "report": rep})
        st.session_state.last_report = rep
    if st.session_state.history and st.button("Start a new conversation"):
        st.session_state.history = []
        st.rerun()

with tab_expert:
    rep = st.session_state.get("last_report")
    if not rep:
        st.info("Ask a question in the chat first; the full report of the last answer appears here.")
    else:
        st.markdown(f"**Question:** {rep['question']}  \n**Intent:** `{rep['intent']}` · **Decision:** {rep['decision']} · "
                    f"**Verified claims:** {rep['support_ratio']:.0%} · **Uncertainty:** {rep['uncertainty']['level']} · ⏱ {rep['timings']['total']} s")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("✅ Facts")
            for f in rep["facts"]:
                st.markdown(f"- {f['text']}" + (f" **[{f['source']}]**" if f["source"] else " *(not verified)*"))
            for qe in rep.get("quoted_evidence", []):
                st.markdown(f"- 📌 quoted from **{qe['organisation']}**: “{qe['text']}”")
            st.subheader("💭 Inferences")
            for i in rep["inferences"] or [{"text": "None."}]:
                st.markdown(f"- {i['text']}")
        with c2:
            st.subheader("⚠️ Conflicts")
            rows = [c for c in rep["conflicts"] if "other_value" in c]
            if rows:
                st.dataframe(pd.DataFrame([{"fact": c["attribute"], "value": f"{c['other_value']:g}", "stated by": ", ".join(c["other_sources"]),
                                            "vs": f"{c['preferred_value']:g}", "preferred by": ", ".join(c["preferred_sources"]),
                                            "type": c["type"].replace("_", " "), "why": c["explanation"]} for c in rows]), width="stretch")
            st.subheader("❓ Missing")
            for m in rep["missing"] or ["Nothing obvious missing."]:
                st.markdown(f"- {m}")
            st.subheader("📊 Uncertainty")
            for u in rep["uncertainty"]["reasons"] or ["No specific uncertainty detected."]:
                st.markdown(f"- {u}")
        st.subheader("📚 Sources")
        for s in rep["sources"]:
            st.markdown(f"[{s['n']}] **{s['organisation']}** ({s['doc_type']}{', p. ' + str(s['page']) if s.get('page') else ''}): {s['url']}")
        with st.expander("Evidence sentences"):
            st.dataframe(pd.DataFrame([{"sub-question": rep["sub_questions"][e["sub_q"]]["text"], "similarity": round(e["similarity"], 3),
                                        "sentence": e["text"], "source": e["organisation"]} for e in rep["evidence_sentences"]]), width="stretch")
        with st.expander("Reasoning trace"):
            st.json(rep["trace"]); st.write(rep["timings"])

        st.subheader("Compare retrieval strategies (Part B)")
        if st.button("Compare all strategies for this question"):
            cols = st.columns(3)
            for i, s in enumerate(R.STRATEGIES):
                r = inv.engine.search(rep["question"], k=5, strategy=s)
                with cols[i % 3]:
                    st.markdown(f"**{s}**" + (f" (intent `{r['intent']}`)" if r["intent"] else "") + f" · {r['latency_ms']:.0f} ms")
                    for x in r["results"]:
                        st.markdown(f"<small>**{x['organisation']}** · `{x['chunk_id']}`<br>{x['text'][:150]}…</small>", unsafe_allow_html=True)
