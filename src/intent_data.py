"""
Training data for the QUERY-INTENT classifier (Part C).

5 intents = the query types the router (Part B) needs:
  exact        a specific term, number, paragraph or form name must be matched literally
  semantic     a normal descriptive question ("how does ... work?")
  temporal     the answer depends on time (current, in 2026, changed, still valid)
  relationship compares sources, groups or entities (SRH vs DAAD, EU vs non-EU)
  multi_hop    needs several facts combined (if ... then ..., two linked sub-questions)

The queries are generated from TEMPLATES x TOPICS. Every query keeps its template id, so we can split
train / test BY TEMPLATE: the test set only contains sentence patterns the model never saw in training.
(Templates were drafted with AI assistance and reviewed by hand; see docs/ai_usage.md.)

IMPORTANT: none of these generated queries are used in the 50+ evaluation queries (Notebook 05).
"""

import random

TOPICS = [
    # (topic phrase, identifier / exact term, comparison pair)
    ("the blocked account", "Sperrkonto", ("SRH", "the Federal Foreign Office")),
    ("the blocked account amount", "€11,904", ("Expatrio", "study.eu")),
    ("working days for international students", "140 full days", ("SRH", "DAAD")),
    ("the weekly working hours during the semester", "20 hours per week", ("Heidelberg University", "CBS")),
    ("health insurance for students", "ESMV 10er Meldung", ("SRH", "DAAD")),
    ("the residence permit", "§16b AufenthG", ("the immigration office", "SRH")),
    ("enrolment at SRH", "Campus-Net", ("SRH", "Heidelberg University")),
    ("the semester fee", "5500€ per semester", ("EU students", "non-EU students")),
    ("the semester ticket", "208,80€", ("SRH", "the student union")),
    ("a minijob", "556 EUR", ("DAAD", "CBS")),
    ("the minimum wage", "13.90 EUR", ("DAAD", "Make it in Germany")),
    ("language requirements", "IELTS 6.5", ("the Bachelor programme", "the Master programme")),
    ("the student visa", "national visa type D", ("the embassy", "SRH")),
    ("travelling in the Schengen area", "90 days within 180 days", ("SRH", "the Federal Foreign Office")),
    ("registering my address", "Anmeldung", ("Heidelberg", "Mannheim")),
    ("exmatriculation", "§ 13 Exmatriculation", ("the regulations", "the SRH website")),
    ("voluntary internships", "Pflichtpraktikum", ("LMU", "Heidelberg University")),
    ("self-employment as a student", "Freiberufler", ("DAAD", "the immigration office")),
    ("conditional enrolment", "Direct Entry", ("SRH", "SRH International College")),
    ("the letter of admission", "final letter of admission", ("SRH", "the embassy")),
]

TEMPLATES = {
    "exact": [
        "What does {ident} mean?",
        "Where is {ident} mentioned?",
        "Find the paragraph about {ident}.",
        "\"{ident}\" — what is the rule?",
        "Show me sources that mention {ident}.",
        "Is {ident} the correct figure?",
        "Explain the term {ident}.",
        "Which document contains the exact wording {ident}?",
        "{ident} definition",
        "What is written about {ident} in the regulations?",
        "search: {ident}",
        "Quote the text that mentions {ident}.",
    ],
    "semantic": [
        "How does {topic} work?",
        "What do I need to know about {topic}?",
        "Can you explain {topic} to me?",
        "What are the rules for {topic}?",
        "I am new to Germany, what should I do about {topic}?",
        "Give me an overview of {topic}.",
        "Why is {topic} important for international students?",
        "What is the process for {topic}?",
        "Tell me about {topic}.",
        "Which steps are involved in {topic}?",
        "What should an international student know regarding {topic}?",
        "Help me understand {topic}.",
    ],
    "temporal": [
        "What is the current rule for {topic}?",
        "Has {topic} changed recently?",
        "What are the rules for {topic} in 2026?",
        "Is the information about {topic} still valid?",
        "What was the rule for {topic} before 2024?",
        "What is the latest information on {topic}?",
        "How has {topic} changed over the years?",
        "Since when does the current rule for {topic} apply?",
        "Is the 2023 information about {topic} outdated?",
        "What will apply to {topic} next semester?",
        "Are the rules for {topic} different now than last year?",
        "What is the up-to-date requirement for {topic}?",
    ],
    "relationship": [
        "Do {a} and {b} say the same about {topic}?",
        "Compare what {a} and {b} say about {topic}.",
        "What is the difference between {a} and {b} regarding {topic}?",
        "Does {a} contradict {b} on {topic}?",
        "{a} vs {b}: {topic}",
        "Are the rules for {topic} different for {a} and {b}?",
        "Which source is right about {topic}, {a} or {b}?",
        "How does {a}'s information on {topic} differ from {b}'s?",
        "Is {a} consistent with {b} about {topic}?",
        "Which sources disagree about {topic}?",
        "Where do {a} and {b} conflict on {topic}?",
        "Do all sources agree on {topic}?",
    ],
    "multi_hop": [
        "If I need {topic}, what do I have to prepare and how long does it take?",
        "What do I need for {topic}, and does it affect my residence permit?",
        "If I change my plans about {topic}, what happens to my visa and my insurance?",
        "Before {topic}, which documents do I need and where do I submit them?",
        "How does {topic} relate to my right to work, and what are the limits?",
        "If I am a non-EU student, what does {topic} mean for my visa and my budget?",
        "What are the requirements for {topic} and what happens if I don't meet them?",
        "Which office handles {topic} and what do I need to bring there?",
        "Considering {topic}, how much money do I need in total for my first year?",
        "If I work during the semester, how does that interact with {topic}?",
        "What is needed for {topic}, and is it the same for Bachelor and Master students?",
        "Explain {topic} and then tell me which deadline applies to me.",
    ],
}


def generate(seed=42):
    """Returns a list of dicts: {text, intent, template_id}."""
    rows = []
    for intent, templates in TEMPLATES.items():
        for t_id, template in enumerate(templates):
            for topic, ident, (a, b) in TOPICS:
                text = template.format(topic=topic, ident=ident, a=a, b=b)
                rows.append({"text": text, "intent": intent, "template_id": f"{intent}_{t_id:02d}"})
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows


def split_by_template(rows, test_templates_per_intent=3, val_templates_per_intent=2, seed=42):
    """Hold out whole TEMPLATES (not single sentences) for validation and test."""
    rng = random.Random(seed)
    test_ids, val_ids = set(), set()
    for intent, templates in TEMPLATES.items():
        ids = [f"{intent}_{i:02d}" for i in range(len(templates))]
        rng.shuffle(ids)
        test_ids.update(ids[:test_templates_per_intent])
        val_ids.update(ids[test_templates_per_intent:test_templates_per_intent + val_templates_per_intent])
    train = [r for r in rows if r["template_id"] not in test_ids | val_ids]
    val = [r for r in rows if r["template_id"] in val_ids]
    test = [r for r in rows if r["template_id"] in test_ids]
    return train, val, test
