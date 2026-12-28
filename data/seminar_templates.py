"""Templates for the SYNTHETIC seminar / feedback texts.

Written and committed BEFORE any NLP code, so the topic model is not tuned to
text it has already seen. Six themes. Each text is 2-4 sentences: mostly
sentences from one theme, with some shared filler sentences and, in about a
fifth of texts, one sentence borrowed from a different theme (label noise).
"""

THEMES = [
    "product_knowledge",
    "recruiting_pressure",
    "income_worries",
    "community_mentoring",
    "logistics_complaints",
    "success_stories",
]

CORE = {
    "product_knowledge": [
        "I still cannot explain the ingredients and the dosage of the main supplement clearly to a customer.",
        "The product training on vitamins and the clinical studies was useful but I need more detail on side effects.",
        "Customers ask me how the formula differs from pharmacy products and I do not have a good answer.",
        "I would like a short product guide with the key ingredients, certifications and usage instructions.",
        "The demo of the new protein line helped me understand the benefits and who should take it.",
        "I want a clearer comparison sheet of our products against other brands on the market.",
    ],
    "recruiting_pressure": [
        "My upline keeps pushing me to sign up three new members this month and I feel uncomfortable about it.",
        "There is constant pressure to recruit friends and family and it is hurting my relationships.",
        "The targets for new recruits feel unrealistic and I dread the weekly team call about numbers.",
        "I was told to focus on building a downline instead of selling to real customers.",
        "Every meeting is about recruiting quotas and the pressure to bring guests is exhausting.",
        "I do not want to pitch the business opportunity to people who just want the products.",
    ],
    "income_worries": [
        "My commission this month barely covered the cost of my own auto-ship order and I am worried about money.",
        "I have spent more on inventory and event fees than I have earned so far and the income is not stable.",
        "The bonus calculation is confusing and my payout was lower than I expected again.",
        "I need a second job because the earnings from this business are too small to pay my rent.",
        "I am not sure I can keep paying for the starter pack and monthly minimum with such low income.",
        "The income claims at the opening presentation do not match what I actually earn.",
    ],
    "community_mentoring": [
        "My mentor checks in every week and the team chat makes me feel part of a supportive community.",
        "The buddy program paired me with an experienced leader who answers all my questions patiently.",
        "I love the friendly atmosphere at our local group and the encouragement from other partners.",
        "Having a coach to practice presentations with gave me confidence and a sense of belonging.",
        "The monthly community gathering is where I learn the most and I have made real friends here.",
        "My sponsor shares her own mistakes openly and that mentoring keeps me motivated.",
    ],
    "logistics_complaints": [
        "My order arrived two weeks late and two boxes were damaged in shipping.",
        "The ordering website crashed during checkout and customer service took days to reply.",
        "Delivery to my area is slow and the tracking number never updated.",
        "The seminar venue was hard to reach and the registration desk had no record of my ticket.",
        "I was charged twice for my monthly shipment and the refund process is a headache.",
        "Products were out of stock again and the backorder notice came too late.",
    ],
    "success_stories": [
        "I reached my first rank promotion this quarter and my customers keep reordering every month.",
        "A leader shared how she built a stable customer base and it inspired me to set bigger goals.",
        "I hit my sales goal for three months in a row and my results are growing steadily.",
        "One of my customers told me the products changed her routine and she referred two friends.",
        "The success panel at the seminar showed concrete steps that I applied the very next week.",
        "My team doubled its monthly volume after we started doing weekly product tastings.",
    ],
}

# Shared sentences that carry no theme (noise).
GENERIC = [
    "Thank you for organising this seminar.",
    "The speaker was on time and the session was well organised.",
    "I attended the full session and took some notes.",
    "Please send the slides after the event.",
    "I will think about what was presented today.",
    "The room was a bit cold but the schedule was clear.",
    "I came with a colleague from my area.",
    "Overall it was an average session.",
]

# Sentiment is deliberately only loosely tied to theme.
POSITIVE_TAILS = ["I feel good about the next steps.", "I am glad I came.", "I am excited to continue."]
NEGATIVE_TAILS = ["I am frustrated.", "This is disappointing.", "I am thinking about quitting."]
NEUTRAL_TAILS = ["", "", ""]

# Probability that a text ends with a positive / negative tail, by theme.
TAIL_PROBS = {
    "product_knowledge": (0.20, 0.10),
    "recruiting_pressure": (0.05, 0.45),
    "income_worries": (0.05, 0.50),
    "community_mentoring": (0.55, 0.05),
    "logistics_complaints": (0.05, 0.40),
    "success_stories": (0.60, 0.03),
}

CROSS_THEME_PROB = 0.20   # one sentence borrowed from another theme
GENERIC_PROB = 0.50       # one shared filler sentence


def render(theme, rng):
    """Build one synthetic text for a theme using a numpy Generator."""
    n_core = int(rng.integers(2, 4))
    idx = rng.choice(len(CORE[theme]), size=n_core, replace=False)
    sents = [CORE[theme][i] for i in idx]
    if rng.random() < CROSS_THEME_PROB:
        other = [t for t in THEMES if t != theme][int(rng.integers(0, len(THEMES) - 1))]
        sents.insert(int(rng.integers(0, len(sents) + 1)), CORE[other][int(rng.integers(0, 6))])
    if rng.random() < GENERIC_PROB:
        sents.insert(int(rng.integers(0, len(sents) + 1)), GENERIC[int(rng.integers(0, len(GENERIC)))])
    p_pos, p_neg = TAIL_PROBS[theme]
    u = rng.random()
    if u < p_pos:
        sents.append(POSITIVE_TAILS[int(rng.integers(0, 3))])
    elif u < p_pos + p_neg:
        sents.append(NEGATIVE_TAILS[int(rng.integers(0, 3))])
    return " ".join(sents)
