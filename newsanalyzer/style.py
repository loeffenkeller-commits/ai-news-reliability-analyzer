"""Stylometric and tone features (how an article is written, independent of topic)."""

from __future__ import annotations

import re
import statistics

from .text import extract_quantities, entities, normalize, quotes, sentences, words

# Small general-purpose tone lexicons (news-oriented). Not exhaustive - they feed
# one of several vectors, so broad direction matters more than precision.
POSITIVE = frozenset("""
    agree agreed agreement achieve achieved benefit benefits calm celebrate celebrated confident cooperation
    deal success successful gain gains good great growth help helped helping hope hopeful improve improved
    improvement peace peaceful progress protect protected recover recovery relief rescue rescued resolve resolved
    safe safety secure stable strong support supported supporters thrive victory welcome welcomed win won
    praise praised boost boosted breakthrough honor honored courage brave generous opportunity optimism optimistic
""".split())
NEGATIVE = frozenset("""
    accuse accused anger angry attack attacked bad blame blamed collapse concern concerns conflict crisis
    damage damaged danger dangerous dead death deaths decline destroy destroyed disaster fail failed failure
    fear fears fight fighting harm hurt injured kill killed loss losses threat threatened threats tragedy
    tragic violence violent war warn warned weak worry worse worst wound wounded condemn condemned crash
    fraud corrupt corruption scandal chaos panic terror victim victims grief mourn outrage furious slump
""".split())
_FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself", "we", "our", "ours", "us"})
_SECOND_PERSON = frozenset({"you", "your", "yours", "yourself"})
_MODAL_OPINION = frozenset({"should", "must", "ought", "needs"})


def strip_quotes(text: str) -> str:
    """Text with direct quotations removed (so we measure the outlet's voice, not the speaker's)."""
    out = normalize(text)
    for q in quotes(out):
        out = out.replace(q, " ")
    return out


def style_features(title: str, body: str) -> dict[str, float]:
    body_n = normalize(body)
    own = strip_quotes(body_n)
    sents = sentences(body_n) or [body_n]
    toks = words(body_n)
    own_toks = words(own)
    n = max(1, len(toks))
    n_own = max(1, len(own_toks))
    sent_lens = [len(words(s)) for s in sents if s.strip()] or [0]
    quoted_words = sum(len(words(q)) for q in quotes(body_n))
    caps_words = re.findall(r"\b[A-Z]{4,}\b", body_n)
    pos = sum(1 for t in own_toks if t in POSITIVE)
    neg = sum(1 for t in own_toks if t in NEGATIVE)
    per100 = 100.0 / n
    per100_own = 100.0 / n_own
    return {
        "words": float(len(toks)),
        "sentence_len_mean": float(statistics.fmean(sent_lens)),
        "sentence_len_sd": float(statistics.pstdev(sent_lens)) if len(sent_lens) > 1 else 0.0,
        "word_len_mean": float(statistics.fmean(len(t) for t in toks)) if toks else 0.0,
        "type_token_ratio": len(set(toks)) / n if n < 400 else len(set(toks[:400])) / 400,
        "quote_share": quoted_words / n,
        "quotes_count": float(len(quotes(body_n))),
        "numbers_per_100w": len(extract_quantities(body_n)) * per100,
        "entities_per_100w": len(set(entities(body_n))) * per100,
        "questions_per_100w": own.count("?") * per100_own,
        "exclaims_per_100w": own.count("!") * per100_own,
        "first_person_per_100w": sum(1 for t in own_toks if t in _FIRST_PERSON) * per100_own,
        "second_person_per_100w": sum(1 for t in own_toks if t in _SECOND_PERSON) * per100_own,
        "modal_opinion_per_100w": sum(1 for t in own_toks if t in _MODAL_OPINION) * per100_own,
        "ly_adverbs_per_100w": sum(1 for t in own_toks if t.endswith("ly") and len(t) > 4) * per100_own,
        "all_caps_per_100w": len(caps_words) * per100,
        "tone_positive_per_100w": pos * per100_own,
        "tone_negative_per_100w": neg * per100_own,
        "tone_polarity": (pos - neg) / max(1, pos + neg),
        "tone_intensity": (pos + neg) * per100_own,
        "headline_question": 1.0 if title.strip().endswith("?") else 0.0,
        "headline_exclaim": 1.0 if "!" in title else 0.0,
        "headline_caps": float(len(re.findall(r"\b[A-Z]{4,}\b", title))),
    }


STYLE_KEYS = [
    "sentence_len_mean", "sentence_len_sd", "word_len_mean", "type_token_ratio", "quote_share",
    "numbers_per_100w", "entities_per_100w", "questions_per_100w", "exclaims_per_100w",
    "first_person_per_100w", "second_person_per_100w", "modal_opinion_per_100w", "ly_adverbs_per_100w",
    "all_caps_per_100w",
]
TONE_KEYS = ["tone_positive_per_100w", "tone_negative_per_100w", "tone_polarity", "tone_intensity"]
