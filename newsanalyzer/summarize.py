"""'What actually happened': a short, neutral summary of a story.

The summary is extractive - it only uses real sentences from the coverage, so
nothing is made up. Sentences are preferred when they
  * contain names and figures that several outlets agree on,
  * use no loaded words, hedging or anonymous sourcing,
  * are not mostly quotation or opinion,
  * come early in a well-sourced article (news leads carry the core facts).
Near-duplicate sentences are skipped, so each sentence adds something new.
"""

from __future__ import annotations

import re

from .framing import FramingResult
from .models import Article
from .text import content_words, entities, extract_quantities, normalize, quotes, sentences

_DATELINE = re.compile(r"^[A-Z][A-Z .,'\-]{2,40}(\([^)]{1,40}\))?\s*[-:]\s+")
_OPINION = re.compile(r"\b(i|we|you|our|your|should|must)\b", re.IGNORECASE)


def _sentence_lists(article: Article) -> tuple[list[str], list[str]]:
    title = normalize(article.title)
    return (sentences(title) or ([title] if title else [])), sentences(article.body)


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def summarize_story(
    members: list[int],
    articles: list[Article],
    framings: list[FramingResult],
    scores: list[dict],
    consensus_entities: list[str] | None = None,
    consensus_figures: dict[str, float] | None = None,
    max_sentences: int = 3,
    max_words: int = 90,
) -> list[dict]:
    consensus = set(consensus_entities or [])
    figures = consensus_figures or {}
    # numbers (with their unit) that at least two outlets printed - e.g. "5.25%" or "$3.2 billion"
    nums_by_outlet: dict[str, set] = {}
    for i in members:
        nums_by_outlet.setdefault(articles[i].outlet, set()).update(
            (q["value"], q["unit"]) for q in extract_quantities(articles[i].body))
    num_count: dict = {}
    for vals in nums_by_outlet.values():
        for v in vals:
            num_count[v] = num_count.get(v, 0) + 1
    need = 2 if len(nums_by_outlet) >= 2 else 1
    shared_nums = {v for v, c in num_count.items() if c >= need}

    candidates = []
    for i in members:
        head, body = _sentence_lists(articles[i])
        offset = len(head)
        reliability = scores[i]["score"] / 100.0
        art_entities = {e.replace("'s", "") for e in entities(articles[i].full)}
        if consensus:
            art_entities &= consensus
        by_sentence: dict[int, list] = {}
        for m in framings[i].mentions:
            by_sentence.setdefault(m.sentence, []).append(m)
        for pos, sent in enumerate(body[:14]):
            clean = _DATELINE.sub("", sent).strip()
            n_words = len(clean.split())
            if n_words < 8 or n_words > 48 or clean.endswith("?") or "!" in clean:
                continue
            q_words = sum(len(q.split()) for q in quotes(clean))
            if q_words / n_words > 0.5:
                continue
            outside = clean
            for q in quotes(clean):
                outside = outside.replace(q, " ")
            if _OPINION.search(outside):
                continue
            ms = [m for m in by_sentence.get(pos + offset, []) if not m.in_quote]
            loaded = sum(m.charge for m in ms if m.charge >= 0.5) \
                + sum(1.0 for m in ms if m.axis in ("boosters", "sensational"))
            hedges = sum(1 for m in ms if m.axis in ("hedging", "anonymous_sources"))
            low = clean.lower()
            agreed = sum(1 for e in art_entities if e in low)
            if not consensus:
                agreed = min(agreed, 2)
            qs = extract_quantities(clean)
            fig_hits = sum(1 for q in qs if q["key"] in figures and figures[q["key"]] == q["value"])
            fig_hits += 0.7 * min(3, sum(1 for q in qs if (q["value"], q["unit"]) in shared_nums))
            # a figure that contradicts what most outlets reported (e.g. a different death toll)
            fig_hits -= 3.0 * sum(1 for q in qs if q["key"] in figures and figures[q["key"]] != q["value"])
            score = (0.9 * min(agreed, 4) + 1.2 * fig_hits + 0.8 * max(0.0, 1.0 - pos * 0.3)
                     + 0.8 * reliability - 2.0 * loaded - 1.0 * hedges - 0.6 * (q_words / n_words))
            facts = {e for e in art_entities if e in low} | {q["value"] for q in qs}
            candidates.append({"score": score, "text": clean, "article": i, "pos": pos,
                               "words": set(content_words(clean)), "loaded": loaded, "facts": facts})

    chosen: list[dict] = []
    total = 0
    for c in sorted(candidates, key=lambda c: -c["score"]):
        if chosen and c["score"] < 0.3:
            break  # nothing solid left (speculation, unsourced claims...)
        if c["loaded"] > 0 and any(x["loaded"] == 0 for x in candidates):
            continue
        if any(_jaccard(c["words"], x["words"]) > 0.35 for x in chosen):
            continue
        known = set().union(*(x["facts"] for x in chosen)) if chosen else set()
        if chosen and c["facts"] and c["facts"] <= known:
            continue  # restates facts we already have
        n = len(c["text"].split())
        if chosen and total + n > max_words:
            continue
        chosen.append(c)
        total += n
        if len(chosen) >= max_sentences:
            break
    # read in a natural order: a lead sentence first, then supporting detail
    if chosen:
        first = chosen[0]["article"]
        chosen.sort(key=lambda c: (c["pos"] != 0, c["article"] != first, c["pos"]))
    return [{"text": c["text"], "article": c["article"], "outlet": articles[c["article"]].outlet} for c in chosen]


def neutral_headline(members: list[int], articles: list[Article], framings: list[FramingResult],
                     scores: list[dict], fallback: str) -> str:
    """The calmest headline among the most reliable coverage."""
    ranked = sorted(members, key=lambda i: -scores[i]["score"])
    for i in ranked:
        t = articles[i].title
        if framings[i].metrics["headline_loaded"] == 0 and not t.endswith("?") and "!" not in t \
                and not re.search(r"\b[A-Z]{4,}\b", t):
            return t
    return fallback
