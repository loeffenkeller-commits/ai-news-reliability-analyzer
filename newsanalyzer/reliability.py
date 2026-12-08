"""Reliability scoring.

Each article gets a 0-100 score built from transparent, text-based signals.
The score measures how the reporting is *written* - sourcing, neutral wording,
agreement with other outlets, specificity - not whether its claims are true.

Components (0-1 each, higher = more reliable-looking):
    sourcing           attributed statements and direct quotes, fewer anonymous sources
    neutral_language   few loaded synonyms, sensational words or certainty boosters
    framing_consensus  word choices close to how the other outlets described the same story
    corroboration      people, places and figures that other outlets also reported
    specificity        concrete figures and named entities per 100 words
    headline_fidelity  headline no more charged than the body, no clickbait patterns
    objectivity        few first/second-person, "should/must", rhetorical questions outside quotes
    transparency       says what it could not verify / who declined comment, byline, date

Components that need other outlets (framing_consensus, corroboration) are skipped
for stories only one outlet covered, and the weights are renormalized.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict

from .clustering import Story
from .compare import structural_agency
from .framing import DIMS, FramingResult, Lexicon
from .models import Article
from .text import entities, extract_quantities

WEIGHTS = {
    "sourcing": 0.18,
    "neutral_language": 0.20,
    "framing_consensus": 0.14,
    "corroboration": 0.16,
    "specificity": 0.10,
    "headline_fidelity": 0.08,
    "objectivity": 0.09,
    "transparency": 0.05,
}
LABELS = {
    "sourcing": "Sourcing",
    "neutral_language": "Neutral language",
    "framing_consensus": "Framing vs. other outlets",
    "corroboration": "Corroboration",
    "specificity": "Specificity",
    "headline_fidelity": "Headline fidelity",
    "objectivity": "Objectivity",
    "transparency": "Transparency",
}
_CLICKBAIT = re.compile(r"(you won't believe|here's why|what happened next|this is why|the reason why|"
                        r"will shock|goes viral|internet is|everyone is talking|must see|watch:)", re.IGNORECASE)


def _sat(x: float, scale: float) -> float:
    """Saturating curve 0 -> 0, scale -> 0.63, 3*scale -> 0.95."""
    return 1.0 - math.exp(-max(0.0, x) / scale)


def _decay(x: float, scale: float) -> float:
    return math.exp(-max(0.0, x) / scale)


def score_articles(
    articles: list[Article],
    framings: list[FramingResult],
    styles: list[dict],
    stories: list[Story],
    lexicon: Lexicon,
    weights: dict[str, float] | None = None,
) -> list[dict]:
    weights = weights or WEIGHTS
    story_of = {i: s for s in stories for i in s.members}
    outlet_names = {a.outlet.lower() for a in articles}
    facts = [_facts(a, outlet_names) for a in articles]
    results = []
    for i, (a, f, st) in enumerate(zip(articles, framings, styles)):
        story = story_of.get(i)
        others = [j for j in (story.members if story else []) if articles[j].outlet != a.outlet]
        comps: dict[str, float] = {}
        reasons: list[tuple[str, str]] = []  # (sign, text)

        # sourcing ------------------------------------------------------------
        m = f.metrics
        attrib = m["attribution_per_100w"]
        quote_rate = st["quotes_count"] * 100.0 / max(st["words"], 1)
        anon = m["anonymous_per_100w"] + m["hedging_per_100w"] * 0.5
        src = _sat(attrib + quote_rate, 1.2) * (1.0 - min(0.4, 0.25 * anon))
        comps["sourcing"] = src
        if st["quotes_count"] >= 2 and attrib >= 1.0:
            reasons.append(("+", f"Well sourced: {int(st['quotes_count'])} direct quotes and frequent attribution."))
        elif attrib + quote_rate < 0.5:
            reasons.append(("-", "Few attributed statements or quotes."))
        if m["anonymous_per_100w"] >= 0.5:
            reasons.append(("-", "Relies on anonymous sources."))

        # neutral language -------------------------------------------------------
        loaded = m["loaded_per_100w"] + 0.5 * m["sensational_per_100w"] + 0.6 * m["boosters_per_100w"] \
            + 0.4 * m["loaded_attribution_per_100w"]
        comps["neutral_language"] = _decay(loaded, 2.0)
        charged = sorted({mm.surface for mm in f.mentions if not mm.in_quote and mm.charge >= 0.6})
        if charged:
            reasons.append(("-", "Charged wording: " + ", ".join(f"'{w}'" for w in charged[:6]) + "."))
        elif f.mentions:
            reasons.append(("+", "Mostly neutral word choices."))

        # framing consensus (needs other outlets) ---------------------------------
        if others:
            dev, notes = _framing_deviation(i, others, framings, lexicon)
            if dev is not None:
                comps["framing_consensus"] = _decay(dev, 0.5)
                reasons.extend(("-", n) for n in notes)
                if not notes and dev < 0.15:
                    reasons.append(("+", "Word choices in line with other outlets covering the story."))

        # corroboration ------------------------------------------------------------
        if others:
            mine_e, mine_n = facts[i]
            other_e = set().union(*(facts[j][0] for j in others))
            other_n = defaultdict(set)
            for j in others:
                for noun, vals in facts[j][1].items():
                    other_n[noun] |= vals
            claims = len(mine_e) + sum(len(v) for v in mine_n.values())
            if claims >= 2:
                hits = len(mine_e & other_e) + sum(1 for noun, vals in mine_n.items() for v in vals if v in other_n.get(noun, ()))
                corr = hits / claims
                conflicts = _figure_conflicts(i, others, facts, articles)
                corr = max(0.0, corr - 0.15 * len(conflicts))
                comps["corroboration"] = min(1.0, corr * 1.25)
                if corr >= 0.6:
                    reasons.append(("+", f"{int(round(100 * hits / claims))}% of its names and figures also appear in other outlets' coverage."))
                elif corr < 0.3:
                    reasons.append(("-", "Most of its names and figures are not reported by other outlets."))
                for c in conflicts:
                    reasons.append(("-", c))

        # specificity --------------------------------------------------------------
        comps["specificity"] = _sat(st["numbers_per_100w"] + 0.5 * st["entities_per_100w"], 3.0)

        # headline fidelity -----------------------------------------------------------
        head_excess = max(0.0, m["mean_charge_headline"] - m["mean_charge_body"])
        hf = 1.0 - min(1.0, 0.8 * head_excess + 0.25 * st["headline_question"] + 0.25 * st["headline_exclaim"]
                       + 0.15 * min(2.0, st["headline_caps"]) + (0.4 if _CLICKBAIT.search(a.title) else 0.0)
                       + 0.1 * m["headline_loaded"])
        comps["headline_fidelity"] = max(0.0, hf)
        if head_excess >= 0.3:
            reasons.append(("-", "Headline is more charged than the article body."))
        if _CLICKBAIT.search(a.title) or st["headline_question"]:
            reasons.append(("-", "Clickbait-style or question headline."))

        # objectivity -------------------------------------------------------------------
        opin = (st["first_person_per_100w"] + st["second_person_per_100w"] + st["modal_opinion_per_100w"]
                + st["questions_per_100w"] + st["exclaims_per_100w"])
        obj = _decay(opin, 1.5)
        if a.is_opinion:
            obj = min(obj, 0.35)
            reasons.append(("-", "Opinion / commentary piece (judged by its URL)."))
        elif opin >= 1.5:
            reasons.append(("-", "Uses first/second person or 'should/must' outside of quotes."))
        comps["objectivity"] = obj

        # transparency -----------------------------------------------------------------
        tr = 0.35 + (0.2 if a.authors else 0.0) + (0.1 if a.published else 0.0) + 0.35 * min(1.0, m["transparency_count"])
        comps["transparency"] = min(1.0, tr)
        if m["transparency_count"]:
            reasons.append(("+", "States what it could not verify or who declined to comment."))

        # combine ------------------------------------------------------------------------
        total_w = sum(weights[k] for k in comps)
        raw = sum(weights[k] * v for k, v in comps.items()) / total_w
        confidence = max(0.3, min(1.0, f.word_count / 150.0))
        score = confidence * raw + (1 - confidence) * 0.5
        results.append({
            "article": i,
            "score": round(100 * score, 1),
            "raw_score": round(100 * raw, 1),
            "confidence": round(confidence, 2),
            "components": {k: round(v, 3) for k, v in comps.items()},
            "reasons": [{"sign": s, "text": t} for s, t in reasons],
            "story": story.id if story else None,
        })
    return results


def _facts(a: Article, outlet_names: set[str]):
    ents = {e.replace("'s", "").strip() for e in entities(a.full)}
    ents = {e for e in ents if e and e not in outlet_names and len(e) > 2}
    nums: dict[str, set[float]] = defaultdict(set)
    for q in extract_quantities(a.full):
        if q["key"] and not q["unit"]:
            nums[q["key"]].add(q["value"])
    return ents, nums


def _figure_conflicts(i: int, others: list[int], facts, articles) -> list[str]:
    """Figures where this article disagrees with a value that at least two other outlets agree on."""
    out = []
    mine = facts[i][1]
    for noun, vals in mine.items():
        if " " not in noun:
            continue  # only compare figures tied to an event (people dead / injured / arrested ...)
        counts: dict[float, set[str]] = defaultdict(set)
        for j in others:
            for v in facts[j][1].get(noun, ()):
                counts[v].add(articles[j].outlet)
        if not counts:
            continue
        best_v, best_outlets = max(counts.items(), key=lambda kv: len(kv[1]))
        if len(best_outlets) >= 2 and best_v not in vals:
            mv = ", ".join(_fmt(v) for v in sorted(vals))
            out.append(f"Reports {mv} ({noun}) where {len(best_outlets)} other outlets report {_fmt(best_v)}.")
    return out


def _fmt(v: float) -> str:
    return str(int(v)) if v == int(v) else f"{v:g}"


def _framing_deviation(i, others, framings, lexicon: Lexicon):
    """Mean absolute difference between this article's word choices and the other outlets', per axis."""
    devs, notes = [], []
    mine = framings[i].axes
    for axis_name in lexicon.comparison_axes:
        if axis_name not in mine:
            continue
        other_vals = [framings[j].axes[axis_name] for j in others if axis_name in framings[j].axes]
        if not other_vals:
            continue
        med = {d: statistics.median(o[f"mean_{d}"] for o in other_vals) for d in DIMS}
        my_c, my_v, my_a = (mine[axis_name][f"mean_{d}"] for d in ("charge", "valence", "agency"))
        dc = my_c - med["charge"]
        # Being MORE charged or MORE one-sided than the consensus counts fully; being calmer counts a little
        # (a neutral outlet shouldn't be punished because the others were sensational).
        dev = max(0.0, dc) + 0.25 * max(0.0, -dc)
        dev += 0.5 * max(0.0, abs(my_v) - abs(med["valence"])) + 0.15 * abs(my_v - med["valence"])
        dev += 0.2 * abs(my_a - med["agency"])
        axis = lexicon.axes[axis_name]
        if axis.voice:
            sa = structural_agency(framings[i], axis_name)
            others_sa = [s for s in (structural_agency(framings[j], axis_name) for j in others) if s is not None]
            if sa is not None and others_sa:
                dev += 0.15 * abs(sa - statistics.median(others_sa))
        devs.append(dev)
        if dc >= 0.3:
            used = ", ".join(f"'{t}'" for t in mine[axis_name]["terms"])
            other_terms: dict[str, int] = defaultdict(int)
            for o in other_vals:
                for t, c in o["terms"].items():
                    other_terms[t] += c
            common = max(other_terms, key=other_terms.get)
            notes.append(f"{axis.label}: used {used} - more charged than other outlets, who mostly used '{common}'.")
    if not devs:
        return None, []
    return statistics.fmean(devs), notes


def score_outlets(articles: list[Article], scores: list[dict], framings: list[FramingResult],
                  sources: list[dict] | None = None, prior_weight: float = 0.0) -> list[dict]:
    """Aggregate article scores per outlet (confidence-weighted), optionally blended with a configured prior."""
    priors = {s["name"]: s.get("prior") for s in (sources or []) if s.get("prior") is not None}
    by: dict[str, list[int]] = defaultdict(list)
    for s in scores:
        by[articles[s["article"]].outlet].append(s["article"])
    out = []
    for outlet, idxs in by.items():
        w = [scores[i]["confidence"] for i in idxs]
        text_score = sum(scores[i]["score"] * wi for i, wi in zip(idxs, w)) / sum(w)
        comps = {}
        for k in WEIGHTS:
            vals = [scores[i]["components"][k] for i in idxs if k in scores[i]["components"]]
            if vals:
                comps[k] = round(statistics.fmean(vals), 3)
        prior = priors.get(outlet)
        final = text_score if prior is None or prior_weight <= 0 else (1 - prior_weight) * text_score + prior_weight * float(prior)
        charged = defaultdict(int)
        for i in idxs:
            for m in framings[i].mentions:
                if not m.in_quote and m.charge >= 0.6:
                    charged[m.term] += 1
        full_share = sum(1 for i in idxs if articles[i].full_text) / len(idxs)
        mean_words = statistics.fmean(framings[i].word_count for i in idxs)
        out.append({
            "outlet": outlet,
            # paywalled / blocked: we only saw feed summaries, so the score says little about the outlet
            "limited_text": full_share < 0.4 and mean_words < 150,
            "score": round(final, 1),
            "text_score": round(text_score, 1),
            "prior": prior,
            "articles": len(idxs),
            "full_text_share": round(sum(1 for i in idxs if articles[i].full_text) / len(idxs), 2),
            "components": comps,
            "loaded_per_100w": round(statistics.fmean(framings[i].metrics["loaded_per_100w"] for i in idxs), 3),
            "top_charged_terms": [t for t, _ in sorted(charged.items(), key=lambda kv: -kv[1])[:5]],
        })
    out.sort(key=lambda o: (o["limited_text"], -o["score"]))
    return out
