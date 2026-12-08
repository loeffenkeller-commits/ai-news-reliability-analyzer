"""Side-by-side comparison of how outlets covered the same story.

For every synonym axis (deaths, protesters, migrants, market moves ...) this
builds an outlet x word table, finds the consensus word, the most neutral word
anyone used, and flags outlets whose choices are notably more charged, softer,
more hostile or more sympathetic than the rest. It also compares the facts and
figures each outlet reported.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict

from .clustering import Story
from .framing import FramingResult, Lexicon
from .models import Article
from .text import entities, extract_quantities

_VOICE_AGENCY = {"active": 1.0, "passive_by": 0.5, "passive_agentless": -0.5, "intransitive": -1.0}


def structural_agency(f: FramingResult, axis: str = "death") -> float | None:
    """+1 when deaths are described with the actor named in active voice, -1 when no actor is named at all."""
    vals = [_VOICE_AGENCY[m.voice] for m in f.mentions
            if m.axis == axis and not m.in_quote and m.voice in _VOICE_AGENCY]
    return round(sum(vals) / len(vals), 3) if vals else None


def compare_story(story: Story, articles: list[Article], framings: list[FramingResult], lexicon: Lexicon) -> dict:
    by_outlet: dict[str, list[int]] = defaultdict(list)
    for i in story.members:
        by_outlet[articles[i].outlet].append(i)
    outlets = sorted(by_outlet)

    axes_out = []
    for axis_name in lexicon.comparison_axes:
        axis = lexicon.axes[axis_name]
        rows = {}
        for outlet in outlets:
            counts: Counter = Counter()
            mentions = []
            for i in by_outlet[outlet]:
                for m in framings[i].mentions:
                    if m.axis == axis_name and not m.in_quote:
                        counts[m.term] += 1
                        mentions.append(m)
            if not counts:
                continue
            row = {
                "terms": dict(counts.most_common()),
                "mean_charge": round(statistics.fmean(m.charge for m in mentions), 3),
                "mean_valence": round(statistics.fmean(m.valence for m in mentions), 3),
                "mean_agency": round(statistics.fmean(m.agency for m in mentions), 3),
                "mean_certainty": round(statistics.fmean(m.certainty for m in mentions), 3),
                "headline_terms": sorted({m.term for m in mentions if m.in_headline}),
            }
            if axis.voice:
                vals = [_VOICE_AGENCY[m.voice] for m in mentions if m.voice in _VOICE_AGENCY]
                row["structural_agency"] = round(statistics.fmean(vals), 3) if vals else None
                row["voices"] = dict(Counter(m.voice for m in mentions))
            rows[outlet] = row
        if len(rows) < 2:
            continue  # nothing to compare
        outlets_per_term = Counter(t for r in rows.values() for t in r["terms"])
        consensus = sorted(outlets_per_term, key=lambda t: (-outlets_per_term[t], axis.terms[t].charge))[0]
        neutral = min(outlets_per_term, key=lambda t: axis.terms[t].charge)
        notes = []
        for outlet, r in rows.items():
            others = [o for k, o in rows.items() if k != outlet]
            other_counts: Counter = Counter()
            for o in others:
                other_counts.update(o["terms"])
            others_common = other_counts.most_common(1)[0][0]
            dc = r["mean_charge"] - statistics.median(o["mean_charge"] for o in others)
            dv = r["mean_valence"] - statistics.median(o["mean_valence"] for o in others)
            loud = sorted(r["terms"], key=lambda t: -axis.terms[t].charge)
            calm = sorted(r["terms"], key=lambda t: axis.terms[t].charge)
            if dc >= 0.25:
                notes.append({"outlet": outlet, "kind": "more_charged",
                              "text": f"{outlet} used more charged words ({', '.join(loud[:2])}) than the other outlets "
                                      f"(who mostly used '{others_common}')."})
            elif dc <= -0.25 and others_common not in r["terms"]:
                notes.append({"outlet": outlet, "kind": "softer",
                              "text": f"{outlet} used calmer words ({', '.join(calm[:2])}) than the other outlets "
                                      f"(who mostly used '{others_common}')."})
            if dv <= -0.4:
                notes.append({"outlet": outlet, "kind": "hostile",
                              "text": f"{outlet}'s wording casts the people involved more negatively ({', '.join(loud[:2])})."})
            elif dv >= 0.4:
                notes.append({"outlet": outlet, "kind": "sympathetic",
                              "text": f"{outlet}'s wording casts the people involved more sympathetically ({', '.join(loud[:2])})."})
            if axis.voice and r.get("structural_agency") is not None:
                others = [o["structural_agency"] for k, o in rows.items()
                          if k != outlet and o.get("structural_agency") is not None]
                if others and r["structural_agency"] <= -0.5 and statistics.fmean(others) >= 0.25:
                    notes.append({"outlet": outlet, "kind": "agentless",
                                  "text": f"{outlet} described the deaths without saying who caused them "
                                          f"(passive or 'died'), while other outlets named an actor."})
                elif others and r["structural_agency"] >= 0.75 and statistics.fmean(others) <= -0.25:
                    notes.append({"outlet": outlet, "kind": "assigns_actor",
                                  "text": f"{outlet} named who caused the deaths in active voice, while other outlets did not."})
        axes_out.append({
            "axis": axis_name, "label": axis.label, "question": axis.question,
            "rows": rows, "consensus_term": consensus, "neutral_term": neutral,
            "spread": round(max(r["mean_charge"] for r in rows.values()) - min(r["mean_charge"] for r in rows.values()), 3),
            "notes": notes,
        })
    axes_out.sort(key=lambda a: -a["spread"])

    facts = compare_facts(story, articles)
    return {"outlets": outlets, "axes": axes_out, **facts}


def _outlet_facts(article: Article, outlet_names: set[str]) -> tuple[set[str], dict[str, set[float]]]:
    ents = {e.replace("'s", "").strip() for e in entities(article.full)}
    ents = {e for e in ents if e and e not in outlet_names and len(e) > 2}
    nums: dict[str, set[float]] = defaultdict(set)
    for q in extract_quantities(article.full):
        if q["key"] and " " in q["key"] and not q["unit"]:  # event-tied figures only
            nums[q["key"]].add(q["value"])
    return ents, nums


def compare_facts(story: Story, articles: list[Article]) -> dict:
    outlet_names = {a.outlet.lower() for a in articles}
    ents_by: dict[str, set[str]] = defaultdict(set)
    nums_by: dict[str, dict[str, set[float]]] = defaultdict(lambda: defaultdict(set))
    for i in story.members:
        e, n = _outlet_facts(articles[i], outlet_names)
        ents_by[articles[i].outlet] |= e
        for noun, vals in n.items():
            nums_by[articles[i].outlet][noun] |= vals
    n_out = len(ents_by)
    ent_counts = Counter(e for s in ents_by.values() for e in s)
    need = max(2, (n_out + 1) // 2)
    consensus_entities = [e for e, c in ent_counts.most_common() if c >= need]
    # drop names already contained in a longer one ("reyes" when we have "dana reyes")
    consensus_entities = [e for e in consensus_entities
                          if not any(e != o and set(e.split()) <= set(o.split()) for o in consensus_entities)][:15]
    texts = " ".join(articles[i].full for i in story.members)
    display = {}
    for e in consensus_entities:
        m = re.search(r"(?<!\w)" + re.escape(e) + r"(?!\w)", texts, re.IGNORECASE)
        display[e] = m.group(0) if m else e.title()

    figures: dict[str, dict[str, list[float]]] = defaultdict(dict)
    for outlet, nouns in nums_by.items():
        for noun, vals in nouns.items():
            figures[noun][outlet] = sorted(vals)
    out = []
    for key, per in sorted(figures.items()):
        if len(per) < 2:
            continue
        support = Counter(v for vals in per.values() for v in set(vals))
        value, n = support.most_common(1)[0]
        differ = {o: vals for o, vals in sorted(per.items()) if value not in vals}
        out.append({
            "figure": key,
            "consensus": value if n >= 2 else None,
            "agree": sorted(o for o, vals in per.items() if value in vals) if n >= 2 else [],
            "differ": differ if n >= 2 else {o: v for o, v in sorted(per.items())},
        })
    return {"consensus_entities": consensus_entities, "entity_display": display, "figures": out}
