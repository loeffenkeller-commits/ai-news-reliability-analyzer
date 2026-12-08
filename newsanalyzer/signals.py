"""Story-level signals: how important a story is, and whether it was blown out of proportion.

Importance
    Mostly breadth: how many different outlets covered it. A story that most
    newsrooms independently chose to cover is usually the day's real news.
    Hard outcomes (people killed or injured, arrests, displacement) add weight.

Overhype ("a small thing the media blew way past what it should be")
    Compares how *loud* the coverage is with how much *substance* it has:
      heat         loaded and sensational words per 100 words
      vs. the day  heat compared with the day's typical story
      headlines    headlines more dramatic than the articles under them
      speculation  hedging ("reportedly") and anonymous sources
      opinion      share of the coverage that is commentary / opinion voice
      thin facts   few names and figures the outlets agree on, per article
    It also names the outlets pushing it hardest (much louder than the others,
    or running several pieces when others ran one).

Slant
    How far apart the outlets' word choices were on the same facts (e.g. one
    says "demonstrators", another "thugs").
"""

from __future__ import annotations

import math
import statistics
from collections import Counter

_HARD_OUTCOMES = {"people dead": 1.0, "people injured": 0.6, "officer injured": 0.5, "people arrested": 0.5,
                  "people displaced": 0.6}


def _sat(x: float, scale: float) -> float:
    return 1.0 - math.exp(-max(0.0, x) / scale)


def _heat(m: dict) -> float:
    return m["loaded_per_100w"] + 0.5 * m["sensational_per_100w"] + 0.6 * m["boosters_per_100w"]


def add_signals(result: dict) -> None:
    """Annotate result['stories'] in place with 'importance', 'hype' and 'slant'."""
    arts = result["articles"]
    stories = result["stories"]
    if not stories:
        return
    heats = {s["id"]: statistics.fmean(_heat(arts[i]["framing"]["metrics"]) for i in s["articles"]) for s in stories}
    multi_heats = [heats[s["id"]] for s in stories if s["n_articles"] >= 2] or list(heats.values())
    baseline = max(0.4, statistics.median(multi_heats))
    max_outlets = max(len(s["outlets"]) for s in stories)

    for s in stories:
        idx = s["articles"]
        metrics = [arts[i]["framing"]["metrics"] for i in idx]
        n_art, n_out = len(idx), len(s["outlets"])
        cmp = s.get("comparison") or {}

        # ---- substance
        figures = cmp.get("figures", [])
        agreed_figs = [f for f in figures if f.get("consensus") is not None]
        n_entities = len(cmp.get("consensus_entities", []))
        if not cmp:  # single outlet: use its own specificity
            n_entities = round(statistics.fmean(arts[i]["style"]["entities_per_100w"] for i in idx))
        facts = min(n_entities, 8) + 2 * len(agreed_figs)
        facts_per_article = facts / n_art
        severity = max([_HARD_OUTCOMES.get(f["figure"], 0.0) for f in figures] + [0.0])

        # ---- loudness
        heat = heats[s["id"]]
        head_gap = statistics.fmean(max(0.0, m["mean_charge_headline"] - m["mean_charge_body"]) for m in metrics)
        head_loud = statistics.fmean(m["headline_loaded_per_10w"] for m in metrics)
        speculation = statistics.fmean(m["hedging_per_100w"] + m["anonymous_per_100w"] for m in metrics)
        opinion = statistics.fmean(1.0 if (arts[i]["is_opinion"] or arts[i]["reliability"]["components"]["objectivity"] < 0.4)
                                   else 0.0 for i in idx)
        parts = {
            "heat": _sat(heat, 1.5),
            "vs_day": min(1.0, max(0.0, (heat / baseline - 1.0) / 3.0)),
            "headlines": _sat(head_gap + 0.3 * head_loud, 0.35),
            "speculation": _sat(speculation, 0.8),
            "opinion": opinion,
            "thin_facts": 1.0 - _sat(facts_per_article, 1.2),
        }
        weights = {"heat": 0.28, "vs_day": 0.14, "headlines": 0.14, "speculation": 0.12, "opinion": 0.14, "thin_facts": 0.18}
        hype = 100 * sum(weights[k] * v for k, v in parts.items())

        # ---- who is pushing it
        by_outlet = Counter(arts[i]["outlet"] for i in idx)
        outlet_heat = {o: statistics.fmean(_heat(arts[i]["framing"]["metrics"]) for i in idx if arts[i]["outlet"] == o)
                       for o in by_outlet}
        med = statistics.median(outlet_heat.values())
        pushers = []
        for o, h in sorted(outlet_heat.items(), key=lambda kv: -kv[1]):
            others_max = max([c for k, c in by_outlet.items() if k != o] or [0])
            louder = h >= max(1.5, 2 * med) and h >= 1.5
            volume = by_outlet[o] >= 2 and by_outlet[o] >= 2 * max(1, others_max)
            if louder or volume:
                why = []
                if louder:
                    why.append(f"{h:.1f} loaded words per 100")
                if volume:
                    why.append(f"{by_outlet[o]} pieces")
                pushers.append({"outlet": o, "why": ", ".join(why)})

        overblown = (n_art >= 2 and hype >= 50 and severity < 1.0
                     and (parts["thin_facts"] >= 0.35 or parts["opinion"] >= 0.4 or parts["speculation"] >= 0.5))
        reasons = []
        if parts["heat"] >= 0.6:
            ratio = heat / baseline
            reasons.append(f"Very loaded coverage: {heat:.1f} charged words per 100"
                           + (f" ({ratio:.0f}x a typical story today)" if ratio >= 1.8 else ""))
        if parts["headlines"] >= 0.5:
            reasons.append("Headlines are more dramatic than the articles under them")
        if parts["thin_facts"] >= 0.35:
            reasons.append(f"Thin on facts: only {facts} confirmed details across {n_art} article{'s' if n_art != 1 else ''}")
        if parts["speculation"] >= 0.5:
            reasons.append("Leans on speculation and unnamed sources")
        if parts["opinion"] >= 0.3:
            reasons.append(f"{round(100 * parts['opinion'])}% of the coverage is opinion or commentary voice")
        if n_out == 1 and n_art >= 2:
            reasons.append(f"Only {s['outlets'][0]} covered it, with {n_art} pieces")
        for p in pushers:
            reasons.append(f"Pushed hardest by {p['outlet']} ({p['why']})")

        # ---- slant: how differently outlets worded the same story
        axes = cmp.get("axes", [])
        spread = max([a["spread"] for a in axes] + [0.0])
        priority = {"hostile": 0, "sympathetic": 0, "agentless": 1, "assigns_actor": 1, "more_charged": 2}
        slant_notes = sorted((n for a in axes for n in a["notes"] if n["kind"] in priority),
                             key=lambda n: priority[n["kind"]])

        importance = 100 * (0.62 * (n_out / max_outlets) + 0.18 * _sat(n_art, 4) + 0.20 * severity)
        if overblown:
            importance *= 0.5  # loud is not the same as important

        s["importance"] = round(importance, 1)
        s["hype"] = {"score": round(hype, 1), "overblown": overblown, "parts": {k: round(v, 3) for k, v in parts.items()},
                     "reasons": reasons, "pushers": pushers, "facts": facts, "heat": round(heat, 2),
                     "day_baseline": round(baseline, 2)}
        s["slant"] = {"spread": round(spread, 3), "heavy": spread >= 0.5 and bool(slant_notes),
                      "notes": [n["text"] for n in slant_notes][:6]}
