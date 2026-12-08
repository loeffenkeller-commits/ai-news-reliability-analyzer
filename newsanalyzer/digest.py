"""Daily digest: the day's important news, what actually happened, and how it was spun.

Sections
    1. Quick take        - three lines you can read in five seconds
    2. Top stories       - ranked by how many outlets covered them (overhyped stories excluded)
    3. Blown out of proportion / heavily slanted
                         - loud coverage with little substance, or outlets describing the
                           same facts in very different words
    4. Outlet scorecard  - today's reliability scores

Every story card shows: what happened (sentences most outlets agree on), the facts
outlets agree on, figures they disagree on, how each outlet worded it, and the best
and most loaded coverage to read.
"""

from __future__ import annotations

import colorsys
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from jinja2 import Environment, FileSystemLoader, select_autoescape

TEMPLATES = Path(__file__).resolve().parent / "templates"


def charge_hex(charge: float) -> str:
    """Email-safe hex color: neutral = green-grey, loaded = amber, very loaded = red."""
    c = max(0.0, min(1.0, float(charge)))
    h, l, s = (150 - 150 * c) / 360.0, 0.42, (35 + 40 * c) / 100.0
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def score_hex(score: float) -> str:
    s = max(0.0, min(100.0, float(score))) / 100.0
    r, g, b = colorsys.hls_to_rgb((10 + 130 * s) / 360.0, 0.40, 0.60)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def figure_text(key: str, value: float) -> str:
    """'people dead', 3 -> '3 people dead'; 'officer injured', 12 -> '12 officers injured'."""
    v = f"{value:g}"
    noun, _, event = key.partition(" ")
    if noun != "people" and value != 1 and not noun.endswith("s"):
        noun += "s"
    return f"{v} {noun} {event}".strip()


def _framing_groups(axis: dict, terms: dict, max_groups: int = 5) -> list[dict]:
    """Group outlets by the word they leaned on most, ordered from neutral to loaded."""
    groups: dict[str, list[str]] = {}
    for outlet, row in axis["rows"].items():
        top = sorted(row["terms"].items(), key=lambda kv: (-kv[1], -terms[f"{axis['axis']}:{kv[0]}"]["charge"]))[0][0]
        groups.setdefault(top, []).append(outlet)
    out = []
    for term, outlets in sorted(groups.items(), key=lambda kv: terms[f"{axis['axis']}:{kv[0]}"]["charge"]):
        ch = terms[f"{axis['axis']}:{term}"]["charge"]
        out.append({"term": term, "outlets": sorted(outlets), "charge": ch, "color": charge_hex(ch)})
    return out[:max_groups]


def _card(story: dict, result: dict, terms: dict) -> dict:
    arts = result["articles"]
    cmp = story.get("comparison") or {}
    ranked = story["articles"]
    best = arts[ranked[0]]
    loudest = max(ranked, key=lambda i: arts[i]["framing"]["metrics"]["loaded_per_100w"])
    loud = arts[loudest]
    agreed, disputed = [], []
    for f in cmp.get("figures", []):
        if f["consensus"] is not None:
            agreed.append(figure_text(f["figure"], f["consensus"]))
            for o, vals in f["differ"].items():
                disputed.append(f"{o} says {', '.join(figure_text(f['figure'], v) for v in vals)} "
                                f"(others: {f['consensus']:g})")
        else:
            disputed.append("Outlets disagree: " + "; ".join(
                f"{o} {', '.join(f'{v:g}' for v in vals)}" for o, vals in f["differ"].items()) + f" ({f['figure']})")
    framing = []
    for ax in cmp.get("axes", []):
        if ax["spread"] < 0.2 and not ax["notes"]:
            continue
        groups = _framing_groups(ax, terms)
        if len(groups) >= 2:
            framing.append({"label": ax["label"], "groups": groups})
        if len(framing) >= 3:
            break
    loud_headlines = []
    for i in sorted(ranked, key=lambda i: -arts[i]["framing"]["metrics"]["headline_loaded"]):
        if arts[i]["framing"]["metrics"]["headline_loaded"] > 0 and len(loud_headlines) < 2:
            loud_headlines.append({"outlet": arts[i]["outlet"], "title": arts[i]["title"], "url": arts[i]["url"]})
    summary_outlets = sorted({s["outlet"] for s in story.get("summary", [])})
    return {
        "id": story["id"],
        "headline": story.get("neutral_headline") or story["headline"],
        "n_outlets": len(story["outlets"]),
        "n_articles": story["n_articles"],
        "summary": " ".join(s["text"] for s in story.get("summary", [])),
        "summary_sources": summary_outlets,
        "agreed": agreed[:4],
        "names": [cmp.get("entity_display", {}).get(n, n.title()) for n in cmp.get("consensus_entities", [])[:5]],
        "disputed": disputed[:3],
        "framing": framing,
        "spin": story.get("slant", {}).get("notes", [])[:3],
        "slanted": story.get("slant", {}).get("heavy", False),
        "hype": story.get("hype", {}),
        "loud_headlines": loud_headlines,
        "best": {"outlet": best["outlet"], "title": best["title"], "url": best["url"],
                 "score": best["reliability"]["score"], "color": score_hex(best["reliability"]["score"])},
        "loudest": None if loudest == ranked[0] or loud["framing"]["metrics"]["loaded_per_100w"] < 0.5 else
        {"outlet": loud["outlet"], "title": loud["title"], "url": loud["url"], "score": loud["reliability"]["score"],
         "color": score_hex(loud["reliability"]["score"])},
    }


def select_stories(result: dict, max_top: int = 6, max_flagged: int = 5) -> tuple[list[dict], list[dict]]:
    stories = result["stories"]
    top = sorted((s for s in stories if s["multi_outlet"] and not s["hype"]["overblown"]),
                 key=lambda s: -s["importance"])[:max_top]
    top_ids = {s["id"] for s in top}
    overblown = sorted((s for s in stories if s["hype"]["overblown"]), key=lambda s: -s["hype"]["score"])
    slanted = sorted((s for s in stories if s["slant"]["heavy"] and s["id"] not in top_ids and not s["hype"]["overblown"]),
                     key=lambda s: -s["slant"]["spread"])
    return top, (overblown + slanted)[:max_flagged]


def build_digest(result: dict, report_url: str | None = None, max_top: int = 6, max_flagged: int = 5,
                 tz: str = "America/New_York") -> dict:
    """Return {'subject', 'html', 'text'} for the daily email."""
    try:
        now = datetime.fromisoformat(result["generated_at"]).astimezone(ZoneInfo(tz))
    except Exception:
        now = datetime.now(timezone.utc)
    terms = {f"{ax}:{t}": sc for ax, spec in result["lexicon_axes"].items() for t, sc in spec["terms"].items()}
    top, flagged = select_stories(result, max_top, max_flagged)
    top_cards = [_card(s, result, terms) for s in top]
    flagged_cards = [_card(s, result, terms) for s in flagged]

    outlets = [o for o in result["outlets"] if o["articles"] >= 2 and not o.get("limited_text")] or result["outlets"]
    calmest = max(outlets, key=lambda o: o["score"]) if outlets else None
    loudest = max(outlets, key=lambda o: o["loaded_per_100w"]) if outlets else None
    quick = []
    if top_cards:
        quick.append(("Biggest story", f"{top_cards[0]['headline']} ({top_cards[0]['n_outlets']} outlets)"))
    over = [c for c in flagged_cards if c["hype"].get("overblown")]
    if over:
        quick.append(("Most overblown", over[0]["headline"]))
    if calmest:
        quick.append(("Most reliable", f"{calmest['outlet']} (score {calmest['score']:.0f})"))
    if loudest and loudest["loaded_per_100w"] > 0:
        quick.append(("Most loaded", f"{loudest['outlet']} ({loudest['loaded_per_100w']:.1f} charged words per 100)"))
    scoreboard = [{"outlet": o["outlet"], "score": o["score"],
                   "color": "#9ca3af" if o.get("limited_text") else score_hex(o["score"]),
                   "loaded": o["loaded_per_100w"], "articles": o["articles"], "limited": o.get("limited_text", False),
                   "charged": o["top_charged_terms"][:3]} for o in result["outlets"]]

    ctx = {
        "date_long": now.strftime("%A, %B ") + str(now.day),
        "date_short": now.strftime("%a %b ") + str(now.day),
        "counts": result["counts"],
        "topic": result.get("topic"),
        "quick": quick,
        "top": top_cards,
        "flagged": flagged_cards,
        "scoreboard": scoreboard,
        "report_url": report_url,
    }
    n_over = sum(1 for c in flagged_cards if c["hype"].get("overblown"))
    subject = f"News check {ctx['date_short']}: {len(top_cards)} top stories"
    if n_over:
        subject += f", {n_over} overblown"
    if top_cards:
        lead = top_cards[0]["headline"]
        subject += f" · {lead[:70]}{'…' if len(lead) > 70 else ''}"

    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html", "j2"]))
    env.filters["score_hex"] = score_hex
    html = env.get_template("digest_email.html.j2").render(**ctx)
    return {"subject": subject, "html": html, "text": _plain_text(ctx)}


def _plain_text(ctx: dict) -> str:
    L = [f"DAILY NEWS CHECK - {ctx['date_long']}",
         f"{len(ctx['top'])} top stories from {ctx['counts']['outlets']} outlets ({ctx['counts']['articles']} articles)", ""]
    for label, text in ctx["quick"]:
        L.append(f"* {label}: {text}")

    def card(c, n, flagged=False):
        L.append("")
        L.append(f"{n}. {c['headline']}  [{c['n_outlets']} outlets, {c['n_articles']} articles]")
        if flagged and c["hype"].get("overblown"):
            L.append(f"   OVERBLOWN (hype {c['hype']['score']:.0f}/100)")
            for r in c["hype"]["reasons"]:
                L.append(f"   - {r}")
        if c["summary"]:
            L.append(f"   What happened: {c['summary']}")
        if c["agreed"] or c["names"]:
            L.append(f"   Agreed: {', '.join(c['agreed'] + c['names'])}")
        for d in c["disputed"]:
            L.append(f"   Disputed: {d}")
        for f in c["framing"]:
            L.append(f"   {f['label']}: " + " | ".join(f"\"{g['term']}\" - {', '.join(g['outlets'])}" for g in f["groups"]))
        for s in c["spin"]:
            L.append(f"   Spin: {s}")
        for h in c["loud_headlines"] if flagged else []:
            L.append(f"   Loud version ({h['outlet']}): {h['title']}")
        L.append(f"   Best read: {c['best']['outlet']} ({c['best']['score']:g}) {c['best']['url']}")

    if ctx["top"]:
        L += ["", "TOP STORIES", "-----------"]
        for n, c in enumerate(ctx["top"], 1):
            card(c, n)
    if ctx["flagged"]:
        L += ["", "BLOWN OUT OF PROPORTION / HEAVILY SLANTED", "-----------------------------------------"]
        for n, c in enumerate(ctx["flagged"], 1):
            card(c, n, flagged=True)
    L += ["", "OUTLET SCORECARD (text-based reliability, 0-100)"]
    for o in ctx["scoreboard"]:
        note = "  [paywalled: summaries only, score not meaningful]" if o["limited"] else ""
        L.append(f"  {o['score']:5.1f}  {o['outlet']}  ({o['articles']} articles, {o['loaded']:.1f} loaded words/100){note}")
    if ctx["report_url"]:
        L += ["", f"Full report: {ctx['report_url']}"]
    L += ["", "Scores describe how stories are written (sourcing, wording, agreement between outlets), not whether they are true."]
    return "\n".join(L)


def write_digest(result: dict, out_dir: str | Path, report_url: str | None = None, **kw) -> dict:
    d = build_digest(result, report_url=report_url, **kw)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "digest.html").write_text(d["html"], encoding="utf-8")
    (out / "digest.txt").write_text(d["subject"] + "\n\n" + d["text"], encoding="utf-8")
    return d


def load_result(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
