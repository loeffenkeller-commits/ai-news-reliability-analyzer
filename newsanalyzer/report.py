"""Write the analysis as JSON, CSV and a self-contained HTML report."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .pipeline import to_jsonable

TEMPLATES = Path(__file__).resolve().parent / "templates"


def charge_color(charge: float) -> str:
    """Neutral words are green-grey, loaded words amber, highly loaded words red."""
    c = max(0.0, min(1.0, float(charge)))
    hue = 150 - 150 * c
    sat = 35 + 40 * c
    return f"hsl({hue:.0f} {sat:.0f}% 45%)"


def score_color(score: float) -> str:
    s = max(0.0, min(100.0, float(score))) / 100.0
    hue = 10 + 130 * s
    return f"hsl({hue:.0f} 60% 42%)"


def write_json(result: dict, path: Path) -> None:
    path.write_text(json.dumps(to_jsonable(result), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(result: dict, path: Path) -> None:
    comp_keys = list(result["weights"])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["story", "outlet", "title", "url", "published", "words", "full_text", "score", "confidence",
                    *comp_keys, "loaded_per_100w", "hedging_per_100w", "agentless_share", "charged_terms"])
        for a in result["articles"]:
            rel = a["reliability"]
            charged = sorted({m["surface"] for m in a["framing"]["mentions"] if not m["in_quote"] and m["charge"] >= 0.6})
            w.writerow([rel["story"], a["outlet"], a["title"], a["url"], a["published"], a["words"], a["full_text"],
                        rel["score"], rel["confidence"], *[rel["components"].get(k, "") for k in comp_keys],
                        a["framing"]["metrics"]["loaded_per_100w"], a["framing"]["metrics"]["hedging_per_100w"],
                        a["framing"]["metrics"]["agentless_share"], "; ".join(charged)])


def write_html(result: dict, path: Path) -> None:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html", "j2"]))
    env.filters["charge_color"] = charge_color
    env.filters["score_color"] = score_color
    env.filters["pct"] = lambda v: f"{100 * float(v):.0f}%"
    env.filters["num"] = lambda v: f"{float(v):g}"
    tpl = env.get_template("report.html.j2")
    terms = {f"{ax}:{t}": s for ax, spec in result["lexicon_axes"].items() for t, s in spec["terms"].items()}
    html = tpl.render(r=result, terms=terms)
    path.write_text(html, encoding="utf-8")


def write_all(result: dict, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / "analysis.json", "csv": out / "articles.csv", "html": out / "index.html"}
    write_json(result, paths["json"])
    write_csv(result, paths["csv"])
    write_html(result, paths["html"])
    return paths


def console_summary(result: dict, max_stories: int = 8) -> str:
    lines = []
    c = result["counts"]
    lines.append(f"{c['articles']} articles from {c['outlets']} outlets -> {c['stories']} multi-outlet stories "
                 f"({c['single_outlet']} single-outlet articles). Full text for {c['full_text']}.")
    sem = next((v for v in result["vector_spaces"] if v["name"] == "semantic"), None)
    if sem:
        lines.append(f"Semantic vectors: {sem['backend']}")
    lines.append("")
    lines.append("Outlet reliability (text-based):")
    for o in result["outlets"]:
        terms = ", ".join(o["top_charged_terms"][:3])
        lines.append(f"  {o['score']:5.1f}  {o['outlet']:<28} {o['articles']:>3} articles"
                     + (f"   charged: {terms}" if terms else "")
                     + ("   [paywalled: summaries only]" if o.get("limited_text") else ""))
    arts = result["articles"]
    for s in [s for s in result["stories"] if s["multi_outlet"]][:max_stories]:
        lines.append("")
        lines.append(f"Story {s['id']}: {s['headline']}  [{', '.join(s['outlets'])}]")
        best = arts[s["most_reliable"]]
        lines.append(f"  Most reliable coverage: {best['outlet']} ({best['reliability']['score']})")
        for ax in [a for a in s["comparison"]["axes"] if a["spread"] >= 0.15 or a["notes"]][:3]:
            used = "; ".join(f"{o}: {', '.join(r['terms'])}" for o, r in ax["rows"].items())
            lines.append(f"  {ax['label']}: {used}")
    return "\n".join(lines)
