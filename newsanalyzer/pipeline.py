"""End-to-end analysis: articles in, structured results out."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np

from . import __version__
from .clustering import DEFAULT_GROUPING, group_stories
from .compare import compare_story
from .framing import Lexicon, analyze as analyze_framing
from .models import Article
from .reliability import LABELS, WEIGHTS, score_articles, score_outlets
from .signals import add_signals
from .style import style_features
from .summarize import neutral_headline, summarize_story
from .vectors import DEFAULT_MODEL, build_spaces

log = logging.getLogger(__name__)


def analyze(
    articles: list[Article],
    lexicon_path: str | None = None,
    embedder: str = "auto",
    model_name: str = DEFAULT_MODEL,
    sources: list[dict] | None = None,
    prior_weight: float = 0.0,
    grouping: dict | None = None,
    cut: float = 0.5,
    max_hours_apart: float = 96.0,
    title: str = "News Reliability Report",
    topic: str | None = None,
) -> dict:
    articles = [a for a in articles if a.title and (a.body or a.title)]
    lexicon = Lexicon(lexicon_path)
    log.info("Analyzing word choice in %d articles", len(articles))
    framings = [analyze_framing(a.title, a.body, lexicon) for a in articles]
    styles = [style_features(a.title, a.body) for a in articles]

    log.info("Building vector spaces")
    spaces = build_spaces(articles, framings, styles, lexicon, embedder=embedder, model_name=model_name)

    log.info("Grouping articles into stories")
    stories, fused, probs = group_stories(articles, spaces, grouping or DEFAULT_GROUPING,
                                          max_hours_apart=max_hours_apart, cut=cut)

    log.info("Scoring reliability")
    scores = score_articles(articles, framings, styles, stories, lexicon)
    outlets = score_outlets(articles, scores, framings, sources, prior_weight)

    story_dicts = []
    for s in stories:
        ranked = sorted(s.members, key=lambda i: -scores[i]["score"])
        entry = {
            "id": s.id,
            "headline": s.headline,
            "keywords": s.keywords,
            "outlets": sorted(set(s.outlets)),
            "n_articles": len(s.members),
            "multi_outlet": s.multi_outlet,
            "confidence": s.confidence,
            "agreement": s.agreement,
            "cohesion": s.cohesion,
            "articles": ranked,
            "most_reliable": ranked[0] if ranked else None,
        }
        consensus_entities, consensus_figures = None, None
        if s.multi_outlet:
            entry["comparison"] = compare_story(s, articles, framings, lexicon)
            entry["pairs"] = _pair_table(s.members, articles, spaces, fused)
            consensus_entities = entry["comparison"]["consensus_entities"]
            consensus_figures = {f["figure"]: f["consensus"] for f in entry["comparison"]["figures"]
                                 if f["consensus"] is not None}
        entry["summary"] = summarize_story(ranked, articles, framings, scores, consensus_entities, consensus_figures)
        entry["neutral_headline"] = neutral_headline(ranked, articles, framings, scores, s.headline)
        story_dicts.append(entry)

    article_dicts = []
    for i, a in enumerate(articles):
        article_dicts.append({
            "index": i,
            "id": a.id,
            "outlet": a.outlet,
            "title": a.title,
            "url": a.url,
            "published": a.published,
            "authors": a.authors,
            "full_text": a.full_text,
            "words": framings[i].word_count,
            "is_opinion": a.is_opinion,
            "excerpt": (a.body[:320] + "...") if len(a.body) > 320 else a.body,
            "framing": framings[i].to_dict(),
            "style": {k: round(v, 3) for k, v in styles[i].items()},
            "reliability": scores[i],
        })

    result = {
        "title": title,
        "topic": topic,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": __version__,
        "counts": {
            "articles": len(articles),
            "outlets": len({a.outlet for a in articles}),
            "stories": sum(1 for s in story_dicts if s["multi_outlet"]),
            "single_outlet": sum(1 for s in story_dicts if not s["multi_outlet"]),
            "full_text": sum(1 for a in articles if a.full_text),
        },
        "vector_spaces": [
            {"name": sp.name, "role": sp.role, "description": sp.description, "backend": sp.backend,
             "weight": (grouping or DEFAULT_GROUPING).get(sp.name, {}).get("weight")}
            for sp in spaces.values()
        ],
        "weights": WEIGHTS,
        "component_labels": LABELS,
        "lexicon_axes": {k: {"label": v.label, "question": v.question, "marker": v.marker,
                             "terms": {t.name: t.scores() for t in v.terms.values()}}
                         for k, v in lexicon.axes.items()},
        "outlets": outlets,
        "stories": story_dicts,
        "articles": article_dicts,
    }
    add_signals(result)
    return result


def _pair_table(members, articles, spaces, fused) -> list[dict]:
    """Per-pair similarity in every vector space (shows whether the spaces agree)."""
    rows = []
    for k, i in enumerate(members):
        for j in members[k + 1:]:
            if articles[i].outlet == articles[j].outlet:
                continue
            rows.append({
                "a": i, "b": j,
                "fused": round(float(fused[i, j]), 3),
                "similarity": {n: round(float(sp.similarity[i, j]), 3) for n, sp in spaces.items()},
            })
    rows.sort(key=lambda r: -r["fused"])
    return rows[:30]


def to_jsonable(obj):
    """Convert numpy types for json.dumps."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
