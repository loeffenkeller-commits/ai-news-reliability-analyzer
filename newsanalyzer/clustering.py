"""Group articles from different outlets that cover the same story.

Each grouping vector space turns its similarity into a match probability
(a soft vote around that space's threshold). The votes are averaged with
weights, so two articles are only grouped when several independent
representations agree they describe the same event.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .models import Article
from .vectors import VectorSpace

DEFAULT_GROUPING = {
    # weight in the fused score, similarity at which this space "votes yes" (p = 0.5)
    "semantic": {"weight": 0.40, "threshold": 0.50, "threshold_lsa": 0.15},
    "keywords": {"weight": 0.25, "threshold": 0.10},
    "entities": {"weight": 0.25, "threshold": 0.15},
    "phrasing": {"weight": 0.10, "threshold": 0.03},
}


@dataclass
class Story:
    id: int
    members: list[int]
    outlets: list[str]
    headline: str
    keywords: list[str]
    confidence: float
    agreement: dict[str, float]  # share of member pairs each space voted "same story" for
    cohesion: dict[str, float]  # mean pairwise similarity inside the story, per space
    framing_spread: dict[str, float] = field(default_factory=dict)

    @property
    def multi_outlet(self) -> bool:
        return len(set(self.outlets)) >= 2


def _threshold(space: VectorSpace, cfg: dict) -> float:
    if space.name == "semantic" and not space.backend.startswith("sentence-transformers"):
        return cfg.get("threshold_lsa", cfg["threshold"])
    return cfg["threshold"]


def match_probabilities(spaces: dict[str, VectorSpace], grouping: dict | None = None) -> dict[str, np.ndarray]:
    grouping = grouping or DEFAULT_GROUPING
    probs = {}
    for name, cfg in grouping.items():
        if name not in spaces:
            continue
        S = spaces[name].similarity
        t = _threshold(spaces[name], cfg)
        softness = max(t / 4.0, 0.01)
        P = 1.0 / (1.0 + np.exp(-(S - t) / softness))
        np.fill_diagonal(P, 1.0)
        probs[name] = P
    return probs


def fuse(probs: dict[str, np.ndarray], grouping: dict | None = None) -> np.ndarray:
    grouping = grouping or DEFAULT_GROUPING
    total = sum(grouping[n]["weight"] for n in probs)
    return sum(grouping[n]["weight"] * P for n, P in probs.items()) / total


def _timestamp(a: Article) -> float | None:
    try:
        return datetime.fromisoformat(a.published).timestamp() if a.published else None
    except ValueError:
        return None


def group_stories(
    articles: list[Article],
    spaces: dict[str, VectorSpace],
    grouping: dict | None = None,
    max_hours_apart: float = 96.0,
    cut: float = 0.5,
) -> tuple[list[Story], np.ndarray, dict[str, np.ndarray]]:
    """Cluster articles into stories. Returns (stories, fused probability matrix, per-space probabilities)."""
    n = len(articles)
    if n == 0:
        return [], np.zeros((0, 0)), {}
    grouping = grouping or DEFAULT_GROUPING
    probs = match_probabilities(spaces, grouping)
    fused = fuse(probs, grouping)
    # never group articles published too far apart (unknown dates are allowed)
    ts = np.array([_timestamp(a) if _timestamp(a) is not None else np.nan for a in articles])
    apart = np.abs(ts[:, None] - ts[None, :]) / 3600.0
    fused[np.nan_to_num(apart, nan=0.0) > max_hours_apart] = 0.0
    if n == 1:
        labels = np.array([0])
    else:
        model = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                        distance_threshold=1.0 - cut)
        labels = model.fit_predict(np.clip(1.0 - fused, 0.0, 1.0))

    stories: list[Story] = []
    for label in sorted(set(labels), key=lambda l: -int((labels == l).sum())):
        members = [int(i) for i in np.where(labels == label)[0]]
        stories.append(_describe(len(stories), members, articles, spaces, probs, fused))
    stories.sort(key=lambda s: (-len(set(s.outlets)), -len(s.members), -s.confidence))
    for i, s in enumerate(stories):
        s.id = i + 1
    return stories, fused, probs


def _describe(sid, members, articles, spaces, probs, fused) -> Story:
    pairs = [(i, j) for k, i in enumerate(members) for j in members[k + 1:]]
    agreement, cohesion = {}, {}
    for name, sp in spaces.items():
        if pairs:
            cohesion[name] = round(float(np.mean([sp.similarity[i, j] for i, j in pairs])), 3)
        if name in probs and pairs:
            agreement[name] = round(float(np.mean([probs[name][i, j] >= 0.5 for i, j in pairs])), 3)
    confidence = round(float(np.mean([fused[i, j] for i, j in pairs])), 3) if pairs else 0.0

    sem = spaces["semantic"].similarity
    rep = max(members, key=lambda i: sem[i, members].mean()) if len(members) > 1 else members[0]
    keywords: list[str] = []
    kw = spaces.get("keywords")
    if kw is not None and kw.matrix is not None and kw.features:
        centroid = np.asarray(kw.matrix[members].mean(axis=0)).ravel()
        top = centroid.argsort()[::-1]
        for idx in top:
            term = kw.display.get(kw.features[idx], kw.features[idx])
            if not any(term in k or k in term for k in keywords):
                keywords.append(term)
            if len(keywords) >= 6:
                break
    return Story(id=sid, members=members, outlets=[articles[i].outlet for i in members],
                 headline=articles[rep].title, keywords=keywords, confidence=confidence,
                 agreement=agreement, cohesion=cohesion)
