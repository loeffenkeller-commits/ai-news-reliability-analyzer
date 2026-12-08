"""Core data structures shared across the pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass
class Article:
    """One news article from one outlet."""

    outlet: str
    url: str
    title: str
    summary: str = ""
    text: str = ""
    published: str | None = None  # ISO-8601 string (UTC) when known
    authors: list[str] = field(default_factory=list)
    feed: str = ""
    full_text: bool = False  # True when `text` came from the article page itself
    id: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            key = (self.url or f"{self.outlet}|{self.title}").encode("utf-8")
            self.id = hashlib.sha1(key).hexdigest()[:12]

    @property
    def body(self) -> str:
        """Best available body text (full text, otherwise the feed summary)."""
        return self.text.strip() or self.summary.strip()

    @property
    def full(self) -> str:
        """Headline plus body, used by most of the analysis."""
        return f"{self.title.strip()}.\n\n{self.body}".strip()

    @property
    def is_opinion(self) -> bool:
        url = (self.url or "").lower()
        markers = ("/opinion", "/opinions", "/commentary", "/editorial", "/op-ed", "/column", "/blogs/")
        return any(m in url for m in markers)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Article":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in allowed})


def save_articles(articles: Iterable[Article], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [a.to_dict() for a in articles]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_articles(path: str | Path) -> list[Article]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "articles" in data:
        data = data["articles"]
    return [Article.from_dict(d) for d in data]
