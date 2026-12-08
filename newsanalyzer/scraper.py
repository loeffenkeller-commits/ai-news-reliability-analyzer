"""Polite multi-outlet news scraper.

1. Reads each outlet's RSS / Atom feeds (config/sources.yaml).
2. Optionally downloads each article page and extracts the body text
   (JSON-LD articleBody -> trafilatura if installed -> <article>/<p> heuristics).
3. Respects robots.txt, rate-limits per host, caches pages on disk and falls back
   to the feed summary when a page is blocked or paywalled.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode
from urllib.robotparser import RobotFileParser

import requests
import yaml
from bs4 import BeautifulSoup

from .models import Article
from .text import normalize

log = logging.getLogger(__name__)

DEFAULT_UA = ("Mozilla/5.0 (compatible; NewsReliabilityAnalyzer/1.0; "
              "+https://github.com/loeffenkeller-commits/ai-news-reliability-analyzer)")

_BOILERPLATE = re.compile(
    r"(sign up|subscribe|newsletter|advertisement|cookie|all rights reserved|follow us|share this|"
    r"click here|read more|related:|getty images|copyright ©|your browser|enable javascript|"
    r"download the app|listen to this article|this article was|image caption|image source)",
    re.IGNORECASE,
)
_TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "cmpid", "ocid",
                    "ftag", "taid", "smid", "partner", "at_medium", "at_campaign", "rss", "cmp", "mod"}

try:  # optional, higher-quality extraction
    import trafilatura  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    trafilatura = None


# --------------------------------------------------------------------------- config

def load_sources(path: str | Path) -> list[dict]:
    """Load outlets from YAML: [{name, feeds: [...], enabled?: bool, prior?: 0-100}]."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    sources = data.get("sources", data) if isinstance(data, dict) else data
    out = []
    for s in sources:
        if s.get("enabled", True) is False:
            continue
        feeds = s.get("feeds") or ([s["feed"]] if s.get("feed") else [])
        if s.get("name") and feeds:
            out.append({**s, "feeds": feeds})
    return out


def canonical_url(url: str) -> str:
    """Strip tracking parameters and fragments so the same story isn't counted twice."""
    try:
        p = urlparse(url.strip())
        q = [(k, v) for k, v in parse_qsl(p.query) if k.lower() not in _TRACKING_PARAMS]
        return urlunparse((p.scheme, p.netloc.lower(), p.path.rstrip("/") or "/", "", urlencode(q), ""))
    except Exception:
        return url


# --------------------------------------------------------------------------- dates

def parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    value = value.strip()
    try:
        dt = parsedate_to_datetime(value)
    except Exception:
        dt = None
    if dt is None:
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except Exception:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# --------------------------------------------------------------------------- feed parsing

def _clean_html(fragment: str) -> str:
    if not fragment:
        return ""
    if "<" not in fragment:
        return normalize(fragment)
    soup = BeautifulSoup(fragment, "html.parser")
    for tag in soup(["script", "style", "img", "figure", "iframe"]):
        tag.decompose()
    return re.sub(r"\s+([.,;:!?])", r"\1", normalize(soup.get_text(" ")))


def parse_feed(xml: str | bytes, outlet: str, feed_url: str = "") -> list[Article]:
    """Parse RSS 2.0, RSS 1.0 (RDF) or Atom into Article objects (summary only)."""
    soup = BeautifulSoup(xml, "xml")
    items = soup.find_all(["item", "entry"])
    articles: list[Article] = []
    for it in items:
        title = _clean_html(_text(it, "title"))
        link = ""
        for l in it.find_all("link"):
            href = l.get("href")
            if href and l.get("rel") in (None, "alternate", ["alternate"]):
                link = href
                break
            if not href and l.get_text(strip=True):
                link = l.get_text(strip=True)
                break
        if not link:
            guid = it.find("guid")
            if guid and guid.get_text(strip=True).startswith("http"):
                link = guid.get_text(strip=True)
        summary = ""
        for name in ("encoded", "content", "description", "summary"):
            node = it.find(name)
            if node and node.get_text(strip=True):
                summary = _clean_html(node.get_text())
                if len(summary) > 40:
                    break
        published = None
        for name in ("pubDate", "published", "updated", "date", "issued"):
            node = it.find(name)
            if node and node.get_text(strip=True):
                dt = parse_date(node.get_text(strip=True))
                if dt:
                    published = dt.isoformat()
                    break
        authors = []
        for name in ("creator", "author"):
            for node in it.find_all(name):
                nm = node.find("name")
                val = (nm.get_text(strip=True) if nm else node.get_text(strip=True))
                if val and "@" not in val[:3]:
                    authors.append(normalize(val))
        if title and link:
            articles.append(Article(outlet=outlet, url=canonical_url(link), title=title, summary=summary,
                                    published=published, authors=sorted(set(authors)), feed=feed_url))
    return articles


def _text(node, name: str) -> str:
    child = node.find(name)
    return child.get_text() if child else ""


# --------------------------------------------------------------------------- article extraction

def extract_article(html: str, url: str = "") -> dict:
    """Return {'text', 'authors', 'published'} from an article page."""
    soup = BeautifulSoup(html, "lxml") if _has_lxml() else BeautifulSoup(html, "html.parser")
    result = {"text": "", "authors": [], "published": None}

    # 1) JSON-LD structured data (most news sites publish this)
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except Exception:
            continue
        for obj in _iter_jsonld(data):
            typ = obj.get("@type", "")
            typ = " ".join(typ) if isinstance(typ, list) else str(typ)
            if "Article" not in typ and "Posting" not in typ:
                continue
            body = obj.get("articleBody")
            if isinstance(body, str) and len(body) > len(result["text"]):
                result["text"] = normalize(body)
            auth = obj.get("author")
            for a in auth if isinstance(auth, list) else [auth]:
                if isinstance(a, dict) and a.get("name"):
                    result["authors"].append(normalize(str(a["name"])))
                elif isinstance(a, str):
                    result["authors"].append(normalize(a))
            if obj.get("datePublished") and not result["published"]:
                dt = parse_date(str(obj["datePublished"]))
                result["published"] = dt.isoformat() if dt else None

    # 2) meta tags
    if not result["authors"]:
        for sel in ("meta[name=author]", "meta[property='article:author']", "meta[name='parsely-author']"):
            for m in soup.select(sel):
                if m.get("content") and not m["content"].startswith("http"):
                    result["authors"].append(normalize(m["content"]))
    if not result["published"]:
        for sel in ("meta[property='article:published_time']", "meta[name=date]", "time[datetime]"):
            m = soup.select_one(sel)
            val = m.get("content") or m.get("datetime") if m else None
            dt = parse_date(val) if val else None
            if dt:
                result["published"] = dt.isoformat()
                break

    # 3) trafilatura, if installed
    if len(result["text"]) < 400 and trafilatura is not None:
        try:
            txt = trafilatura.extract(html, url=url or None, include_comments=False, include_tables=False)
            if txt and len(txt) > len(result["text"]):
                result["text"] = normalize(txt)
        except Exception:  # pragma: no cover
            pass

    # 4) paragraph heuristics
    if len(result["text"]) < 400:
        txt = _paragraph_text(soup)
        if len(txt) > len(result["text"]):
            result["text"] = txt

    result["authors"] = sorted({a for a in result["authors"] if 2 < len(a) < 80})
    return result


def _has_lxml() -> bool:
    try:
        import lxml  # noqa: F401
        return True
    except Exception:  # pragma: no cover
        return False


def _iter_jsonld(data):
    if isinstance(data, list):
        for d in data:
            yield from _iter_jsonld(d)
    elif isinstance(data, dict):
        if "@graph" in data:
            yield from _iter_jsonld(data["@graph"])
        yield data


def _paragraph_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "iframe",
                     "button", "svg", "figure", "figcaption"]):
        tag.decompose()
    candidates = soup.select("article, [itemprop=articleBody], main, [role=main]") or [soup.body or soup]
    best = ""
    for cand in candidates:
        paras = []
        for p in cand.find_all("p"):
            t = normalize(p.get_text(" "))
            if len(t) >= 40 and not _BOILERPLATE.search(t[:80]):
                paras.append(t)
        txt = "\n\n".join(dict.fromkeys(paras))  # keep order, drop duplicates
        if len(txt) > len(best):
            best = txt
    return best


# --------------------------------------------------------------------------- scraper

class Scraper:
    def __init__(
        self,
        cache_dir: str | Path = "data/cache",
        delay: float = 1.0,
        timeout: float = 15.0,
        respect_robots: bool = True,
        fetch_full_text: bool = True,
        max_age_hours: float | None = 48,
        max_per_feed: int = 25,
        workers: int = 6,
        user_agent: str = DEFAULT_UA,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.timeout = timeout
        self.respect_robots = respect_robots
        self.fetch_full_text = fetch_full_text
        self.max_age_hours = max_age_hours
        self.max_per_feed = max_per_feed
        self.workers = workers
        self.user_agent = user_agent
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/rss+xml,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.8",
        })
        self._host_locks: dict[str, threading.Lock] = {}
        self._host_last: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser | None] = {}
        self._lock = threading.Lock()
        self.stats = {"feeds_ok": 0, "feeds_failed": 0, "pages_ok": 0, "pages_blocked": 0, "pages_failed": 0}

    # -- networking helpers
    def _host_lock(self, host: str) -> threading.Lock:
        with self._lock:
            return self._host_locks.setdefault(host, threading.Lock())

    def _allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        with self._lock:
            known = base in self._robots
        if not known:
            rp: RobotFileParser | None = RobotFileParser()
            try:
                r = self.session.get(base + "/robots.txt", timeout=self.timeout)
                if r.status_code >= 400:
                    rp = None  # no robots.txt -> allowed
                else:
                    rp.parse(r.text.splitlines())
            except Exception:
                rp = None
            with self._lock:
                self._robots[base] = rp
        rp = self._robots.get(base)
        return True if rp is None else rp.can_fetch(self.user_agent, url)

    def get(self, url: str, use_cache: bool = True, raw: bool = False) -> str | bytes | None:
        """GET a URL with per-host rate limiting. raw=True returns bytes (used for XML feeds)."""
        key = hashlib.sha1(url.encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.html"
        if use_cache and cache_file.exists():
            return cache_file.read_text(encoding="utf-8", errors="replace")
        host = urlparse(url).netloc
        with self._host_lock(host):
            wait = self.delay - (time.time() - self._host_last.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                log.debug("GET %s failed: %s", url, exc)
                return None
            finally:
                self._host_last[host] = time.time()
        if r.status_code != 200 or not r.content:
            log.debug("GET %s -> HTTP %s", url, r.status_code)
            return None
        if raw:
            return r.content
        if use_cache:
            cache_file.write_text(r.text, encoding="utf-8")
        return r.text

    # -- pipeline
    def fetch_feed(self, outlet: str, feed_url: str) -> list[Article]:
        xml = self.get(feed_url, use_cache=False, raw=True)
        if not xml:
            self.stats["feeds_failed"] += 1
            log.warning("Feed failed: %s (%s)", outlet, feed_url)
            return []
        try:
            items = parse_feed(xml, outlet, feed_url)
        except Exception as exc:
            self.stats["feeds_failed"] += 1
            log.warning("Could not parse feed %s: %s", feed_url, exc)
            return []
        self.stats["feeds_ok"] += 1
        if self.max_age_hours:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=self.max_age_hours)
            items = [a for a in items if not a.published or parse_date(a.published) >= cutoff]
        return items[: self.max_per_feed]

    def enrich(self, article: Article) -> Article:
        """Download the article page and replace the summary with the full text when possible."""
        if not self.fetch_full_text:
            return article
        if not self._allowed(article.url):
            self.stats["pages_blocked"] += 1
            return article
        html = self.get(article.url)
        if not html:
            self.stats["pages_failed"] += 1
            return article
        try:
            data = extract_article(html, article.url)
        except Exception as exc:  # pragma: no cover - defensive
            log.debug("extract failed for %s: %s", article.url, exc)
            self.stats["pages_failed"] += 1
            return article
        if len(data["text"]) > max(300, len(article.summary) * 1.5):
            article.text = data["text"]
            article.full_text = True
            self.stats["pages_ok"] += 1
        else:
            self.stats["pages_failed"] += 1
        if data["authors"] and not article.authors:
            article.authors = data["authors"]
        if data["published"] and not article.published:
            article.published = data["published"]
        return article

    def scrape(self, sources: list[dict], topic: str | None = None) -> list[Article]:
        jobs = [(s["name"], f) for s in sources for f in s["feeds"]]
        found: list[Article] = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for fut in as_completed([pool.submit(self.fetch_feed, n, f) for n, f in jobs]):
                found.extend(fut.result())
        # de-duplicate (the same story often appears in several of an outlet's feeds)
        seen: set[str] = set()
        unique = []
        for a in found:
            if a.url not in seen:
                seen.add(a.url)
                unique.append(a)
        if topic:
            unique = filter_topic(unique, topic)
        log.info("Collected %d unique articles from %d feeds", len(unique), len(jobs))
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            enriched = list(pool.map(self.enrich, unique))
        return enriched


def filter_topic(articles: list[Article], topic: str) -> list[Article]:
    """Keep articles mentioning any of the comma-separated topic phrases (title, summary or text)."""
    phrases = [p.strip().lower() for p in topic.split(",") if p.strip()]
    if not phrases:
        return articles
    pats = [re.compile(r"(?<!\w)" + re.escape(p).replace(r"\ ", r"\s+") + r"(?!\w)", re.IGNORECASE) for p in phrases]
    return [a for a in articles if any(p.search(f"{a.title} {a.summary} {a.text}") for p in pats)]
