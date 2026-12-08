"""Command-line interface.

    python -m newsanalyzer run      --sources config/sources.yaml --out site
    python -m newsanalyzer scrape   --sources config/sources.yaml --articles data/articles.json
    python -m newsanalyzer analyze  --articles data/articles.json --out site
    python -m newsanalyzer demo     --out examples/sample_report
    python -m newsanalyzer digest   --analysis site/analysis.json --send
    python -m newsanalyzer framing  "Police massacred three protesters"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .digest import load_result, write_digest
from .emailer import EmailConfigError, send as send_email, settings_from_env
from .framing import Lexicon, explain_text
from .models import load_articles, save_articles
from .pipeline import analyze
from .report import console_summary, write_all
from .scraper import Scraper, filter_topic, load_sources

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample" / "sample_articles.json"


def _add_analysis_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", default="site", help="output folder for index.html, analysis.json, articles.csv")
    p.add_argument("--embedder", choices=["auto", "transformer", "lsa"], default="auto",
                   help="semantic vectors: sentence-transformers if installed (auto), force it, or use LSA")
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="sentence-transformers model")
    p.add_argument("--lexicon", default=None, help="path to a framing lexicon YAML (default: config/framing_lexicon.yaml)")
    p.add_argument("--cut", type=float, default=0.5, help="how sure the vectors must be to group two articles (0-1)")
    p.add_argument("--max-hours-apart", type=float, default=96, help="never group articles published further apart")
    p.add_argument("--prior-weight", type=float, default=0.0,
                   help="blend in each source's optional 'prior' score from sources.yaml (0 = text only)")
    p.add_argument("--title", default="News Reliability Report")


def _analyze_and_write(articles, args, sources=None, topic=None) -> int:
    if not articles:
        print("No articles to analyze.", file=sys.stderr)
        return 1
    result = analyze(articles, lexicon_path=args.lexicon, embedder=args.embedder, model_name=args.model,
                     sources=sources, prior_weight=args.prior_weight, cut=args.cut,
                     max_hours_apart=args.max_hours_apart, title=args.title, topic=topic)
    paths = write_all(result, args.out)
    digest = write_digest(result, args.out)
    print(console_summary(result))
    print(f"\nReport: {paths['html']}\nDigest: {Path(args.out) / 'digest.html'}  ({digest['subject']})"
          f"\nData:   {paths['json']}, {paths['csv']}")
    return 0


def _scraper(args) -> Scraper:
    return Scraper(cache_dir=args.cache, delay=args.delay, respect_robots=not args.ignore_robots,
                   fetch_full_text=not args.no_fulltext, max_age_hours=args.hours or None,
                   max_per_feed=args.max_per_feed, workers=args.workers)


def _add_scrape_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sources", default=str(ROOT / "config" / "sources.yaml"))
    p.add_argument("--topic", default=None, help="only keep articles mentioning these comma-separated phrases")
    p.add_argument("--hours", type=float, default=48, help="ignore feed items older than this (0 = no limit)")
    p.add_argument("--max-per-feed", type=int, default=25)
    p.add_argument("--no-fulltext", action="store_true", help="use feed summaries only (fast)")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between requests to the same site")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--cache", default=str(ROOT / "data" / "cache"))
    p.add_argument("--ignore-robots", action="store_true", help=argparse.SUPPRESS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="newsanalyzer", description="AI News Scraper & Reliability Analyzer")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="scrape feeds, then analyze and write the report")
    _add_scrape_args(p_run)
    _add_analysis_args(p_run)
    p_run.add_argument("--save-articles", default=None, help="also save the scraped articles to this JSON file")

    p_scrape = sub.add_parser("scrape", help="scrape feeds and save articles to JSON")
    _add_scrape_args(p_scrape)
    p_scrape.add_argument("--articles", default="data/articles.json")

    p_an = sub.add_parser("analyze", help="analyze a saved articles JSON file")
    p_an.add_argument("--articles", default="data/articles.json")
    p_an.add_argument("--topic", default=None)
    p_an.add_argument("--sources", default=None, help="sources.yaml (only needed for --prior-weight)")
    _add_analysis_args(p_an)

    p_demo = sub.add_parser("demo", help="analyze the bundled synthetic sample (no internet needed)")
    _add_analysis_args(p_demo)
    p_demo.set_defaults(out="examples/sample_report", title="Sample report (synthetic outlets)")

    p_dg = sub.add_parser("digest", help="build the daily digest from analysis.json and optionally email it")
    p_dg.add_argument("--analysis", default="site/analysis.json")
    p_dg.add_argument("--out", default=None, help="folder for digest.html / digest.txt (default: next to analysis.json)")
    p_dg.add_argument("--report-url", default=None, help="link to the full report, shown at the bottom of the email")
    p_dg.add_argument("--max-top", type=int, default=6, help="how many top stories")
    p_dg.add_argument("--max-flagged", type=int, default=5, help="how many overblown / slanted stories")
    p_dg.add_argument("--tz", default="America/New_York", help="time zone for the date in the email")
    p_dg.add_argument("--send", action="store_true", help="email it (needs DIGEST_TO, SMTP_USERNAME, SMTP_PASSWORD)")

    p_fr = sub.add_parser("framing", help="show the framing words in a sentence or paragraph")
    p_fr.add_argument("text", nargs="+")
    p_fr.add_argument("--lexicon", default=None)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "framing":
        print(explain_text(" ".join(args.text), Lexicon(args.lexicon)))
        return 0

    if args.cmd == "digest":
        result = load_result(args.analysis)
        out = args.out or str(Path(args.analysis).parent)
        d = write_digest(result, out, report_url=args.report_url, max_top=args.max_top,
                         max_flagged=args.max_flagged, tz=args.tz)
        print(f"Digest written to {Path(out) / 'digest.html'}\nSubject: {d['subject']}")
        if args.send:
            try:
                settings = settings_from_env()
            except EmailConfigError as exc:
                print(f"Not sending: {exc}", file=sys.stderr)
                return 2
            send_email(d["subject"], d["html"], d["text"], settings)
            print(f"Emailed to {len(settings['to'])} recipient(s).")
        return 0

    if args.cmd == "demo":
        return _analyze_and_write(load_articles(SAMPLE), args)

    if args.cmd == "analyze":
        articles = load_articles(args.articles)
        if args.topic:
            articles = filter_topic(articles, args.topic)
        sources = load_sources(args.sources) if args.sources else None
        return _analyze_and_write(articles, args, sources=sources, topic=args.topic)

    sources = load_sources(args.sources)
    scraper = _scraper(args)
    articles = scraper.scrape(sources, topic=args.topic)
    print(f"Scraped {len(articles)} articles from {len(sources)} outlets "
          f"(feeds ok {scraper.stats['feeds_ok']}, failed {scraper.stats['feeds_failed']}; "
          f"full text {scraper.stats['pages_ok']}, blocked by robots.txt {scraper.stats['pages_blocked']}, "
          f"summary only {scraper.stats['pages_failed']})")
    if args.cmd == "scrape":
        save_articles(articles, args.articles)
        print(f"Saved to {args.articles}")
        return 0 if articles else 1
    if args.save_articles:
        save_articles(articles, args.save_articles)
    return _analyze_and_write(articles, args, sources=sources, topic=args.topic)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
