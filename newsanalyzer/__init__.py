"""AI News Scraper & Reliability Analyzer.

Collects articles from multiple news organizations, groups articles that cover
the same story using several independent vector representations, compares the
word choices each outlet made (died / killed / murdered / executed ...), and
scores how reliable each piece of reporting looks based on textual signals.
"""

__version__ = "1.0.0"

from .models import Article  # noqa: F401
