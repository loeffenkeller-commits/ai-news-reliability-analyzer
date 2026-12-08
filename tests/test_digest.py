"""Daily digest: summaries, overhype detection, email building."""

from email import message_from_bytes
from pathlib import Path

import pytest

from newsanalyzer.digest import build_digest, figure_text, select_stories
from newsanalyzer.emailer import EmailConfigError, build_message, settings_from_env
from newsanalyzer.models import load_articles
from newsanalyzer.pipeline import analyze

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample_articles.json"


@pytest.fixture(scope="module")
def result():
    return analyze(load_articles(SAMPLE), embedder="lsa")


def story(result, word):
    return next(s for s in result["stories"] if word.lower() in s["neutral_headline"].lower())


def test_small_story_blown_up_is_flagged_overblown(result):
    mic = story(result, "microphone")
    assert mic["hype"]["overblown"]
    pushers = {p["outlet"] for p in mic["hype"]["pushers"]}
    assert "Northgate Herald" in pushers


def test_serious_story_is_not_called_overblown(result):
    deaths = story(result, "Three dead")
    assert not deaths["hype"]["overblown"]
    assert deaths["importance"] == max(s["importance"] for s in result["stories"])


def test_summary_uses_calm_agreed_sentences(result):
    mic = story(result, "microphone")
    text = " ".join(s["text"] for s in mic["summary"])
    assert "loose cable" in text
    for loud in ("censorship", "Clearly", "shocking", "reportedly"):
        assert loud not in text
    deaths = " ".join(s["text"] for s in story(result, "Three dead")["summary"])
    assert "Three people died" in deaths and "15 officers" not in deaths and "massacre" not in deaths


def test_neutral_headline_is_chosen(result):
    assert story(result, "microphone")["neutral_headline"].startswith("Minister's microphone cuts out")


def test_digest_sections(result):
    top, flagged = select_stories(result)
    assert [s["neutral_headline"] for s in flagged][0].startswith("Minister's microphone")
    assert all(not s["hype"]["overblown"] for s in top)
    d = build_digest(result, report_url="https://example.com/report")
    assert "1 overblown" in d["subject"]
    for part in ("WHAT HAPPENED", "WHAT ACTUALLY HAPPENED", "HOW IT WAS SOLD", "HOW EACH OUTLET WORDED IT",
                 "OUTLET SCORECARD", "https://example.com/report"):
        assert part in d["html"]
    assert "Lakeview Ledger says 4 people dead (others: 3)" in d["text"]
    assert len(d["html"].encode()) < 100_000  # Gmail clips messages over ~102 KB


def test_figure_text():
    assert figure_text("people dead", 3) == "3 people dead"
    assert figure_text("officer injured", 12) == "12 officers injured"


def test_email_settings_and_message():
    with pytest.raises(EmailConfigError):
        settings_from_env({"DIGEST_TO": "a@example.com"})
    s = settings_from_env({"DIGEST_TO": "a@example.com, b@example.com", "SMTP_USERNAME": "me@gmail.com",
                           "SMTP_PASSWORD": "abcd efgh ijkl mnop"})
    assert s["to"] == ["a@example.com", "b@example.com"] and s["password"] == "abcdefghijklmnop"
    assert s["host"] == "smtp.gmail.com" and s["port"] == 465
    msg = message_from_bytes(build_message("Subj", "<b>hi</b>", "hi", s).as_bytes())
    assert msg["To"] == "me@gmail.com"  # recipients are BCC'd, not listed
    assert "a@example.com" not in msg.as_string()
    assert {p.get_content_type() for p in msg.walk()} >= {"text/plain", "text/html"}
