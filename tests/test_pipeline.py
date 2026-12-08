"""End-to-end checks on the bundled synthetic sample (no network needed)."""

from pathlib import Path

import pytest

from newsanalyzer.models import load_articles
from newsanalyzer.pipeline import analyze
from newsanalyzer.report import write_all

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample_articles.json"


@pytest.fixture(scope="module")
def result():
    return analyze(load_articles(SAMPLE), embedder="lsa")


def story_with(result, word):
    return next(s for s in result["stories"] if word.lower() in s["headline"].lower() or
                any(word.lower() in result["articles"][i]["title"].lower() for i in s["articles"]))


def test_groups_the_four_multi_outlet_stories(result):
    multi = [s for s in result["stories"] if s["multi_outlet"]]
    assert len(multi) == 4
    sizes = sorted(len(s["outlets"]) for s in multi)
    assert sizes == [4, 4, 4, 5]
    singles = [s for s in result["stories"] if not s["multi_outlet"]]
    assert len(singles) == 2


def test_grouping_vectors_agree(result):
    for s in (s for s in result["stories"] if s["multi_outlet"]):
        assert s["agreement"]["entities"] >= 0.8
        assert s["confidence"] >= 0.6


def test_neutral_wire_copy_beats_charged_coverage(result):
    s = story_with(result, "Port Calder")
    scores = {result["articles"][i]["outlet"]: result["articles"][i]["reliability"]["score"] for i in s["articles"]}
    assert result["articles"][s["most_reliable"]]["outlet"] == "Meridian Wire"
    assert scores["Meridian Wire"] > scores["Lakeview Ledger"]
    assert scores["Meridian Wire"] > scores["Northgate Herald"]


def test_word_choice_comparison_flags_loaded_outlets(result):
    cmp = story_with(result, "Port Calder")["comparison"]
    death = next(a for a in cmp["axes"] if a["axis"] == "death")
    assert "massacre" in death["rows"]["Lakeview Ledger"]["terms"]
    assert "die" in death["rows"]["Meridian Wire"]["terms"]
    flagged = {(n["outlet"], n["kind"]) for a in cmp["axes"] for n in a["notes"]}
    assert ("Lakeview Ledger", "more_charged") in flagged
    assert ("Northgate Herald", "hostile") in flagged


def test_conflicting_figures_are_detected(result):
    cmp = story_with(result, "Port Calder")["comparison"]
    dead = next(f for f in cmp["figures"] if f["figure"] == "people dead")
    assert dead["consensus"] == 3 and "Lakeview Ledger" in dead["differ"]
    border = story_with(result, "Tessin")["comparison"]
    crossed = next(f for f in border["figures"] if f["figure"] == "people crossed")
    assert crossed["consensus"] == 400 and "The Evening Bugle" in crossed["differ"]


def test_opinion_clickbait_scores_lowest_in_its_story(result):
    s = story_with(result, "central bank")
    lowest = min(s["articles"], key=lambda i: result["articles"][i]["reliability"]["score"])
    assert result["articles"][lowest]["outlet"] == "The Evening Bugle"


def test_report_files_are_written(result, tmp_path):
    paths = write_all(result, tmp_path)
    html = paths["html"].read_text(encoding="utf-8")
    assert "How a topic moves through the analyzer" in html and "Meridian Wire" in html
    assert paths["csv"].read_text(encoding="utf-8").count("\n") == len(result["articles"]) + 1
