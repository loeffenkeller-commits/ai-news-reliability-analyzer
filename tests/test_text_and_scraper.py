from newsanalyzer.scraper import canonical_url, extract_article, filter_topic, parse_feed
from newsanalyzer.models import Article
from newsanalyzer.text import entities, extract_quantities, sentences


def test_sentences_respect_abbreviations():
    assert sentences('Mr. Smith said "Never." Then he left. In the U.S. it rained!') == [
        'Mr. Smith said "Never."', "Then he left.", "In the U.S. it rained!"]


def test_figures_are_tied_to_events():
    keys = {(q["value"], q["key"]) for q in extract_quantities(
        "Police gunned down four peaceful protesters. 12 officers were injured. About 2,000 people gathered.")}
    assert (4.0, "people dead") in keys
    assert (12.0, "officer injured") in keys
    assert (2000.0, "people gathered") in keys


def test_vague_quantities_are_not_figures():
    assert extract_quantities("Hundreds of migrants crossed the border.") == []


def test_entities_drop_titles_and_sentence_starts():
    ents = entities("Rioters stormed Harbor Square. Interior Minister Dana Reyes spoke in Port Calder.")
    assert "harbor square" in ents and "dana reyes" in ents and "port calder" in ents
    assert "rioters" not in ents


RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/"><channel><title>X</title>
<item><title>Three die in clashes</title><link>https://ex.com/a?utm_source=rss</link>
<description><![CDATA[<p>Three people <b>died</b>.</p>]]></description>
<pubDate>Mon, 07 Dec 2026 10:00:00 GMT</pubDate><dc:creator>Jo Lane</dc:creator></item>
</channel></rss>"""

ATOM = b"""<?xml version="1.0" encoding="utf-8"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>Atom story</title><link rel="alternate" href="https://ex.org/b"/><summary>Summary.</summary>
<updated>2026-12-07T09:00:00Z</updated><author><name>Sam Q</name></author></entry></feed>"""


def test_parse_rss_and_atom():
    (a,) = parse_feed(RSS, "Ex")
    assert a.url == "https://ex.com/a" and a.summary == "Three people died." and a.authors == ["Jo Lane"]
    assert a.published.startswith("2026-12-07T10:00")
    (b,) = parse_feed(ATOM, "Ex2")
    assert b.url == "https://ex.org/b" and b.authors == ["Sam Q"]


def test_extract_article_prefers_json_ld():
    html = ('<html><head><script type="application/ld+json">{"@type":"NewsArticle","articleBody":"'
            + "Body text. " * 60 + '","author":{"name":"A Writer"},"datePublished":"2026-12-07T08:00:00Z"}'
            '</script></head><body><p>short</p></body></html>')
    r = extract_article(html)
    assert r["text"].startswith("Body text.") and r["authors"] == ["A Writer"]


def test_extract_article_paragraph_fallback_skips_boilerplate():
    html = "<html><body><nav>Menu</nav><article>" + "".join(
        f"<p>Paragraph {i} about the clashes in Port Calder this afternoon.</p>" for i in range(4)) + \
        "<p>Sign up for our newsletter to get more stories every day.</p></article></body></html>"
    text = extract_article(html)["text"]
    assert "Paragraph 3" in text and "newsletter" not in text and "Menu" not in text


def test_canonical_url_and_topic_filter():
    assert canonical_url("https://WWW.Ex.com/p/?utm_source=x&id=3#f") == "https://www.ex.com/p?id=3"
    arts = [Article("A", "u1", "Ceasefire talks resume"), Article("B", "u2", "Football results")]
    assert [a.outlet for a in filter_topic(arts, "ceasefire, truce")] == ["A"]
