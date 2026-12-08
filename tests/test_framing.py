import pytest

from newsanalyzer.framing import Lexicon, analyze


@pytest.fixture(scope="module")
def lx():
    return Lexicon()


def terms(text, lx, axis):
    return [m.term for m in analyze("", text, lx).mentions if m.axis == axis]


def charge(term, lx, axis="death"):
    return lx.axes[axis].terms[term].charge


def test_death_synonyms_share_an_axis(lx):
    found = terms("One man died. Another was killed. A third was murdered and a fourth executed.", lx, "death")
    assert found == ["die", "kill", "murder", "execute"]


def test_death_words_are_ordered_by_charge(lx):
    assert charge("die", lx) < charge("kill", lx) < charge("murder", lx) <= charge("massacre", lx)


def test_agency_runs_from_no_actor_to_culpable_actor(lx):
    t = lx.axes["death"].terms
    assert t["die"].agency == -1.0
    assert t["murder"].agency == 1.0
    assert t["kill"].agency < t["murder"].agency


def test_voice_detection(lx):
    text = "Police killed two men. Three were killed. Four were killed by soldiers. Five died."
    voices = [m.voice for m in analyze("", text, lx).mentions if m.axis == "death"]
    assert voices == ["active", "passive_agentless", "passive_by", "intransitive"]


def test_non_violent_senses_are_ignored(lx):
    assert terms("The governor executed the order and killed the bill.", lx, "death") == []


def test_economic_words_need_economic_context(lx):
    assert terms("The climber fell and the tower collapsed.", lx, "economic_move") == []
    assert terms("Shares plunged 4% as markets collapsed.", lx, "economic_move") == ["plunge", "collapse"]


def test_words_inside_quotes_are_not_the_outlets_choice(lx):
    res = analyze("", 'The mayor said: "These thugs and rioters destroyed our city." Protesters gathered.', lx)
    quoted = [m.term for m in res.mentions if m.in_quote]
    own = [m.term for m in res.mentions if not m.in_quote and m.axis == "protest_actor"]
    assert "thug" in quoted and "rioter" in quoted
    assert own == ["protester"]
    assert "protest_actor" in res.axes and res.axes["protest_actor"]["terms"] == {"protester": 1}


def test_multiword_and_pattern_terms(lx):
    assert terms("Three people lost their lives in the fire.", lx, "death") == ["lose their lives"]
    assert terms("The blast left at least 12 people dead.", lx, "death") == ["left dead"]


def test_hostile_and_sympathetic_valence(lx):
    t = lx.axes["migration_actor"].terms
    assert t["illegal alien"].valence < t["migrant"].valence < t["refugee"].valence
