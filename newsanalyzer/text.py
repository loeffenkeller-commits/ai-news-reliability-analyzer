"""Text utilities: cleaning, sentences, tokens, entities, numbers, quotes.

Everything here is dependency-free so the analyzer works without spaCy/NLTK.
If spaCy and an English model are installed, entity extraction uses it.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren't as at be because been before being below
    between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each
    few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself
    him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't
    my myself no nor not of off on once only or other ought our ours ourselves out over own same shan't she she'd
    she'll she's should shouldn't so some such than that that's the their theirs them themselves then there there's
    these they they'd they'll they're they've this those through to too under until up very was wasn't we we'd
    we'll we're we've were weren't what what's when when's where where's which while who who's whom why why's with
    won't would wouldn't you you'd you'll you're you've your yours yourself yourselves also said says say told
    would could will may might must just one two new year years mr mrs ms dr according like get got us its
    three four five six seven eight nine ten first second last week day days monday tuesday wednesday thursday
    friday saturday sunday percent people
    """.split()
)

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*[A-Za-z]|[A-Za-z]")
_SENT_SPLIT_RE = re.compile(r"([.!?][\"')\]]?)\s+(?=[\"'(\[]?[A-Z0-9])")
_ABBREVIATIONS = ("Mr.", "Mrs.", "Ms.", "Dr.", "St.", "Gen.", "Gov.", "Sen.", "Rep.", "Lt.", "Col.", "Sgt.",
                  "U.S.", "U.K.", "U.N.", "Jan.", "Feb.", "Aug.", "Sept.", "Oct.", "Nov.", "Dec.", "No.", "Inc.",
                  "Corp.", "Jr.", "Sr.", "vs.", "e.g.", "i.e.")


def normalize(text: str) -> str:
    """Unicode-normalize, straighten quotes and collapse whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = (text.replace("’", "'").replace("‘", "'")
                .replace("“", '"').replace("”", '"')
                .replace("—", " - ").replace("–", "-").replace("\xa0", " "))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sentences(text: str) -> list[str]:
    """Split text into sentences (regex based, abbreviation aware)."""
    text = normalize(text)
    if not text:
        return []
    protected = text
    for i, abbr in enumerate(_ABBREVIATIONS):
        protected = protected.replace(abbr, abbr.replace(".", f"<DOT{i}>"))
    parts: list[str] = []
    for block in protected.split("\n"):
        block = block.strip()
        if block:
            pieces = _SENT_SPLIT_RE.split(block)
            # re.split keeps the captured terminator as its own item: glue it back on
            for i in range(0, len(pieces), 2):
                sent = pieces[i] + (pieces[i + 1] if i + 1 < len(pieces) else "")
                if sent.strip():
                    parts.append(sent.strip())
    restored = []
    for p in parts:
        for i, abbr in enumerate(_ABBREVIATIONS):
            p = p.replace(abbr.replace(".", f"<DOT{i}>"), abbr)
        restored.append(p)
    return restored


def words(text: str, lower: bool = True) -> list[str]:
    toks = _WORD_RE.findall(normalize(text))
    return [t.lower() for t in toks] if lower else toks


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS and len(w) > 2]


def stem(word: str) -> str:
    """Light suffix stripping so 'silenced', 'silencing' and 'silences' match."""
    w = word.lower().removesuffix("'s")
    for suf, min_len in (("ingly", 7), ("ings", 6), ("ing", 5), ("edly", 6), ("ies", 5), ("ied", 5),
                         ("ed", 4), ("es", 4), ("ly", 5), ("s", 4)):
        if w.endswith(suf) and len(w) >= min_len and not w.endswith("ss"):
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def stemmed_tokens(text: str) -> list[str]:
    """Content words, stemmed - used by the keyword and LSA vectors."""
    return [stem(w) for w in content_words(text)]


# --------------------------------------------------------------------------- numbers

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "hundred": 100, "dozen": 12,
}
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12, "k": 1e3, "m": 1e6, "bn": 1e9}
_NUM_RE = re.compile(
    r"(?P<cur>[$£€])?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?(?P<scale>thousand|million|billion|trillion|bn|k|m)?\b"
    r"\s?(?P<pct>%|percent|per cent)?",
    re.IGNORECASE,
)
_NUMWORD_RE = re.compile(r"\b(" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")\b", re.IGNORECASE)
_QUANT_NOUN_RE = re.compile(r"^\s*(?:[a-z\-]+\s){0,2}?(?P<noun>[a-z]{3,})", re.IGNORECASE)
_SKIP_NOUNS = frozenset({"the", "and", "of", "in", "on", "at", "a", "an", "to", "for", "were", "was", "are", "is",
                         "had", "have", "has", "by", "with", "from", "that", "who", "which", "more", "than",
                         "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
                         "january", "february", "march", "april", "june", "july", "august", "september",
                         "october", "november", "december", "percent", "per", "cent", "points", "point",
                         "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                         "about", "nearly", "almost", "around", "least", "some", "many", "most", "other"})


def extract_quantities(text: str) -> list[dict]:
    """Find numbers and what they count, e.g. {'value': 3, 'noun': 'people'}.

    Used to check whether outlets agree on figures such as death tolls.
    Years (1900-2100 without a following noun) are skipped.
    """
    text = normalize(text)
    found: list[dict] = []
    for m in _NUM_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        scale = (m.group("scale") or "").lower()
        if scale in _SCALE:
            value *= _SCALE[scale]
        unit = "%" if m.group("pct") else (m.group("cur") or "")
        tail = text[m.end(): m.end() + 90]
        noun = _following_noun(tail)
        if 1900 <= value <= 2100 and not unit and noun in ("", None):
            continue
        event = _event_near(text[max(0, m.start() - 40): m.start()], tail)
        found.append({"value": value, "unit": unit, "noun": noun or "", "event": event, "span": m.group(0).strip(),
                      "key": quantity_key(noun or "", event)})
    for m in _NUMWORD_RE.finditer(text):
        word = m.group(1).lower()
        tail = text[m.end(): m.end() + 90]
        noun = _following_noun(tail)
        if not noun:
            continue
        event = _event_near(text[max(0, m.start() - 40): m.start()], tail)
        found.append({"value": float(_NUMBER_WORDS[word]), "unit": "", "noun": noun, "event": event,
                      "span": m.group(0), "key": quantity_key(noun, event)})
    return found


# What a count refers to: "three people died" and "3 protesters were killed" are both people|dead.
_EVENTS = {
    "dead": {"died", "dead", "killed", "killing", "deaths", "death", "slain", "murdered", "massacred", "gunned",
             "shot", "lost", "perished", "fatalities", "executed", "slaughtered"},
    "injured": {"injured", "wounded", "hurt", "hospitalized", "hospitalised"},
    "arrested": {"arrested", "detained", "held", "jailed"},
    "gathered": {"gathered", "protested", "marched", "attended", "rallied", "joined"},
    "crossed": {"crossed", "arrived", "surged", "poured", "entered", "crossing", "arrivals"},
    "displaced": {"displaced", "evacuated", "fled", "homeless", "missing"},
}
_EVENT_OF = {w: e for e, ws in _EVENTS.items() for w in ws}
PEOPLE_NOUNS = frozenset({"person", "people", "protester", "protestor", "demonstrator", "civilian", "man", "woman",
                          "child", "migrant", "refugee", "immigrant", "alien", "seeker", "resident", "victim",
                          "worker", "student", "passenger", "fan", "dead", "injured", "wounded", "killed"})


def _event_near(before: str, after: str) -> str:
    nxt = [t.lower() for t in re.findall(r"[A-Za-z]+", after.split(".")[0])[:10]]
    prev = [t.lower() for t in re.findall(r"[A-Za-z]+", before.split(".")[-1])[-4:]]
    for t in nxt + prev[::-1]:
        if t in _EVENT_OF:
            return _EVENT_OF[t]
    return ""


def quantity_key(noun: str, event: str) -> str:
    """Comparable key for a figure. People counted for the same event share a key across outlets."""
    if event and (noun in PEOPLE_NOUNS or noun == "" or noun in _EVENT_OF):
        return f"people {event}"
    if event:
        return f"{noun} {event}"
    return noun


_COUNT_NOUNS = frozenset({"people", "police", "children", "men", "women", "dead", "injured", "wounded", "killed",
                          "staff", "personnel", "crew", "military", "media"})


def _following_noun(tail: str) -> str:
    """The noun a number counts: '3 peaceful protesters' -> 'protester', '12 were injured' -> 'injured'."""
    m = _QUANT_NOUN_RE.match(tail)
    if not m:
        return ""
    toks = [t.lower() for t in re.findall(r"[A-Za-z]+", tail.split(".")[0])[:3]]
    candidates = [t for t in toks if t not in _SKIP_NOUNS and len(t) > 2]
    for t in candidates:
        if t in _COUNT_NOUNS or (t.endswith("s") and not t.endswith(("ss", "us", "is"))):
            return singular(t)
    return singular(candidates[0]) if candidates else ""


def singular(word: str) -> str:
    w = word.lower()
    irregular = {"people": "person", "children": "child", "men": "man", "women": "woman", "police": "police",
                 "lives": "life", "casualties": "casualty", "deaths": "death"}
    if w in irregular:
        return irregular[w]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


# --------------------------------------------------------------------------- quotes

_QUOTE_RE = re.compile(r'"([^"]{12,400})"')


def quotes(text: str) -> list[str]:
    return [q.strip() for q in _QUOTE_RE.findall(normalize(text))]


# --------------------------------------------------------------------------- entities

_CAP_SEQ_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9'\-]*[A-Za-z0-9]|[A-Z]{2,})"
    r"(?:\s+(?:of|the|de|al|bin|van|von|for|and)?\s*(?:[A-Z][A-Za-z0-9'\-]*[A-Za-z0-9]|[A-Z]{2,}))*"
)
_ENTITY_STOP = frozenset({
    "The", "A", "An", "He", "She", "They", "It", "We", "I", "In", "On", "At", "But", "And", "Or", "If", "When",
    "While", "After", "Before", "This", "That", "These", "Those", "There", "Here", "His", "Her", "Their", "Its",
    "Our", "As", "For", "With", "By", "From", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Saturday", "Sunday", "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Mr", "Mrs", "Ms", "Dr", "Read", "More", "Advertisement", "Photo",
    "Video", "Watch", "Updated", "Breaking", "News", "Image", "Getty", "Reuters", "AP", "AFP", "Copyright",
    "Some", "Many", "Most", "Other", "Others", "One", "Two", "Three", "Officials", "Police", "According",
})

try:  # optional, better NER when available
    import spacy  # type: ignore

    try:
        _NLP = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    except Exception:  # model not downloaded
        _NLP = None
except Exception:  # spaCy not installed
    _NLP = None


def entities(text: str) -> list[str]:
    """Named things (people, places, organizations) mentioned in the text, normalized to lower case."""
    text = normalize(text)
    if _NLP is not None:
        doc = _NLP(text[:20000])
        keep = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "EVENT", "LAW"}
        return [e.text.lower().strip() for e in doc.ents if e.label_ in keep and len(e.text) > 1]
    out: list[str] = []
    sents = sentences(text)
    mid_caps = set()
    for sent in sents:
        for tok in re.findall(r"(?<=\s)[A-Z][a-zA-Z'\-]+", sent):
            mid_caps.add(tok)
    for sent in sents:
        for m in _CAP_SEQ_RE.finditer(sent):
            phrase = m.group(0).strip()
            toks = phrase.split()
            if m.start() == 0 or sent[:m.start()].strip() in ('"', "'", "(", "-"):
                # sentence-initial: drop the first word unless it is capitalized elsewhere too
                if toks and toks[0] not in mid_caps and not toks[0].isupper():
                    toks = toks[1:]
            out.extend(_clean_entity(toks))
    return out


_TITLE_WORDS = frozenset({
    "president", "vice", "prime", "minister", "interior", "finance", "foreign", "defense", "defence", "health",
    "secretary", "chief", "police", "governor", "senator", "sen", "rep", "representative", "spokesperson",
    "spokesman", "spokeswoman", "director", "coach", "striker", "dr", "mr", "mrs", "ms", "judge", "mayor",
    "general", "gen", "officer", "organizer", "organiser", "analyst", "forecaster", "king", "queen", "prince",
    "ceo", "chairman", "chairwoman", "leader", "commander", "ambassador", "lawmaker", "deputy", "acting",
    "former", "medical", "examiner", "protest", "council",
})


def _clean_entity(toks: list[str]) -> list[str]:
    # "Interior Minister Dana Reyes" -> "dana reyes" so outlets that drop the title still match
    while len(toks) > 2 and toks[0].lower().strip(".") in _TITLE_WORDS:
        toks = toks[1:]
    if True:
        while toks and (toks[0] in _ENTITY_STOP or toks[0].lower() in STOPWORDS):
            toks = toks[1:]
        while toks and toks[-1].lower() in {"of", "the", "de", "al", "for", "and"}:
            toks = toks[:-1]
        if not toks:
            return []
        phrase = " ".join(toks)
        if len(phrase) < 3 or phrase in _ENTITY_STOP:
            return []
        return [phrase.lower()]
    return []


@lru_cache(maxsize=4096)
def _inflections_cached(term: str) -> tuple[str, ...]:
    return tuple(_inflect(term))


IRREGULAR = {
    "die": ["died", "dies", "dying"], "slay": ["slew", "slain", "slays", "slaying"],
    "shoot": ["shot", "shoots", "shooting"], "lose": ["lost", "loses", "losing"],
    "strike": ["struck", "strikes", "striking"], "flee": ["fled", "flees", "fleeing"],
    "seize": ["seized", "seizes", "seizing"], "say": ["said", "says", "saying"], "tell": ["told", "tells", "telling"],
    "hit": ["hit", "hits", "hitting"], "beat": ["beat", "beaten", "beats", "beating"], "bring": ["brought"],
    "take": ["took", "taken", "takes", "taking"], "hold": ["held", "holds", "holding"],
    "rise": ["rose", "risen", "rises", "rising"], "fall": ["fell", "fallen", "falls", "falling"],
    "sink": ["sank", "sunk", "sinks", "sinking"], "lead": ["led", "leads", "leading"],
    "spike": ["spiked", "spikes", "spiking"], "ease": ["eased", "eases", "easing"],
    "rip": ["ripped", "rips", "ripping"], "slam": ["slammed", "slams", "slamming"],
    "grab": ["grabbed", "grabs", "grabbing"], "gun": ["gunned", "guns", "gunning"],
    "admit": ["admitted", "admits", "admitting"], "dip": ["dipped", "dips", "dipping"],
    "drop": ["dropped", "drops", "dropping"], "plan": ["planned", "plans", "planning"],
    "stab": ["stabbed", "stabs", "stabbing"], "flood": ["flooded", "floods", "flooding"],
    "pour": ["poured", "pours", "pouring"], "swarm": ["swarmed", "swarms", "swarming"],
    "overrun": ["overran", "overruns", "overrunning"], "spin": ["spun", "spins", "spinning"],
    "fight": ["fought", "fights", "fighting"], "steal": ["stole", "stolen", "steals", "stealing"],
    "pass": ["passed", "passes", "passing"], "skyrocket": ["skyrocketed", "skyrockets", "skyrocketing"],
}


def _inflect(term: str) -> list[str]:
    """Generate common inflections of the *first* word of a lexicon term.

    "kill" -> kill, kills, killed, killing ; "lose their lives" -> lost their lives, ...
    Over-generation is harmless because forms are matched as whole words.
    """
    parts = term.lower().split()
    head, rest = parts[0], parts[1:]
    forms = {head}
    if head in IRREGULAR:
        forms.update(IRREGULAR[head])
    elif len(head) > 2 and head.isalpha():
        if head.endswith("e"):
            forms.update({head + "s", head + "d", head[:-1] + "ing"})
        elif head.endswith("y") and head[-2] not in "aeiou":
            forms.update({head[:-1] + "ies", head[:-1] + "ied", head + "ing"})
        elif head.endswith(("s", "sh", "ch", "x", "z")):
            forms.update({head + "es", head + "ed", head + "ing"})
        else:
            forms.update({head + "s", head + "ed", head + "ing"})
    suffix = (" " + " ".join(rest)) if rest else ""
    return sorted(f + suffix for f in forms)


def inflections(term: str, inflect: bool = True) -> tuple[str, ...]:
    return _inflections_cached(term) if inflect else (term.lower(),)
