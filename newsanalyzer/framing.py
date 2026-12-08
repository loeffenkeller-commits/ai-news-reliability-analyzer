"""Word-choice and framing analysis.

The lexicon (config/framing_lexicon.yaml) groups words that can describe the
same thing - "died", "killed", "murdered", "executed" - and scores each one for
charge, agency, valence and certainty. This module finds those words in an
article, works out *how* they were used (active voice, passive voice with or
without the actor named), and summarizes the result per axis.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .text import inflections, normalize, quotes, sentences, words

DEFAULT_LEXICON = Path(__file__).resolve().parent.parent / "config" / "framing_lexicon.yaml"
DIMS = ("charge", "agency", "valence", "certainty")

_PASSIVE_AUX = {"was", "were", "is", "are", "been", "being", "be", "got", "get", "gets", "getting", "has", "have"}
_DETERMINERS = {"a", "an", "the", "this", "that", "deadly", "fatal", "another", "latest", "its", "their", "his", "her"}


@dataclass
class Term:
    axis: str
    name: str
    charge: float = 0.0
    agency: float = 0.0
    valence: float = 0.0
    certainty: float = 0.0
    forms: tuple[str, ...] = ()
    pattern: str | None = None
    context: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    intransitive: bool = False
    kind: str = "fixed"

    def scores(self) -> dict[str, float]:
        return {d: getattr(self, d) for d in DIMS}


@dataclass
class Axis:
    name: str
    label: str
    question: str
    kind: str
    terms: dict[str, Term]
    context: tuple[str, ...] = ()
    voice: bool = False
    marker: bool = False
    regex: re.Pattern | None = None
    form_to_term: dict[str, str] = field(default_factory=dict)
    patterns: list[tuple[re.Pattern, str]] = field(default_factory=list)


def _pluralize(phrase: str) -> list[str]:
    parts = phrase.lower().split()
    last = parts[-1]
    if last.endswith(("s", "x", "z", "ch", "sh")):
        plural = last + "es" if not last.endswith("s") else last
    elif last.endswith("y") and len(last) > 2 and last[-2] not in "aeiou":
        plural = last[:-1] + "ies"
    else:
        plural = last + "s"
    return sorted({" ".join(parts), " ".join(parts[:-1] + [plural])})


class Lexicon:
    """Loaded and compiled framing lexicon."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DEFAULT_LEXICON
        data = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.window = int(data.get("window", 8))
        self.axes: dict[str, Axis] = {}
        for axis_name, spec in (data.get("axes") or {}).items():
            kind = spec.get("kind", "fixed")
            axis = Axis(
                name=axis_name,
                label=spec.get("label", axis_name.replace("_", " ").title()),
                question=spec.get("question", ""),
                kind=kind,
                terms={},
                context=tuple(c.lower() for c in spec.get("context", []) or []),
                voice=bool(spec.get("voice", False)),
                marker=bool(spec.get("marker", False)),
            )
            for term_name, t in (spec.get("terms") or {}).items():
                t = t or {}
                term_kind = t.get("kind", kind)
                if t.get("forms"):
                    forms = tuple(str(f).lower() for f in t["forms"])
                elif term_kind == "verb":
                    forms = inflections(term_name)
                elif term_kind == "noun":
                    forms = tuple(_pluralize(term_name))
                else:
                    forms = (term_name.lower(),)
                term = Term(
                    axis=axis_name,
                    name=term_name,
                    charge=float(t.get("charge", 0.0)),
                    agency=float(t.get("agency", 0.0)),
                    valence=float(t.get("valence", 0.0)),
                    certainty=float(t.get("certainty", 0.0)),
                    forms=() if t.get("pattern") else forms,
                    pattern=t.get("pattern"),
                    context=tuple(c.lower() for c in t.get("context", []) or []),
                    exclude=tuple(c.lower() for c in t.get("exclude", []) or []),
                    intransitive=bool(t.get("intransitive", False)),
                    kind=term_kind,
                )
                axis.terms[term_name] = term
            self._compile(axis)
            self.axes[axis_name] = axis

    @staticmethod
    def _compile(axis: Axis) -> None:
        form_to_term: dict[str, str] = {}
        for term in axis.terms.values():
            if term.pattern:
                axis.patterns.append((re.compile(term.pattern, re.IGNORECASE), term.name))
            for f in term.forms:
                form_to_term.setdefault(f, term.name)
        axis.form_to_term = form_to_term
        if form_to_term:
            alts = sorted(form_to_term, key=len, reverse=True)
            body = "|".join(re.escape(a).replace(r"\ ", r"\s+") for a in alts)
            axis.regex = re.compile(rf"(?<![\w\-])(?:{body})(?![\w\-])", re.IGNORECASE)

    @property
    def comparison_axes(self) -> list[str]:
        """Axes that are true synonym groups (used for outlet-vs-outlet tables)."""
        return [a for a, ax in self.axes.items() if not ax.marker]

    @property
    def marker_axes(self) -> list[str]:
        return [a for a, ax in self.axes.items() if ax.marker]


@dataclass
class Mention:
    axis: str
    term: str
    surface: str
    sentence: int
    in_headline: bool
    in_quote: bool
    voice: str  # active | passive_by | passive_agentless | intransitive | noun | n/a
    charge: float
    agency: float
    valence: float
    certainty: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class FramingResult:
    mentions: list[Mention]
    word_count: int
    headline_word_count: int
    axes: dict[str, dict]
    metrics: dict[str, float]

    def term_counts(self, include_quotes: bool = False) -> Counter:
        c: Counter = Counter()
        for m in self.mentions:
            if include_quotes or not m.in_quote:
                c[f"{m.axis}:{m.term}"] += 1
        return c

    def to_dict(self) -> dict:
        return {
            "word_count": self.word_count,
            "axes": self.axes,
            "metrics": self.metrics,
            "mentions": [m.to_dict() for m in self.mentions],
        }


def _quote_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    for q in quotes(text):
        idx = text.find(q)
        if idx >= 0:
            spans.append((idx, idx + len(q)))
    return spans


def _voice(sentence: str, start: int, end: int, term: Term, axis: Axis) -> str:
    if not axis.voice:
        return "n/a"
    if term.intransitive:
        return "intransitive"
    if term.kind == "noun":
        return "noun"
    if term.agency < 0 and (term.pattern or term.kind == "fixed"):
        return "intransitive"  # e.g. "found dead", "left three dead": no actor named
    before = words(sentence[:start])[-3:]
    after = words(sentence[end:])[:7]
    if before and before[-1] in _DETERMINERS:
        return "noun"
    prev = [w for w in before if not w.endswith("ly")]
    if prev and prev[-1] in _PASSIVE_AUX:
        return "passive_by" if "by" in after else "passive_agentless"
    return "active"


def analyze(title: str, body: str, lexicon: Lexicon) -> FramingResult:
    """Find every lexicon term in an article and summarize framing per axis."""
    title = normalize(title)
    body = normalize(body)
    head_sents = sentences(title) or ([title] if title else [])
    body_sents = sentences(body)
    all_sents = [(s, True) for s in head_sents] + [(s, False) for s in body_sents]
    mentions: list[Mention] = []

    for s_idx, (sent, is_head) in enumerate(all_sents):
        qspans = _quote_spans(sent)
        for axis in lexicon.axes.values():
            hits: list[tuple[int, int, str, str]] = []
            if axis.regex is not None:
                for m in axis.regex.finditer(sent):
                    surface = re.sub(r"\s+", " ", m.group(0).lower())
                    term_name = axis.form_to_term.get(surface)
                    if term_name:
                        hits.append((m.start(), m.end(), term_name, surface))
            for pat, term_name in axis.patterns:
                for m in pat.finditer(sent):
                    hits.append((m.start(), m.end(), term_name, m.group(0).lower()))
            for start, end, term_name, surface in hits:
                term = axis.terms[term_name]
                if not _context_ok(sent, start, end, term, axis, lexicon.window):
                    continue
                in_quote = any(a <= start and end <= b + 1 for a, b in qspans)
                mentions.append(Mention(
                    axis=axis.name, term=term_name, surface=surface, sentence=s_idx,
                    in_headline=is_head, in_quote=in_quote,
                    voice=_voice(sent, start, end, term, axis),
                    charge=term.charge, agency=term.agency, valence=term.valence, certainty=term.certainty,
                ))

    wc = len(words(body)) or 1
    hwc = len(words(title)) or 1
    return FramingResult(
        mentions=mentions,
        word_count=wc,
        headline_word_count=hwc,
        axes=_summarize_axes(mentions, lexicon),
        metrics=_metrics(mentions, wc, hwc, lexicon),
    )


def _context_ok(sent: str, start: int, end: int, term: Term, axis: Axis, window: int) -> bool:
    need = term.context or axis.context
    if not need and not term.exclude:
        return True
    left = words(sent[:start])[-window:]
    right = words(sent[end:])[:window]
    near = set(left + right)
    raw_near = sent[max(0, start - 80): end + 80].lower()
    if term.exclude and (near & set(term.exclude)):
        return False
    if need:
        return bool(near & set(need)) or any(c in raw_near for c in need if not c.isalpha())
    return True


def _summarize_axes(mentions: list[Mention], lexicon: Lexicon) -> dict[str, dict]:
    by_axis: dict[str, list[Mention]] = defaultdict(list)
    for m in mentions:
        if not m.in_quote:  # words inside quotes are the speaker's choice, not the outlet's
            by_axis[m.axis].append(m)
    out = {}
    for axis_name, ms in by_axis.items():
        counts = Counter(m.term for m in ms)
        voices = Counter(m.voice for m in ms if m.voice != "n/a")
        out[axis_name] = {
            "count": len(ms),
            "terms": dict(counts.most_common()),
            "headline_terms": sorted({m.term for m in ms if m.in_headline}),
            **{f"mean_{d}": round(sum(getattr(m, d) for m in ms) / len(ms), 3) for d in DIMS},
            "max_charge": max(m.charge for m in ms),
            "voices": dict(voices),
        }
    return out


def _metrics(mentions: list[Mention], wc: int, hwc: int, lexicon: Lexicon) -> dict[str, float]:
    own = [m for m in mentions if not m.in_quote]
    body = [m for m in own if not m.in_headline]
    head = [m for m in own if m.in_headline]
    per100 = 100.0 / wc

    def rate(axis: str, ms=body) -> float:
        return round(sum(1 for m in ms if m.axis == axis) * per100, 3)

    comparison = set(lexicon.comparison_axes)
    loaded_body = sum(m.charge for m in body if m.charge >= 0.5 and (m.axis in comparison or m.axis in ("sensational", "boosters")))
    loaded_head = sum(m.charge for m in head if m.charge >= 0.5)
    voiced = [m for m in own if m.voice in ("active", "passive_by", "passive_agentless", "intransitive")]
    agentless = [m for m in voiced if m.voice in ("passive_agentless", "intransitive")]
    charges_body = [m.charge for m in body if m.axis in comparison]
    charges_head = [m.charge for m in head if m.axis in comparison or m.axis == "sensational"]
    return {
        "loaded_per_100w": round(loaded_body * per100, 3),
        "headline_loaded": round(loaded_head, 3),
        "headline_loaded_per_10w": round(loaded_head * 10.0 / hwc, 3),
        "mean_charge_body": round(sum(charges_body) / len(charges_body), 3) if charges_body else 0.0,
        "mean_charge_headline": round(sum(charges_head) / len(charges_head), 3) if charges_head else 0.0,
        "hedging_per_100w": rate("hedging"),
        "anonymous_per_100w": rate("anonymous_sources"),
        "boosters_per_100w": rate("boosters"),
        "sensational_per_100w": rate("sensational"),
        "transparency_count": float(sum(1 for m in mentions if m.axis == "transparency")),
        "attribution_per_100w": round(sum(1 for m in mentions if m.axis == "attribution" and m.charge <= 0.1) * per100, 3),
        "loaded_attribution_per_100w": round(sum(1 for m in own if m.axis == "attribution" and m.charge >= 0.3) * per100, 3),
        "agentless_share": round(len(agentless) / len(voiced), 3) if voiced else 0.0,
        "voiced_mentions": float(len(voiced)),
    }


def framing_vector(result: FramingResult, lexicon: Lexicon) -> list[float]:
    """Dense framing features: per comparison axis [presence, charge, agency, valence, certainty] + global metrics."""
    import math

    vec: list[float] = []
    for axis_name in lexicon.comparison_axes:
        a = result.axes.get(axis_name)
        if a:
            vec += [math.log1p(a["count"] * 100.0 / result.word_count), a["mean_charge"], a["mean_agency"],
                    a["mean_valence"], a["mean_certainty"]]
        else:
            vec += [0.0, 0.0, 0.0, 0.0, 0.0]
    m = result.metrics
    vec += [m["loaded_per_100w"], m["headline_loaded_per_10w"], m["hedging_per_100w"], m["anonymous_per_100w"],
            m["boosters_per_100w"], m["sensational_per_100w"], m["agentless_share"], m["loaded_attribution_per_100w"]]
    return vec


def explain_text(text: str, lexicon: Lexicon | None = None, title: str = "") -> str:
    """Human-readable breakdown of the framing words in a piece of text (used by the CLI)."""
    lexicon = lexicon or Lexicon()
    res = analyze(title, text, lexicon)
    if not res.mentions:
        return "No framing-lexicon words found."
    lines = []
    for m in res.mentions:
        axis = lexicon.axes[m.axis]
        note = f"  voice={m.voice}" if m.voice not in ("n/a",) else ""
        q = "  (inside a quote)" if m.in_quote else ""
        lines.append(f"- '{m.surface}' -> {axis.label} / {m.term}: charge={m.charge:+.2f} agency={m.agency:+.2f} "
                     f"valence={m.valence:+.2f} certainty={m.certainty:+.2f}{note}{q}")
    alts = []
    for axis_name in {m.axis for m in res.mentions}:
        axis = lexicon.axes[axis_name]
        if axis.marker:
            continue
        used = {m.term for m in res.mentions if m.axis == axis_name}
        calmer = sorted((t for t in axis.terms.values() if t.name not in used), key=lambda t: t.charge)[:3]
        if calmer:
            alts.append(f"  {axis.label}: more neutral options -> " + ", ".join(t.name for t in calmer))
    return "\n".join(lines + (["", "Alternatives:"] + alts if alts else []))
