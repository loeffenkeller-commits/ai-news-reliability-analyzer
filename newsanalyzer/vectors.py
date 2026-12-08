"""Several independent vector representations of every article.

No single representation is trustworthy on its own: a semantic embedding can
match two different protests in two different cities, keyword overlap can miss
a rewritten story, and entity overlap can match unrelated stories about the same
politician. Using several spaces - and requiring them to agree - gives a much
more reliable picture of which articles really cover the same story, and a
separate set of spaces describes *how* each outlet wrote it.

Grouping spaces (what the story is about)
    semantic     AI sentence embeddings (sentence-transformers) or LSA fallback
    keywords     TF-IDF over content words and two-word phrases
    entities     people, places, organizations and the figures attached to them
    phrasing     shared three-word sequences (detects shared wire copy / quotes)

Framing spaces (how the story was told)
    word_choice  which synonym each outlet picked (died vs killed vs murdered ...)
    framing      charge / agency / valence / certainty per axis + hedging, passive voice
    style        sentence length, quoting, numbers, opinion markers ...
    tone         positive / negative language outside of quotes
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.preprocessing import normalize as l2_normalize

from .framing import FramingResult, Lexicon, framing_vector
from .models import Article
from .style import STYLE_KEYS, TONE_KEYS
from .text import STOPWORDS, content_words, entities, extract_quantities, stem, stemmed_tokens

log = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class VectorSpace:
    name: str
    role: str  # "grouping" | "framing"
    description: str
    similarity: np.ndarray
    backend: str = ""
    features: list[str] = field(default_factory=list)
    matrix: np.ndarray | None = None
    display: dict[str, str] = field(default_factory=dict)  # stemmed feature -> readable word(s)


# --------------------------------------------------------------------------- helpers

def _cosine(X) -> np.ndarray:
    S = cosine_similarity(X)
    np.fill_diagonal(S, 1.0)
    return np.clip(S, 0.0, 1.0)


def _rbf_from_dense(M: np.ndarray) -> np.ndarray:
    """Similarity for dense numeric features: z-score columns, then RBF with a median bandwidth."""
    M = np.asarray(M, dtype=float)
    if M.shape[0] < 2:
        return np.ones((M.shape[0], M.shape[0]))
    sd = M.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (M - M.mean(axis=0)) / sd
    D = euclidean_distances(Z)
    off = D[~np.eye(len(D), dtype=bool)]
    sigma = float(np.median(off)) if off.size and np.median(off) > 0 else 1.0
    S = np.exp(-(D ** 2) / (2 * sigma ** 2))
    np.fill_diagonal(S, 1.0)
    return S


def _semantic_text(a: Article) -> str:
    return f"{a.title}. {a.body[:2000]}"


def semantic_embeddings(texts: list[str], embedder: str = "auto", model_name: str = DEFAULT_MODEL):
    """Return (matrix, backend_name). Tries sentence-transformers, falls back to LSA."""
    if embedder in ("auto", "transformer"):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            model = SentenceTransformer(model_name)
            emb = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
            return np.asarray(emb, dtype=float), f"sentence-transformers ({model_name.split('/')[-1]})"
        except Exception as exc:
            if embedder == "transformer":
                raise
            log.info("sentence-transformers unavailable (%s); using LSA embeddings", exc.__class__.__name__)
    vec = TfidfVectorizer(tokenizer=stemmed_tokens, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                          sublinear_tf=True, max_features=60000)
    X = vec.fit_transform(texts)
    k = min(128, X.shape[0] - 1, X.shape[1] - 1)
    if k >= 2:
        Z = TruncatedSVD(n_components=k, random_state=0).fit_transform(X)
        return l2_normalize(Z), f"LSA ({k} dims)"
    return l2_normalize(X.toarray()), "TF-IDF"


def entity_tokens(a: Article, outlet_names: set[str]) -> list[str]:
    toks = []
    for e in entities(a.full):
        e = e.replace("'s", "").strip()
        if e and e not in outlet_names:
            toks.append("ent:" + e)
    for q in extract_quantities(a.full):
        if q["key"]:
            v = q["value"]
            toks.append(f"num:{int(v) if v == int(v) else v}:{q['key']}")
    return toks


# --------------------------------------------------------------------------- build

def build_spaces(
    articles: list[Article],
    framings: list[FramingResult],
    styles: list[dict],
    lexicon: Lexicon,
    embedder: str = "auto",
    model_name: str = DEFAULT_MODEL,
) -> dict[str, VectorSpace]:
    n = len(articles)
    if n == 0:
        return {}
    spaces: dict[str, VectorSpace] = {}
    outlet_names = {a.outlet.lower() for a in articles}

    # 1. semantic ----------------------------------------------------------------
    emb, backend = semantic_embeddings([_semantic_text(a) for a in articles], embedder, model_name)
    spaces["semantic"] = VectorSpace("semantic", "grouping",
                                     "AI embedding of headline + lead: what the story means", _cosine(emb),
                                     backend=backend, matrix=emb)

    # 2. keywords ----------------------------------------------------------------
    texts = [a.full for a in articles]
    kv = TfidfVectorizer(tokenizer=stemmed_tokens, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                         sublinear_tf=True, min_df=1)
    try:
        KX = kv.fit_transform(texts)
        spaces["keywords"] = VectorSpace("keywords", "grouping", "TF-IDF keyword and two-word-phrase overlap",
                                         _cosine(KX), backend="tf-idf 1-2 grams",
                                         features=list(kv.get_feature_names_out()))
        spaces["keywords"].matrix = KX
        surface: dict[str, Counter] = {}
        for t in texts:
            for w in content_words(t):
                surface.setdefault(stem(w), Counter())[w] += 1
        readable = {st: c.most_common(1)[0][0] for st, c in surface.items()}
        spaces["keywords"].display = {f: " ".join(readable.get(p, p) for p in f.split())
                                      for f in spaces["keywords"].features}
    except ValueError:  # empty vocabulary
        spaces["keywords"] = VectorSpace("keywords", "grouping", "TF-IDF keyword overlap", np.eye(n))

    # 3. entities ----------------------------------------------------------------
    ent_docs = [entity_tokens(a, outlet_names) for a in articles]
    if any(ent_docs):
        ev = TfidfVectorizer(analyzer=lambda d: d, sublinear_tf=True)
        EX = ev.fit_transform(ent_docs)
        spaces["entities"] = VectorSpace("entities", "grouping",
                                         "Named people, places, organizations and figures", _cosine(EX),
                                         backend="tf-idf over entities", features=list(ev.get_feature_names_out()))
    else:
        spaces["entities"] = VectorSpace("entities", "grouping", "Named entities", np.eye(n))

    # 4. phrasing ----------------------------------------------------------------
    pv = TfidfVectorizer(ngram_range=(3, 3), token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, lowercase=True)
    try:
        PX = pv.fit_transform([a.body or a.title for a in articles])
        spaces["phrasing"] = VectorSpace("phrasing", "grouping",
                                         "Shared exact three-word phrases (wire copy, shared quotes)", _cosine(PX),
                                         backend="word 3-gram shingles")
    except ValueError:
        spaces["phrasing"] = VectorSpace("phrasing", "grouping", "Shared phrasing", np.eye(n))

    # 5. word choice ---------------------------------------------------------------
    comparison = set(lexicon.comparison_axes)
    wc_docs = [{k: v for k, v in f.term_counts().items() if k.split(":")[0] in comparison} for f in framings]
    if any(wc_docs):
        dv = DictVectorizer()
        # tf-idf so that words every outlet uses ("said") count less than distinctive choices ("massacred")
        WX = TfidfTransformer(sublinear_tf=True).fit_transform(dv.fit_transform(wc_docs))
        S = _cosine(WX)
        empty = np.array([not d for d in wc_docs])
        S[empty, :] = 0.0
        S[:, empty] = 0.0
        np.fill_diagonal(S, 1.0)
        spaces["word_choice"] = VectorSpace("word_choice", "framing",
                                            "Which synonym was chosen (died / killed / murdered ...)", S,
                                            backend="lexicon term counts", features=list(dv.get_feature_names_out()))
    else:
        spaces["word_choice"] = VectorSpace("word_choice", "framing", "Synonym choice", np.eye(n))

    # 6. framing (dense) -------------------------------------------------------------
    FM = np.array([framing_vector(f, lexicon) for f in framings])
    spaces["framing"] = VectorSpace("framing", "framing",
                                    "Charge, agency, valence and certainty of word choices + hedging and passive voice",
                                    _rbf_from_dense(FM), backend="lexicon dimensions", matrix=FM)

    # 7. style ------------------------------------------------------------------------
    SM = np.array([[s[k] for k in STYLE_KEYS] for s in styles])
    spaces["style"] = VectorSpace("style", "framing", "Sentence length, quoting, figures, opinion markers",
                                  _rbf_from_dense(SM), backend="stylometry", features=STYLE_KEYS, matrix=SM)

    # 8. tone ---------------------------------------------------------------------------
    TM = np.array([[s[k] for k in TONE_KEYS] for s in styles])
    spaces["tone"] = VectorSpace("tone", "framing", "Positive / negative language outside quotes",
                                 _rbf_from_dense(TM), backend="tone lexicon", features=TONE_KEYS, matrix=TM)
    return spaces
