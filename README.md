# AI News Scraper & Reliability Analyzer

**Compares stories across news organizations and scores source reliability.**

![Tests](https://github.com/loeffenkeller-commits/ai-news-reliability-analyzer/actions/workflows/tests.yml/badge.svg)

| | |
|---|---|
| **My role** | Developer |
| **Tech stack** | Python, web scraping, AI-based vectorization (sentence-transformers, TF-IDF / LSA, scikit-learn) |

A Python web scraper that collects news articles from multiple organizations and identifies similar stories. It uses
AI-based vectorization to measure similarity across sources, and a reliability scoring system to surface the most
trustworthy reporting on a topic.

The core idea: outlets covering the same event make different **word choices**. *Died*, *killed*, *murdered* and
*executed* can all describe the same deaths. *Demonstrators* and *rioters* can be the same crowd. *Asylum seekers* and
*illegal aliens* can be the same people. The analyzer lines those choices up side by side, measures how loaded each one
is, and uses that together with sourcing, corroboration and other signals to score the reporting.

Every morning it can **email you a digest**: the day's important stories, what actually happened (from the facts
most outlets agree on), how each outlet spun it, and which stories were blown way out of proportion.

![Report screenshot](docs/screenshot.png)

---

## How a topic moves through the analyzer

```mermaid
flowchart LR
    A["1 - Scrape<br/>RSS feeds from 20+ outlets<br/>full text where robots.txt allows"] --> B["2 - Vectorize<br/>8 vector spaces per article"]
    B --> C["3 - Group stories<br/>semantic + keywords + entities + phrasing<br/>must agree"]
    C --> D["4 - Compare word choice<br/>died / killed / murdered<br/>protesters / rioters ..."]
    D --> E["5 - Score reliability<br/>sourcing, neutral language,<br/>corroboration, framing ..."]
    E --> F["Report + daily email<br/>what happened, how it was spun,<br/>what was blown out of proportion"]
```

1. **Scrape** – reads each outlet's RSS/Atom feeds, then downloads the article page and extracts the body text
   (JSON-LD `articleBody` → `trafilatura` if installed → paragraph heuristics). It respects `robots.txt`, waits between
   requests to the same site, caches pages, and falls back to the feed summary when a page is blocked or paywalled.
2. **Vectorize** – builds eight independent representations of every article (below).
3. **Group stories** – each grouping vector space votes on whether two articles describe the same event. The votes are
   combined and clustered (average-linkage agglomerative clustering), so articles are grouped only when several
   independent representations agree. Articles published more than 96 hours apart are never grouped.
4. **Compare word choice** – for every story covered by two or more outlets, builds an outlet × word table for each
   synonym group, finds the consensus word and the most neutral word, and flags outlets whose choices are more charged,
   more hostile, more sympathetic, or that hide who caused the deaths. It also checks whether outlets agree on figures
   (death tolls, injuries, arrests, crowd sizes).
5. **Score reliability** – gives every article a 0–100 score with plain-language reasons, then rolls the scores up per
   outlet.

## Several vectors for a reliable scope

No single vector is trustworthy on its own: an embedding can match two different protests in two cities, keyword
overlap can miss a rewritten story, and entity overlap can match unrelated stories about the same politician. Requiring
several to agree gives a much more reliable picture.

| Vector space | Role | What it captures |
|---|---|---|
| `semantic` | grouping (40%) | AI sentence embedding of headline + lead (`all-MiniLM-L6-v2`), LSA fallback |
| `keywords` | grouping (25%) | TF-IDF over content words and two-word phrases |
| `entities` | grouping (25%) | People, places, organizations and event-tied figures ("3 people dead") |
| `phrasing` | grouping (10%) | Shared exact three-word sequences – reveals shared wire copy and quotes |
| `word_choice` | framing | Which synonym each outlet chose (TF-IDF over lexicon terms) |
| `framing` | framing | Charge, agency, valence, certainty per synonym group + hedging, passive voice |
| `style` | framing | Sentence length, quoting, figures, first/second person, "should/must" |
| `tone` | framing | Positive / negative language outside of quotes |

The report shows, per story, how many article pairs each grouping space agreed on and how similarly the outlets wrote
it in each framing space.

## Word choice analysis

`config/framing_lexicon.yaml` holds **13 synonym groups** (deaths, the violent event, armed groups, protesters, the
protest, attribution verbs, criticism verbs, migrants, migration numbers, economic moves, captivity, suspects, contested
political vocabulary) and **5 marker groups** (hedging, anonymous sources, transparency, certainty boosters,
sensational language) – about 300 terms in all. Each term is scored on four dimensions:

| Dimension | Range | Meaning |
|---|---|---|
| `charge` | 0 → 1 | How emotionally loaded the word is |
| `agency` | -1 → 1 | -1 = no responsible actor ("died"), +1 = a deliberate, culpable actor ("murdered") |
| `valence` | -1 → 1 | How the word casts the people it refers to (hostile ↔ sympathetic) |
| `certainty` | -1 → 1 | Casts doubt ("claimed") ↔ asserts as fact ("revealed", "admitted") |

Example from the deaths group:

| Word | charge | agency | |
|---|---|---|---|
| died / lost their lives | 0.0 / 0.1 | -1.0 | no one caused it |
| killed | 0.3 | 0.3 | someone or something caused it |
| shot dead / gunned down | 0.5 / 0.7 | 0.6 / 0.7 | a shooter is implied |
| murdered / executed | 0.8 | 1.0 | deliberate and culpable |
| massacred / slaughtered | 0.95 | 1.0 | deliberate, mass, maximally charged |

Beyond the dictionary, the analyzer also reads **how** the word was used:

- **Voice and agency** – "Police killed two men" (actor named, active), "two men were killed" (passive, no actor),
  "two men were killed by police" (passive, actor named), "two men died" (no actor possible). An outlet that describes
  deaths without saying who caused them while others name an actor is flagged.
- **Quotes are excluded** – words inside direct quotes are the speaker's choice, not the outlet's.
- **Context checks** – "executed the order", "killed the bill" and "the climber fell" are ignored; economic words only
  count near economic terms.

Try it on any sentence:

```
python -m newsanalyzer framing "Three protesters were gunned down by police as rioters looted shops"
```

## Reliability score

| Component | Weight | Higher when… |
|---|---|---|
| Sourcing | 18% | statements are attributed and quoted; fewer anonymous sources |
| Neutral language | 20% | few loaded synonyms, sensational words or certainty boosters |
| Framing vs. other outlets | 14% | word choices are no more charged or one-sided than other outlets' coverage of the same story |
| Corroboration | 16% | names and figures also appear in other outlets' coverage; no conflicting death tolls etc. |
| Specificity | 10% | concrete figures and named entities |
| Headline fidelity | 8% | headline no more charged than the body; no clickbait or question headline |
| Objectivity | 9% | little first/second person or "should/must" outside quotes; not an opinion URL |
| Transparency | 5% | says what it couldn't verify / who declined comment; byline and date |

Framing and corroboration only apply when another outlet covered the same story (weights are renormalized otherwise).
Short articles (feed summaries) are pulled toward 50 because there is less text to judge.

Being *calmer* than the other outlets is not penalized much – a neutral outlet shouldn't lose points because everyone
else was sensational. Being more charged or more one-sided than the consensus is.

> **What the score is not.** It measures how the reporting is written – sourcing, wording, agreement with other
> outlets – not whether its claims are true. A low score is a reason to read more carefully, not proof of bias or
> error. By default no outside ratings are used; you can add your own `prior` per outlet in `sources.yaml` and blend it
> in with `--prior-weight`.

---

## Daily email digest

Every morning the analyzer emails a short, organized recap of the news:

![Daily email digest](docs/digest.png)

- **Quick take** – the biggest story, the most overblown one, and today's most reliable and most loaded outlets.
- **Top stories** – ranked by how many outlets independently covered them. Each card shows:
  - **What happened** – real sentences from the coverage, chosen because they carry the names and figures most
    outlets agree on and use no loaded words, hedging or unnamed sources. Nothing is generated or invented.
  - **Outlets agree on** – the figures and names that several outlets reported.
  - **Disputed** – figures outlets disagree on (e.g. "Lakeview Ledger says 4 people dead (others: 3)").
  - **How each outlet worded it** – outlets grouped by the word they leaned on, colored from neutral to loaded
    (died → killed → massacred, demonstrators → rioters).
  - **Spin to watch for** – which outlet cast the people involved more negatively or more sympathetically, or
    described deaths without saying who caused them.
  - **Best read / Most loaded** – links to the most reliable and the most charged coverage.
- **Blown out of proportion / heavily slanted** – small events covered as if they were huge. A story is flagged when
  the coverage is loud but has little substance behind it: lots of charged and sensational words (compared with the
  day's typical story), headlines more dramatic than the articles, few facts outlets can agree on, speculation and
  unnamed sources, and a lot of opinion voice. The card shows **what actually happened** next to **how it was sold**
  (the loudest headlines), lists **why it's flagged**, and names the outlets **pushing it hardest** (much louder than the
  rest, or running several pieces when others ran one). Stories with hard outcomes such as deaths are never called
  overblown – they can still be flagged as slanted.
- **Outlet scorecard** – each outlet's reliability score for the day and how many loaded words it used.

### Set it up (about 5 minutes, all in the browser)

The email is sent from a Gmail account using a Gmail *App Password* (a separate password just for this, which you can
revoke at any time).

1. **Turn on 2-Step Verification** for the Gmail account that will send the digest (Google Account → Security).
   Google only lets you create app passwords once it's on.
2. **Create an App Password** at <https://myaccount.google.com/apppasswords>. Name it "News digest" and copy the
   16-character password (it's shown only once).
3. In this repository go to **Settings → Secrets and variables → Actions → New repository secret** and add:

   | Secret | Value |
   |---|---|
   | `DIGEST_TO` | the email address to send the digest to (separate several with commas) |
   | `SMTP_USERNAME` | the Gmail address that sends it |
   | `SMTP_PASSWORD` | the 16-character app password |

   Using another provider? Also add `SMTP_HOST` and `SMTP_PORT` (465 for SSL or 587 for STARTTLS).
4. **Test it:** Actions → **Scrape & analyze the news** → **Run workflow** (leave "Email the digest" ticked).
   The email arrives about 10 minutes later. Check your spam folder the first time and mark it "Not spam".

After that it arrives on its own every morning (the run starts at 6:23 am New York time in winter and 7:23 am in summer;
GitHub sometimes starts scheduled runs a little late). Secrets stay private even though the repository is public, and
everyone on the list is BCC'd, so recipients don't see each other's addresses.

**Two things to know**
- GitHub pauses scheduled workflows in public repositories after 60 days without any repository activity. If the
  emails stop, open the Actions tab and click **Enable workflow** (any commit also resets the clock).
- To stop the emails, delete the `DIGEST_TO` secret. To change when it arrives, edit the `cron` line in
  `.github/workflows/analyze.yml` (times are UTC).

To preview the digest without email, open `digest.html` in the run's **news-report** artifact, or the synthetic one in
`examples/sample_report/digest.html`.

---

## Running it (no installs needed)

Everything runs on GitHub's servers through **GitHub Actions**.

1. Open the **Actions** tab → **Scrape & analyze the news** → **Run workflow**.
   Optionally type a topic (e.g. `ceasefire, gaza` or `tariffs`) and how many hours back to look.
2. When the run finishes, download **news-report** under *Artifacts* and open `index.html`.
3. *(Optional)* To get a live website that updates daily: **Settings → Pages → Source: GitHub Actions**.
   After the next run the report is published at `https://<your-username>.github.io/ai-news-reliability-analyzer/`
   (the synthetic demo is at `/sample/`).

The workflow also runs once a day on its own. The **Tests** workflow runs the test suite and the offline demo on every
push.

## Running it locally (optional)

```bash
pip install -r requirements.txt            # core
pip install -r requirements-ai.txt         # optional: AI embeddings + better text extraction

python -m newsanalyzer demo                # offline demo on the synthetic sample -> examples/sample_report/
python -m newsanalyzer run --out site      # scrape all outlets, analyze, write site/index.html
python -m newsanalyzer run --topic "ceasefire, truce" --hours 24
python -m newsanalyzer scrape --articles data/articles.json   # just collect
python -m newsanalyzer analyze --articles data/articles.json  # analyze a saved collection
python -m newsanalyzer digest --analysis site/analysis.json   # rebuild digest.html / digest.txt
DIGEST_TO=you@example.com SMTP_USERNAME=... SMTP_PASSWORD=... \
  python -m newsanalyzer digest --analysis site/analysis.json --send   # and email it
```

Useful options: `--embedder lsa|transformer|auto`, `--no-fulltext` (feed summaries only, fast), `--cut 0.6`
(stricter story grouping), `--max-per-feed 40`, `-v` for progress logs.

## Output

| File | Contents |
|---|---|
| `index.html` | Self-contained report: outlet ranking, every multi-outlet story with vector agreement, word-choice tables, figures, ranked coverage with reasons |
| `digest.html` / `digest.txt` | The daily email (HTML and plain-text versions) |
| `analysis.json` | Everything: per-article framing mentions, style features, scores, story comparisons, pairwise similarities |
| `articles.csv` | One row per article with score components – easy to open in a spreadsheet |

## Customizing

- **Outlets** – `config/sources.yaml`. Add any RSS/Atom feed; set `enabled: false` to skip one.
- **Word choices** – `config/framing_lexicon.yaml`. Add synonym groups or terms, adjust scores, add context or exclude
  words. The file is documented at the top.
- **Grouping** – thresholds and weights per vector space in `newsanalyzer/clustering.py` (`DEFAULT_GROUPING`).
- **Score weights** – `WEIGHTS` in `newsanalyzer/reliability.py`.

## Project structure

```
newsanalyzer/
  scraper.py        RSS/Atom parsing, polite fetching, article text extraction
  text.py           sentences, entities, figures tied to events, inflections
  framing.py        lexicon loading, word-choice detection, voice/agency analysis
  style.py          stylometry and tone features
  vectors.py        the eight vector spaces
  clustering.py     multi-vector voting and story grouping
  compare.py        outlet-by-outlet word choice and figure comparison
  reliability.py    article and outlet scoring with reasons
  summarize.py      "what actually happened" from sentences most outlets agree on
  signals.py        importance, overhype and slant per story
  digest.py         the daily email (templates/digest_email.html.j2)
  emailer.py        SMTP sending, configured by GitHub secrets
  pipeline.py       end-to-end analysis
  report.py         HTML / JSON / CSV output (templates/report.html.j2)
  cli.py            command-line interface
config/             sources.yaml, framing_lexicon.yaml
data/sample/        synthetic articles for the offline demo and tests
examples/           generated sample report
tests/              pytest suite
.github/workflows/  scheduled analysis + tests
```

## Limitations

- The lexicon is English-only and hand-curated; it will miss framing it doesn't know about, and some words are
  ambiguous in ways the context checks don't catch.
- Entity extraction is heuristic unless spaCy and `en_core_web_sm` are installed (they're picked up automatically).
- Paywalled or bot-blocked pages are analyzed from their feed summary only, which gives less to work with (the report
  marks these and lowers their confidence).
- Outlets that publish more articles get more stable outlet scores; with few articles the outlet score is noisy.

## Sample data

`data/sample/sample_articles.json` is **synthetic**: the outlets (Meridian Wire, Lakeview Ledger, Northgate Herald,
Summit Daily Post, Coastal Dispatch, The Evening Bugle), places and people are invented to demonstrate the analysis
without depending on live feeds. It is used by the tests and the `demo` command.
