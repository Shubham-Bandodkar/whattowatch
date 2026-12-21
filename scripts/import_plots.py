"""Full plot summaries from English Wikipedia, saved to data/plots.db.

TMDB overviews are 2-3 sentences, so a search for a remembered scene ("a man escapes prison
through a sewer pipe") has nothing to match. Wikipedia's "Plot" sections are 400-700 words
and usually describe those scenes. Wikidata links each TMDB id to its Wikipedia article.

    python -m scripts.import_plots                 # titles with at least 50 votes
    python -m scripts.import_plots --min-votes 20

It resumes where it stopped. Text is CC BY-SA (credit Wikipedia on the site).
"""
import argparse
import html
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from app import config
from app.plots import build_fts

PLOTS_PATH = config.PLOTS_PATH
SPARQL = "https://query.wikidata.org/sparql"
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "PlotlineBot/0.1 (hobby movie search)"}
WORKERS = 4   # parallel requests to Wikipedia
PLOT_HEADINGS = r"(?:Plot|Plot summary|Synopsis|Premise|Story|Storyline|Summary)"

session = requests.Session()
session.headers.update(HEADERS)


def _get(url: str, params: dict, tries: int = 6) -> requests.Response:
    for k in range(tries):
        r = session.get(url, params=params, timeout=120)
        if r.status_code not in (429, 500, 502, 503, 504):
            r.raise_for_status()
            return r
        time.sleep(int(r.headers.get("Retry-After") or 5 * (k + 1)))
    r.raise_for_status()
    return r


def articles(tmdb_ids: list[int], prop: str) -> dict[int, str]:
    """TMDB id -> English Wikipedia article title. prop: P4947 (movies) or P4983 (TV)."""
    out = {}
    for i in range(0, len(tmdb_ids), 300):
        values = " ".join(f'"{t}"' for t in tmdb_ids[i:i + 300])
        query = f"""SELECT ?t ?name WHERE {{ VALUES ?t {{ {values} }} ?f wdt:{prop} ?t .
          ?a schema:about ?f ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?name . }}"""
        rows = _get(SPARQL, {"query": query, "format": "json"}).json()["results"]["bindings"]
        for b in rows:
            out.setdefault(int(b["t"]["value"]), b["name"]["value"])
    return out


def clean_wikitext(text: str) -> str:
    """Wikitext -> plain sentences: drop references, templates, comments and link markup."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<ref[^>/]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    for _ in range(5):   # templates can nest
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    for _ in range(3):   # innermost first: picture captions can hold links of their own
        text = re.sub(r"\[\[(?:File|Image):[^\[\]]*\]\]", "", text)
        text = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://[^\s\]]+ ?([^\]]*)\]", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("'''", "").replace("''", "")
    text = re.sub(r"^=+.*?=+\s*$", " ", text, flags=re.M)   # sub-headings inside the plot
    return tidy(text)


def tidy(text: str) -> str:
    """Last clean-up, also run over saved plots: entities (&nbsp;) and stray link brackets."""
    text = html.unescape(text).replace("[[", "").replace("]]", "")
    text = re.sub(r"\|\s*(?:alt|upright|thumb)\b[^|.]*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def plot_section(wikitext: str) -> str:
    m = re.search(rf"^==\s*{PLOT_HEADINGS}\b[^=\n]*==\s*$(.*?)(?=^==[^=]|\Z)", wikitext, re.M | re.S | re.I)
    return clean_wikitext(m.group(1)) if m else ""


def fetch_plots(titles: list[str]) -> dict[str, str]:
    """Article title -> plot text, 50 articles per request."""
    params = {"action": "query", "format": "json", "formatversion": 2, "prop": "revisions",
              "rvprop": "content", "rvslots": "main", "redirects": 1, "titles": "|".join(titles)}
    q = _get(API, params).json()["query"]
    back = {}   # final title -> the title we asked for
    for step in q.get("normalized", []) + q.get("redirects", []):
        back[step["to"]] = back.get(step["from"], step["from"])
    out = {}
    for page in q.get("pages", []):
        revs = page.get("revisions")
        if revs:
            plot = plot_section(revs[0]["slots"]["main"]["content"])
            if len(plot.split()) >= 40:
                out[back.get(page["title"], page["title"])] = plot
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-votes", type=int, default=50)
    args = ap.parse_args()

    db = sqlite3.connect(PLOTS_PATH)
    db.execute("CREATE TABLE IF NOT EXISTS plots (id INTEGER PRIMARY KEY, article TEXT, plot TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS checked (id INTEGER PRIMARY KEY)")   # looked up, no plot
    done = {r[0] for r in db.execute("SELECT id FROM plots UNION SELECT id FROM checked")}

    movies = sqlite3.connect(config.DB_PATH)
    ids = [r[0] for r in movies.execute(
        "SELECT id FROM movies WHERE vote_count >= ? ORDER BY vote_count DESC", (args.min_votes,))
        if r[0] not in done]
    print(f"{len(ids)} titles to look up")

    # Our ids: movies are TMDB ids, TV shows are negative TMDB ids
    links = {i: a for i, a in articles([i for i in ids if i > 0], "P4947").items()}
    links.update({-i: a for i, a in articles([-i for i in ids if i < 0], "P4983").items()})
    print(f"{len(links)} have an English Wikipedia article")
    db.executemany("INSERT OR IGNORE INTO checked VALUES (?)", [(i,) for i in ids if i not in links])
    db.commit()

    by_article = {}
    for i, a in links.items():
        by_article.setdefault(a, []).append(i)
    names = list(by_article)
    batches = [names[k:k + 50] for k in range(0, len(names), 50)]
    found = 0
    # A few requests at a time: each one downloads ~50 full articles, so it's slow on its own
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for n, (batch, plots) in enumerate(zip(batches, pool.map(fetch_plots, batches))):
            k = n * 50
            rows = [(i, a, plots[a]) for a in batch if a in plots for i in by_article[a]]
            db.executemany("INSERT OR REPLACE INTO plots VALUES (?, ?, ?)", rows)
            db.executemany("INSERT OR IGNORE INTO checked VALUES (?)",
                           [(i,) for a in batch if a not in plots for i in by_article[a]])
            db.commit()
            found += len(rows)
            if k % 2000 == 0:
                print(f"  {k + len(batch)}/{len(names)} articles, {found} plots", flush=True)
    build_index(db)
    print(f"done: {db.execute('SELECT COUNT(*) FROM plots').fetchone()[0]} plots in {PLOTS_PATH}")


def build_index(db: sqlite3.Connection) -> None:
    db.create_function("tidy", 1, tidy)
    db.execute("UPDATE plots SET plot = tidy(plot)")   # rows saved before a clean-up fix
    db.execute("DROP TABLE IF EXISTS checked")         # resume bookkeeping is no longer needed
    db.commit()
    build_fts(db)
    db.execute("VACUUM")


if __name__ == "__main__":
    main()
