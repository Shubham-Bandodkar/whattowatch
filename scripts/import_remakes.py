"""Which film is a remake of which, from Wikidata (free, CC0), saved to app/data/remakes.json.

TMDB tags remakes but never says of what, so the links come from Wikidata's "based on"
(P144) and "derivative work" (P4969). Run after a data refresh:

    python -m scripts.import_remakes

"Based on" also covers sequels and spin-offs (Mufasa -> The Lion King), so a pair is kept
only when it looks like a remake: a different language (Laal Singh Chaddha <- Forrest Gump),
the same title (Don 2006 <- Don 1978), or TMDB tags the newer film as a remake.
"""
import csv
import io
import json
import sqlite3
from collections import defaultdict

import requests

from app import config
from app.titles import normalize


SPARQL = "https://query.wikidata.org/sparql"
HEADERS = {"Accept": "text/csv", "User-Agent": "PlotlineRemakeImport/0.1 (hobby project)"}

# Pairs where both films have a TMDB id
QUERY_TMDB = """SELECT DISTINCT ?a ?b WHERE {
  { ?fa wdt:P144 ?fb . } UNION { ?fb wdt:P4969 ?fa . }
  ?fa wdt:P4947 ?a . ?fb wdt:P4947 ?b . }"""
# Indian-language films, matched by title and year when a TMDB id is missing
QUERY_INDIAN = """SELECT DISTINCT ?a ?b ?al ?bl ?ay ?by WHERE {
  { ?fa wdt:P144 ?fb . } UNION { ?fb wdt:P4969 ?fa . }
  ?fb wdt:P31/wdt:P279* wd:Q11424 .
  { ?fa wdt:P364 ?l } UNION { ?fb wdt:P364 ?l }
  VALUES ?l { wd:Q1568 wd:Q5885 wd:Q8097 wd:Q36236 wd:Q33673 wd:Q1571 wd:Q9610 wd:Q58635 }
  OPTIONAL { ?fa wdt:P4947 ?a } OPTIONAL { ?fb wdt:P4947 ?b }
  OPTIONAL { ?fa rdfs:label ?al FILTER(lang(?al)="en") } OPTIONAL { ?fb rdfs:label ?bl FILTER(lang(?bl)="en") }
  OPTIONAL { ?fa wdt:P577 ?ad BIND(YEAR(?ad) AS ?ay) } OPTIONAL { ?fb wdt:P577 ?bd BIND(YEAR(?bd) AS ?by) } }"""
REMAKE_KEYWORDS = {"remake", "remakes", "based on movie", "unofficial remake", "film remake",
                   "live action remake", "animated remake", "horror remake",
                   "color remake of black and white film"}


def fetch(query: str) -> list[dict]:
    r = requests.get(SPARQL, params={"query": query}, headers=HEADERS, timeout=180)
    r.raise_for_status()
    return list(csv.DictReader(io.StringIO(r.text)))


def main() -> None:
    conn = sqlite3.connect(config.DB_PATH)
    info = {r[0]: r for r in conn.execute(
        "SELECT id, title, year, original_language, keywords FROM movies WHERE media_type = 'movie'")}
    by_title = defaultdict(list)
    for r in info.values():
        by_title[normalize(r[1])].append(r)

    def find(tmdb_id: str, label: str, year: str) -> int | None:
        if tmdb_id.isdigit() and int(tmdb_id) in info:
            return int(tmdb_id)
        for r in by_title.get(normalize(label or ""), []):
            if year and r[2] and abs(int(year) - r[2]) <= 1:
                return r[0]
        return None

    pairs = set()
    for row in fetch(QUERY_TMDB) + fetch(QUERY_INDIAN):
        a = find(row.get("a", ""), row.get("al", ""), row.get("ay", ""))
        b = find(row.get("b", ""), row.get("bl", ""), row.get("by", ""))
        if a and b and a != b:
            pairs.add((a, b))

    kept = []
    for remake, original in sorted(pairs):
        r, o = info[remake], info[original]
        if r[2] and o[2] and r[2] < o[2]:      # a remake can't be older than its original
            continue
        tagged = {k.lower() for k in json.loads(r[4] or "[]")} & REMAKE_KEYWORDS
        if r[3] != o[3] or normalize(r[1]) == normalize(o[1]) or tagged:
            kept.append({"remake": remake, "original": original, "source": "wikidata"})
    out = config.ROOT / "app" / "data" / "remakes.json"
    out.write_text("[\n" + ",\n".join(json.dumps(k) for k in kept) + "\n]\n")   # one link per line: readable diffs
    print(f"{len(kept)} remake links saved to {out}")


if __name__ == "__main__":
    main()
