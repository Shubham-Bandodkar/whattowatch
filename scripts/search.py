"""Phase 3 CLI: try queries against the index.

    python -m scripts.search "five friends at a cabin, slasher vibe"
    python -m scripts.search            # interactive prompt
    python -m scripts.search --eval     # run the sample queries and report where the expected movie ranks
"""
import argparse
import json

from app import config
from app.retrieval import search

SAMPLES = config.ROOT / "scripts" / "sample_queries.json"


def show(query: str, k: int) -> None:
    print(f"\n> {query}")
    for i, m in enumerate(search(query, top_k=k), 1):
        print(f"{i:>3}. {m['title']} ({m['year']})  ★{m['rating']:.1f}  {m['vote_count']} votes"
              f"  sim {m['similarity']:.3f}  score {m['score']:.3f}")


def evaluate(k: int = 30) -> None:
    """For each sample query, find the rank of the movie we expect. Lower is better."""
    samples = json.loads(SAMPLES.read_text())
    ranks = []
    for s in samples:
        results = search(s["query"], top_k=k)
        titles = [(m["title"].lower(), m["year"]) for m in results]
        target = (s["expect"]["title"].lower(), s["expect"]["year"])
        rank = titles.index(target) + 1 if target in titles else None
        ranks.append(rank)
        top3 = ", ".join(t for t, _ in titles[:3])
        print(f"{str(rank or '-'):>3}  {s['expect']['title']:<28} | {s['query'][:60]:<60} | top3: {top3}")
    found = [r for r in ranks if r]
    print(f"\nIn top {k}: {len(found)}/{len(ranks)}   in top 5: {sum(r <= 5 for r in found)}   "
          f"in top 10: {sum(r <= 10 for r in found)}   "
          f"mean reciprocal rank: {sum(1 / r for r in found) / len(ranks):.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Search the movie index from the command line.")
    p.add_argument("query", nargs="?")
    p.add_argument("-k", type=int, default=30, help="number of results")
    p.add_argument("--eval", action="store_true", help="run sample queries and score them")
    args = p.parse_args()

    if args.eval:
        evaluate(args.k)
    elif args.query:
        show(args.query, args.k)
    else:
        while (q := input("\nDescribe a movie (empty to quit): ").strip()):
            show(q, args.k)


if __name__ == "__main__":
    main()
