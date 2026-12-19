"""Phase 4 CLI: retrieval + LLM rerank, end to end.

    python -m scripts.recommend "five friends at a cabin, slasher vibe"
    python -m scripts.recommend "less gore, more mystery" --previous "five friends at a cabin, slasher vibe"
"""
import argparse

from app.rerank import rerank
from app.retrieval import search


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--previous", help="earlier query, for follow-ups")
    args = p.parse_args()

    query_for_search = f"{args.previous}. {args.query}" if args.previous else args.query
    result = rerank(args.query, search(query_for_search, top_k=30), args.previous)
    if not result["llm_used"]:
        print(f"(LLM not used: {result['error']}; showing top retrieval results)")
    for i, m in enumerate(result["movies"], 1):
        print(f"{i}. {m['title']} ({m['year']})  ★{m['rating']:.1f}  {m['runtime'] or '?'} min")
        if m["reason"]:
            print(f"   {m['reason']}")


if __name__ == "__main__":
    main()
