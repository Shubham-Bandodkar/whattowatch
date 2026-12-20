"""Phase 4 CLI: the full pipeline (query rewrite + search + title match + LLM picks).

    python -m scripts.recommend "five friends at a cabin, slasher vibe"
    python -m scripts.recommend "less gore, more mystery" --previous "five friends at a cabin, slasher vibe"
"""
import argparse

from app.recommender import recommend


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--previous", help="earlier query, for follow-ups")
    args = p.parse_args()

    result = recommend(args.query, args.previous)
    d = result["debug"]
    print(f"Searched for: {d['search_text']}")
    if d["filters"]:
        print(f"Filters: {d['filters']}")
    if d["suggested_titles"] or d["title_matches"]:
        print(f"LLM suggested: {d['suggested_titles']}  ->  added from database: {d['title_matches']}")
    if not result["llm_used"]:
        print(f"(LLM not used: {result['error']}; showing top search results)")
    print(f"Time: {d['seconds']}")
    print()
    for i, m in enumerate(result["movies"], 1):
        kind = f"TV, {m['seasons'] or '?'} seasons" if m["media_type"] == "tv" else f"{m['runtime'] or '?'} min"
        print(f"{i}. {m['title']} ({m['year']})  ★{m['rating']:.1f}  {kind}")
        if m["reason"]:
            print(f"   {m['reason']}")


if __name__ == "__main__":
    main()
