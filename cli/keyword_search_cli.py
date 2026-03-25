#!/usr/bin/env python3

import argparse
from pathlib import Path
import json

DATA_PATH = Path("data")
BIO_DATA_PATH = DATA_PATH / "templated_bios.jsonl"
STORIES_DATA_PATH = DATA_PATH / "templated_stories.jsonl"

def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def main() -> None:
    bios = _load_jsonl(BIO_DATA_PATH)
    stories = _load_jsonl(STORIES_DATA_PATH)

    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search lore using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            query_lower = args.query.lower()
            index = 0
            for bio in bios:
                if query_lower in bio["information"].lower():
                    print(f"{index}: bio - {bio['name']}")
                    index += 1
            for story in stories:
                if query_lower in story["information"].lower():
                    print(f"{index}: story - {story['title']}")
                    index += 1
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()