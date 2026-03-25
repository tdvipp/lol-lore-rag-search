#!/usr/bin/env python3

import argparse
from pathlib import Path
import json
import string
from nltk.stem import PorterStemmer


DATA_PATH = Path("data")
BIO_DATA_PATH = DATA_PATH / "templated_bios.jsonl"
STORIES_DATA_PATH = DATA_PATH / "templated_stories.jsonl"
STOPWORDS_PATH = DATA_PATH / "stopwords.txt"

def _load_stopwords(path: Path) -> set[str]:
    stopwords = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stopwords.add(line.strip())
    return stopwords

def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def main() -> None:
    bios = _load_jsonl(BIO_DATA_PATH)
    stories = _load_jsonl(STORIES_DATA_PATH)
    stopwords = _load_stopwords(STOPWORDS_PATH)
    stemmer = PorterStemmer()

    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search lore using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()
    punctuation_trans = str.maketrans("", "", string.punctuation)

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            preprocessed_query_tokens = args.query.lower().translate(punctuation_trans).strip().split()
            query_tokens = [stemmer.stem(token) for token in preprocessed_query_tokens if token not in stopwords]
            index = 0
            for bio in bios:
                preprocessed_information_tokens = bio["information"].lower().translate(punctuation_trans).strip().split()
                information_tokens = [stemmer.stem(token) for token in preprocessed_information_tokens if token not in stopwords]
                if any(query_token in information_tokens for query_token in query_tokens):
                    print(f"{index}: bio - {bio['name']}")
                    index += 1
            for story in stories:
                preprocessed_information_tokens = story["information"].lower().translate(punctuation_trans).strip().split()
                information_tokens = [stemmer.stem(token) for token in preprocessed_information_tokens if token not in stopwords]
                if any(query_token in information_tokens for query_token in query_tokens):
                    print(f"{index}: story - {story['title']}")
                    index += 1
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()