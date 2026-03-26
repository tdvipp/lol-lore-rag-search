#!/usr/bin/env python3

import argparse
from pathlib import Path
import json
import string

from nltk.stem import PorterStemmer

from lib.keyword_search import InvertedIndex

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

    build_parser = subparsers.add_parser("build", help="Build the inverted index")

    tf_parser = subparsers.add_parser("tf", help="Calculate term frequency")
    tf_parser.add_argument("doc_id", type=str, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term")

    idf_parser = subparsers.add_parser("idf", help="Calculate inverse document frequency")
    idf_parser.add_argument("term", type=str, help="Term")

    tfidf_parser = subparsers.add_parser("tfidf", help="Calculate TF-IDF")
    tfidf_parser.add_argument("doc_id", type=str, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Term")

    bm25_tf_parser = subparsers.add_parser("bm25_tf", help="Calculate BM25 term frequency")
    bm25_tf_parser.add_argument("doc_id", type=str, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term")

    bm25_idf_parser = subparsers.add_parser("bm25_idf", help="Calculate BM25 inverse document frequency")
    bm25_idf_parser.add_argument("term", type=str, help="Term")

    bm25_parser = subparsers.add_parser("bm25_search", help="Calculate BM25 score")
    bm25_parser.add_argument("query", type=str, help="Search query")
    bm25_parser.add_argument("--limit", type=int, default=5, help="Limit the number of results")

    args = parser.parse_args()
    punctuation_trans = str.maketrans("", "", string.punctuation)

    match args.command:
        case "search":
            index = InvertedIndex()
            index.load()
            print(f"Searching for: {args.query}")
            preprocessed_query_tokens = args.query.lower().translate(punctuation_trans).strip().split()
            query_tokens = [stemmer.stem(token) for token in preprocessed_query_tokens if token not in stopwords]
            doc_ids = set()
            for query_token in query_tokens:
                doc_ids.update(index.get_documents(query_token))
            sorted_doc_ids = sorted(list(doc_ids))
            for idx, doc_id in enumerate(sorted_doc_ids):
                print(f"{idx}: {doc_id}")
            
        case "build":
            index = InvertedIndex()
            index.build()
            index.save()

        case "tf":
            index = InvertedIndex()
            index.load()
            print(f"Term frequency for {args.doc_id} and {args.term}: {index.get_tf(args.doc_id, args.term):.2f}")
        
        case "idf":
            index = InvertedIndex()
            index.load()
            print(f"Inverse document frequency for {args.term}: {index.get_idf(args.term):.2f}")

        case "tfidf":
            index = InvertedIndex()
            index.load()
            tfidf = index.get_tfidf(args.doc_id, args.term)
            print(f"TF-IDF for {args.doc_id} and {args.term}: {tfidf:.2f}")

        case "bm25_idf":
            index = InvertedIndex()
            index.load()
            print(f"BM25 inverse document frequency for {args.term}: {index.get_bm25_idf(args.term):.2f}")

        case "bm25_tf":
            index = InvertedIndex()
            index.load()
            print(f"BM25 term frequency for {args.doc_id} and {args.term}: {index.get_bm25_tf(args.doc_id, args.term):.2f}")

        case "bm25_search":
            index = InvertedIndex()
            index.load()
            docs = index.bm25_search(args.query, args.limit)
            for doc_id, doc, score in docs:
                print(f"({doc_id}) Score: {score:.2f} - {doc[:50]}...")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()