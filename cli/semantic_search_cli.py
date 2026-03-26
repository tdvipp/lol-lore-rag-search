#!/usr/bin/env python3

import argparse

from lib.semantic_search import verify_model, embed_text, \
    verify_embeddings, embed_query_text, SemanticSearch


def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    verify_parser = subparsers.add_parser("verify", help="Verify the model")

    embed_text_parser = subparsers.add_parser("embed_text", help="Embed text")
    embed_text_parser.add_argument("text", type=str, help="Text to embed")

    verify_embeddings_parser = subparsers.add_parser("verify_embeddings", help="Verify the embeddings")

    embed_query_text_parser = subparsers.add_parser("embed_query", help="Embed query text")
    embed_query_text_parser.add_argument("query", type=str, help="Query text to embed")

    search_parser = subparsers.add_parser("search", help="Search the database")
    search_parser.add_argument("query", type=str, help="Query text to search")
    search_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")

    build_parser = subparsers.add_parser("build", help="Build the embeddings")

    args = parser.parse_args()

    match args.command:
        case "search":
            semantic_search = SemanticSearch()
            semantic_search.load()
            results = semantic_search.search(args.query, args.limit)
            for result in results:
                print(f"Document: {result['id']}, Similarity: {result['similarity']}, Content: {result['content'][:100]}...")
                print("-" * 100)

        case "build":
            semantic_search = SemanticSearch()
            semantic_search.build()
            semantic_search.save()
            print("Embeddings built and saved")

        case "verify":
            verify_model()

        case "embed_text":
            embed_text(args.text)

        case "verify_embeddings":
            verify_embeddings()

        case "embed_query":
            embed_query_text(args.query)

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()