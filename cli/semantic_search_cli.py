#!/usr/bin/env python3

import argparse

from lib.semantic_search import verify_model, embed_text, \
    verify_embeddings, embed_query_text, SemanticSearch, ChunkedSemanticSearch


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

    chunk_parser = subparsers.add_parser("chunk", help="Chunk the documents")
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, default=200, help="Chunk size")
    chunk_parser.add_argument("--overlap", type=int, default=50, help="Overlap size")

    embed_chunks = subparsers.add_parser("embed_chunks", help="Embed the chunks")

    search_chunked = subparsers.add_parser("search_chunked", help="Search the chunked embeddings")
    search_chunked.add_argument("query", type=str, help="Query text to search")
    search_chunked.add_argument("--limit", type=int, default=5, help="Number of results to return")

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

        case "chunk":
            words = args.text.split(" ")
            chunks = []
            for i in range(0, len(words), args.chunk_size):
                if i > args.overlap:
                    chunks.append(" ".join(words[i-args.overlap:i+args.chunk_size]))
                else:
                    chunks.append(" ".join(words[i:i+args.chunk_size]))
            for chunk in chunks:
                print(chunk)
                print("-" * 100)

        case "embed_chunks":
            chunked_semantic_search = ChunkedSemanticSearch()
            chunked_semantic_search.build()
            print(f"Generated {len(chunked_semantic_search.chunk_embeddings)} chunked embeddings")
        
        case "search_chunked":
            chunked_semantic_search = ChunkedSemanticSearch()
            chunked_semantic_search.build()
            results = chunked_semantic_search.search_chunks(args.query, args.limit)
            for result in results:
                print("-" * 100)
                print(f"Document: {result['id']}, Chunk Index: {result['chunk_index']}, Similarity: {result['score']}")
                print(f"Content: {result['document']}")
                print("=" * 10)
                print(f"Chunk: {result['chunk']}")
            print("-" * 100)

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