import argparse

from lib.hybrid_search import HybridSearch, enhance_query, \
    individual_rerank, cross_encoder_rerank


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    weighted_search_parser = subparsers.add_parser("weighted-search", help="Weighted search")
    weighted_search_parser.add_argument("query", type=str, help="Query text to search")
    weighted_search_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")
    weighted_search_parser.add_argument("--alpha", type=float, default=0.5, help="Weight for the semantic search")

    rrf_search_parser = subparsers.add_parser("rrf-search", help="RRF search")
    rrf_search_parser.add_argument("query", type=str, help="Query text to search")
    rrf_search_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")
    rrf_search_parser.add_argument("--k", type=int, default=60, help="Number of results to return")
    rrf_search_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite", "expand"],
        help="Query enhancement method",
    )
    rrf_search_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=["individual", "cross_encoder"]
    )

    args = parser.parse_args()

    match args.command:
        case "weighted-search":
            hybrid_search = HybridSearch()
            results = hybrid_search.weighted_search(args.query, args.alpha, args.limit)
            for result in results:
                print("-" * 100)
                print(f"Doc_id: {result['id']}")
                print(f"Hybrid Score: {result['hybrid_score']}, BM25 Score: {result['bm25_score']}, Semantic Score: {result['semantic_score']}")
                print(f"Content: {result['document'][:200]}...")
            print("-" * 100)

        case "rrf-search":
            if args.enhance:
                query = enhance_query(args.query, args.enhance)
            else:
                query = args.query
            if args.rerank_method:
                limit = 5 * args.limit
            else:
                limit = args.limit
            hybrid_search = HybridSearch()
            results = hybrid_search.rrf_search(query, args.k, limit)
            if args.rerank_method == "individual":
                results = individual_rerank(results, query, args.limit)
            elif args.rerank_method == "cross_encoder":
                results = cross_encoder_rerank(results, query, args.limit)
            for id, result in results:
                print("-" * 100)
                print(f"Doc_id: {id}")
                print(f"RRF Score: {result['rrf_score']}, BM25 Rank: {result.get('bm25_rank', None)}, Semantic Rank: {result.get('semantic_rank', None)}")
                print(f"Content: {result['document'][:200]}...")
            print("-" * 100)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()