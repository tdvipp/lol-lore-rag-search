import argparse

from lib.augmented_generation import rag

def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query
            results, answer = rag(query)
            print(f"Search Results:")
            for id, result in results:
                print("-" * 100)
                print(f"Doc_id: {id}")
                print(f"Content: {result['document'][:200]}...")
            print("-" * 100)
            print(f"RAG Response: {answer}")
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()