"""
Try a search from the command line.

Usage:
    python -m assistant.search "What is FRAUD_REVIEW_THRESHOLD_CENTS?"
    python -m assistant.search "How are refunds calculated?" --strategy hybrid -k 5
    python -m assistant.search "How are refunds calculated?" --strategy all
"""
import argparse
import sys

from assistant.search import IndexNotFoundError, retrieve


def show(question: str, strategy: str, k: int) -> None:
    print(f"== {strategy}")
    for rank, chunk in enumerate(retrieve(question, k, strategy), 1):
        extra = ""
        if strategy == "hybrid":
            extra = f"  (vector #{chunk['vector_rank'] or '-'}, bm25 #{chunk['bm25_rank'] or '-'})"
        print(f"{rank}. {chunk['score']:.4f}  {chunk['name']:<28} "
              f"L{chunk['start_line']}-{chunk['end_line']}  {chunk['path']}{extra}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--strategy", choices=["vector", "bm25", "hybrid", "all"], default="vector")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    strategies = ["vector", "bm25", "hybrid"] if args.strategy == "all" else [args.strategy]
    try:
        for strategy in strategies:
            show(args.question, strategy, args.k)
    except IndexNotFoundError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
