"""
Stage 2, step 5: measure retrieval quality with recall@k and hit rate@k.

For each question, the dataset lists the chunks that must be retrieved for
the question to be answerable, as "<file path suffix>::<chunk name>".

Usage (after indexing):
    python -m evals.retrieval_eval                      # vector, k from DEFAULT_CONFIG.top_k
    python -m evals.retrieval_eval -k 3                 # try other k values
    python -m evals.retrieval_eval --strategy hybrid    # vector | bm25 | hybrid
    python -m evals.retrieval_eval --strategy all       # compare all three
"""
import argparse
import json
from pathlib import Path

from assistant.rag_config import DEFAULT_CONFIG
from assistant.search import retrieve

DATASET = Path(__file__).parent / "retrieval_questions.json"


def matches(chunk: dict, expected: str) -> bool:
    """'orders/service.py::OrderService.pay' matches a chunk at any path prefix."""
    path_suffix, name = expected.split("::")
    return chunk["path"].endswith(path_suffix) and chunk["name"] == name


def evaluate(k: int, strategy: str) -> tuple[float, float]:
    """Print per-question results and return (recall@k, hit rate@k)."""
    cases = json.loads(DATASET.read_text())
    recalls, hits = [], []
    print(f"== {strategy}")

    for case in cases:
        results = retrieve(case["question"], k=k, strategy=strategy)

        found, missing = [], []
        for exp in case["expected"]:
            rank = next((i for i, c in enumerate(results, 1) if matches(c, exp)), None)
            if rank:
                found.append(f"{exp.split('::')[1]}@{rank}")
            else:
                missing.append(exp.split("::")[1])

        recall = len(found) / len(case["expected"])
        recalls.append(recall)
        hits.append(len(found) > 0)

        status = "PASS" if recall == 1 else ("PART" if found else "MISS")
        line = f"{status}  {recall:.2f}  {case['id']:<18} found: {', '.join(found) or '-'}"
        if missing:
            line += f"   missing: {', '.join(missing)}"
        print(line)

    n = len(cases)
    recall, hit_rate = sum(recalls) / n, sum(hits) / n
    print(f"\nrecall@{k}:   {recall:.2f}")
    print(f"hit rate@{k}: {hit_rate:.2f}   ({n} questions)\n")
    return recall, hit_rate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=int, default=DEFAULT_CONFIG.top_k)
    parser.add_argument("--strategy", choices=["vector", "bm25", "hybrid", "all"], default="vector")
    args = parser.parse_args()

    strategies = ["vector", "bm25", "hybrid"] if args.strategy == "all" else [args.strategy]
    summary = {strategy: evaluate(args.k, strategy) for strategy in strategies}

    if len(summary) > 1:
        print(f"{'strategy':<8}  recall@{args.k}  hit rate@{args.k}")
        for strategy, (recall, hit_rate) in summary.items():
            print(f"{strategy:<8}  {recall:>8.2f}  {hit_rate:>10.2f}")


if __name__ == "__main__":
    main()