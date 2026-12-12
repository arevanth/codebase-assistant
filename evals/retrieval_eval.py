"""
Stage 2, step 5: measure retrieval quality with recall@k and hit rate@k.

For each question, the dataset lists the chunks that must be retrieved for
the question to be answerable, as "<file path suffix>::<chunk name>".

Usage (after indexing):
    python -m evals.retrieval_eval            # k from DEFAULT_CONFIG.top_k
    python -m evals.retrieval_eval 3          # try other k values
"""
import json
import sys
from pathlib import Path

from assistant.rag_config import DEFAULT_CONFIG
from assistant.retrieve import retrieve

DATASET = Path(__file__).parent / "retrieval_questions.json"


def matches(chunk: dict, expected: str) -> bool:
    """'orders/service.py::OrderService.pay' matches a chunk at any path prefix."""
    path_suffix, name = expected.split("::")
    return chunk["path"].endswith(path_suffix) and chunk["name"] == name


def evaluate(k: int) -> None:
    cases = json.loads(DATASET.read_text())
    recalls, hits = [], []

    for case in cases:
        results = retrieve(case["question"], k=k)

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
    print(f"\nrecall@{k}:   {sum(recalls) / n:.2f}")
    print(f"hit rate@{k}: {sum(hits) / n:.2f}   ({n} questions)")


if __name__ == "__main__":
    evaluate(int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG.top_k)