"""
Retrieval eval: does search return the chunks each question needs?
Free: no LLM calls.

For each question, questions.json lists the chunks that must be retrieved for
the question to be answerable, as "<file path suffix>::<chunk name>". Each
question gets two scores:
    recall  fraction of its expected chunks in the top k
    hit     1 if at least one of them is in the top k
Their averages over all questions are recall@k and hit rate@k.

Runs as a Langfuse experiment, so results are saved and comparable across
runs; the dataset is read from git (local data, nothing uploaded).

Usage (from the project root, after indexing):
    python -m evals.retrieval.eval                                # vector, k from DEFAULT_CONFIG.top_k
    python -m evals.retrieval.eval --strategy hybrid_rerank -k 3
    python -m evals.retrieval.eval --strategy all                 # one run per strategy, plus a summary table
"""
# Load .env first: agent_core.tracing checks the LANGFUSE_* keys when it's first
# imported, and turns tracing (and with it the experiment upload) off if they're missing.
from dotenv import load_dotenv

load_dotenv()

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

from langfuse import Evaluation, get_client  # noqa: E402

from assistant.config import DEFAULT_CONFIG  # noqa: E402
from assistant.search import STRATEGIES, retrieve  # noqa: E402
from assistant.search import hybrid, rerank  # noqa: E402

DATASET = Path(__file__).parent / "questions.json"

# Stable across runs, so every strategy's runs sit side by side in one experiment.
EXPERIMENT_NAME = "retrieval-eval"


def load_items() -> list[dict]:
    """Convert our dataset into Langfuse's local item format."""
    return [
        {"input": case["question"], "expected_output": case["expected"], "metadata": {"id": case["id"]}}
        for case in json.loads(DATASET.read_text())
    ]


def make_task(strategy: str, k: int):
    """The system under test: retrieve() with this strategy and k.

    Returns only the fields the evaluators and the Langfuse UI need, not the code.
    """
    async def task(*, item, **kwargs):
        chunks = await asyncio.to_thread(retrieve, item["input"], k, strategy)
        return [{"path": c["path"], "name": c["name"], "score": round(c["score"], 4)} for c in chunks]
    return task


def matches(chunk: dict, expected: str) -> bool:
    """'orders/service.py::OrderService.pay' matches a chunk at any path prefix."""
    path_suffix, name = expected.split("::")
    return chunk["path"].endswith(path_suffix) and chunk["name"] == name


def _ranks(output: list[dict], expected: list[str]) -> dict[str, int | None]:
    """Each expected chunk's rank in the results (1-based), or None if missing."""
    return {
        exp: next((rank for rank, chunk in enumerate(output, 1) if matches(chunk, exp)), None)
        for exp in expected
    }


def _describe(ranks: dict[str, int | None]) -> str:
    return ", ".join(f"{exp.split('::')[1]}@{rank or '-'}" for exp, rank in ranks.items())


def recall_check(*, output, expected_output, **kwargs):
    """Fraction of the expected chunks that were retrieved."""
    ranks = _ranks(output, expected_output)
    found = sum(rank is not None for rank in ranks.values())
    return Evaluation(name="recall", value=found / len(ranks), comment=_describe(ranks))


def hit_check(*, output, expected_output, **kwargs):
    """1 if at least one expected chunk was retrieved, else 0."""
    ranks = _ranks(output, expected_output)
    hit = any(rank is not None for rank in ranks.values())
    return Evaluation(name="hit", value=1 if hit else 0, comment=_describe(ranks))


def run_metadata(strategy: str, k: int) -> dict[str, str]:
    """What this run tested, so runs can be told apart in Langfuse."""
    metadata = {"strategy": strategy, "k": str(k), "embedding_model": DEFAULT_CONFIG.embedding_model}
    if strategy == "hybrid" or strategy == "hybrid_rerank":
        metadata["rrf_k"] = str(hybrid.RRF_K)
        metadata["hybrid_candidates"] = str(hybrid.CANDIDATES)
    if strategy == "hybrid_rerank":
        metadata["rerank_model"] = rerank.MODEL
        metadata["rerank_candidates"] = str(rerank.CANDIDATES)
    return metadata


def averages(result) -> dict[str, float]:
    """Each score's average over the run's items, e.g. {"recall": 0.85, "hit": 1.0}."""
    values: dict[str, list[float]] = {}
    for item in result.item_results:
        for evaluation in item.evaluations:
            values.setdefault(evaluation.name, []).append(evaluation.value)
    return {name: sum(v) / len(v) for name, v in values.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=int, default=DEFAULT_CONFIG.top_k)
    parser.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="vector")
    args = parser.parse_args()

    strategies = STRATEGIES if args.strategy == "all" else [args.strategy]
    langfuse = get_client()  # reads LANGFUSE_* keys from the environment
    summary = {}
    for strategy in strategies:
        result = langfuse.run_experiment(
            name=EXPERIMENT_NAME,
            run_name=f"{strategy} k={args.k} {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
            metadata=run_metadata(strategy, args.k),
            data=load_items(),
            task=make_task(strategy, args.k),
            evaluators=[recall_check, hit_check],
            max_concurrency=5,
        )
        print(result.format())
        summary[strategy] = averages(result)
    langfuse.flush()  # make sure everything is sent before the script exits

    print(f"\n{'strategy':<13}  recall@{args.k}  hit rate@{args.k}")
    for strategy, scores in summary.items():
        print(f"{strategy:<13}  {scores['recall']:>8.2f}  {scores['hit']:>10.2f}")


if __name__ == "__main__":
    main()
