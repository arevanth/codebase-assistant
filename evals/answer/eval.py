"""
Answer eval: run a RagConfig on the answer questions as a Langfuse experiment, using the dataset
from git (local data, nothing uploaded).

Usage (from the project root):
    python -m evals.answer.eval                          # rag-v1
    python -m evals.answer.eval --config rag-v2-hybrid   # any version in CONFIGS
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

from assistant.rag import answer_question  # noqa: E402
from assistant.config import CONFIGS, DEFAULT_CONFIG, RagConfig  # noqa: E402
from evals.answer.judge import JUDGE_MODEL, JUDGE_PROVIDER, judge  # noqa: E402

VERDICT_VALUES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

DATASET = Path(__file__).with_name("questions.json")

# Stable across runs, so every config version's runs sit side by side in one
# Langfuse experiment. Each run is named after the config version it tested.
EXPERIMENT_NAME = "answer-eval"


def load_items() -> list[dict]:
    """Convert our dataset into Langfuse's local item format."""
    items = []
    for case in json.loads(DATASET.read_text()):
        items.append({
            "input": case["question"],
            "expected_output": case["expected_answer"],
            "metadata": {
                "id": case["id"],
                "type": case["type"],
                "key_facts": case.get("key_facts", []),
                "expected_files": case.get("expected_files", []),
            },
        })
    return items


def make_task(config: RagConfig):
    """The system under test: the same function the CLI uses, with `config`.

    Async + to_thread so Langfuse can run items concurrently; a plain sync
    function would block its event loop and run every item one at a time.
    """
    async def task(*, item, **kwargs):
        return await asyncio.to_thread(answer_question, item["input"], config)
    return task


def trap_check(*, output, metadata, **kwargs):
    """Code check, traps only: the reply should say the code can't answer it.

    Returns [] for answerable questions so they don't count toward this score.
    """
    if metadata["type"] != "trap":
        return []
    answer = output.get("output")
    if answer is None:
        return Evaluation(name="trap_refusal", value=0, comment="incomplete reply")
    refused = answer["answerable"] is False
    return Evaluation(name="trap_refusal", value=1 if refused else 0,
                      comment=f"answerable={answer['answerable']}")


def answered_check(*, output, metadata, **kwargs):
    """Code check, answerable questions only: the reply should answer it.

    Returns [] for traps so they don't count toward this score.
    """
    if metadata["type"] != "answerable":
        return []
    answer = output.get("output")
    if answer is None:
        return Evaluation(name="answer_rate", value=0, comment="incomplete reply")
    answered = answer["answerable"] is True
    return Evaluation(name="answer_rate", value=1 if answered else 0,
                      comment=f"answerable={answer['answerable']}")


def retrieval_check(*, output, metadata, **kwargs):
    """Code check, answerable questions only: fraction of the files the answer
    needs that appear among the retrieved chunks.

    File-level, so coarser than evals/retrieval/eval.py's chunk-level check. Low
    retrieval with a bad answer points at retrieval, not generation.
    Scored even when the reply was cut off, since retrieval happened first.
    """
    expected_files = metadata["expected_files"]
    if metadata["type"] != "answerable" or not expected_files:
        return []
    retrieved = [c["path"] for c in output["retrieved"]]
    missing = [f for f in expected_files if not any(path.endswith(f) for path in retrieved)]
    recall = 1 - len(missing) / len(expected_files)
    return Evaluation(name="retrieval_recall", value=recall,
                      comment=f"missing: {', '.join(missing)}" if missing else "all expected files retrieved")


def citation_check(*, output, metadata, **kwargs):
    """Code check, answerable questions only: fraction of the files the answer
    needs that appear among the cited files.

    The model may cite 'codebases/shopkart/orders/service.py' while the dataset
    says 'orders/service.py', so we match on the end of the path. Incomplete
    replies are skipped (answer_rate already counts them), so this averages
    over completed answers only.
    """
    expected_files = metadata["expected_files"]
    answer = output.get("output")
    if metadata["type"] != "answerable" or not expected_files or answer is None:
        return []
    cited = [c["file"] for c in answer["citations"]]
    missing = [f for f in expected_files if not any(path.endswith(f) for path in cited)]
    coverage = 1 - len(missing) / len(expected_files)
    return Evaluation(name="citation_coverage", value=coverage,
                      comment=f"missing: {', '.join(missing)}" if missing else "all expected files cited")


async def judge_check(*, input, output, expected_output, metadata, **kwargs):
    """LLM judge: grades the answer text against the answer key.

    Traps and answerable questions get separate scores (judge_trap,
    judge_answerable) so each has its own average in Langfuse.
    """
    name = "judge_trap" if metadata["type"] == "trap" else "judge_answerable"
    answer = output.get("output")
    if answer is None:
        return Evaluation(name=name, value=0.0, comment="incomplete reply")
    case = {
        "question": input,
        "expected_answer": expected_output,
        "type": metadata["type"],
        "key_facts": metadata["key_facts"],
    }
    verdict = await asyncio.to_thread(judge, case, answer["answer"])
    return Evaluation(name=name, value=VERDICT_VALUES[verdict["verdict"]],
                      comment=f"{verdict['verdict']}: {verdict['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIGS), default=DEFAULT_CONFIG.version,
                        help="RagConfig version to evaluate (see assistant/config.py)")
    config = CONFIGS[parser.parse_args().config]

    langfuse = get_client()  # reads LANGFUSE_* keys from the environment
    result = langfuse.run_experiment(
        name=EXPERIMENT_NAME,
        run_name=f"{config.version} {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
        metadata={**config.as_metadata(), "judge_provider": JUDGE_PROVIDER, "judge_model": JUDGE_MODEL},
        data=load_items(),
        task=make_task(config),
        evaluators=[trap_check, answered_check, retrieval_check, citation_check, judge_check],
        max_concurrency=5,  # stay well under API rate limits
    )
    print(result.format())
    langfuse.flush()  # make sure everything is sent before the script exits


if __name__ == "__main__":
    main()
