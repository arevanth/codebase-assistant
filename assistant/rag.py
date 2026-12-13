"""
Answer a question about the codebase, using a RagConfig:
  mode="pipeline": retrieve once, then answer once (this module).
  mode="agentic":  the model searches with tools in a loop (rag.py).

The CLI and the evals both call answer_question() with a RagConfig, so the
evals test exactly what the CLI runs.

Usage (after running index.py):
    python -m assistant.rag "How does the payment retry logic work?"
    python -m assistant.rag "Is there a bug if pay() is retried?" --config rag-v3-agentic
"""
if __name__ == "__main__":
    # CLI only: load .env before the imports below, because agent_core.tracing checks the
    # LANGFUSE_* keys when it's first imported. Production sets real env vars.
    from dotenv import load_dotenv

    load_dotenv()

import time  # noqa: E402

from assistant.agentic_rag.rag import answer_agentic  # noqa: E402
from assistant.config import DEFAULT_CONFIG, Answer, RagConfig  # noqa: E402
from assistant.search import retrieve  # noqa: E402


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Put each retrieved chunk in its own tag, then the question last."""
    blocks = [
        f'<chunk path="{c["path"]}" name="{c["name"]}">\n{c["prompt_text"]}\n</chunk>'
        for c in chunks
    ]
    context = "\n\n".join(blocks)
    return f"<context>\n{context}\n</context>\n\n<question>{question}</question>"


def answer_question(question: str, config: RagConfig = DEFAULT_CONFIG) -> dict:
    """Answer the question with the given config; return everything as a dict."""
    if config.mode == "agentic":
        return answer_agentic(question, config)

    start = time.perf_counter()

    # 1. Retrieve
    chunks = retrieve(question, k=config.top_k, strategy=config.retrieval)

    # 2. Generate (structured output). output is None if the reply was cut off or refused.
    parsed = config.llm.parse(
        prompt=build_prompt(question, chunks),
        output_format=Answer,
        max_tokens=config.max_tokens,
        system_prompt=config.system_prompt,
    )

    return {
        "question": question,
        "config_version": config.version,
        "retrieved": [
            {"path": c["path"], "name": c["name"], "score": round(c["score"], 4)}
            for c in chunks
        ],
        "output": parsed.output.model_dump() if parsed.output else None,  # {"answer", "answerable", "citations"}
        "stop_reason": parsed.stop_reason,
        "input_tokens": parsed.input_tokens,
        "output_tokens": parsed.output_tokens,
        "latency_s": round(time.perf_counter() - start, 2),
    }


def main() -> None:
    import argparse
    import sys

    from agent_core.llm import LLMError
    from assistant.config import CONFIGS
    from assistant.search import IndexNotFoundError

    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--config", choices=sorted(CONFIGS), default=DEFAULT_CONFIG.version)
    args = parser.parse_args()

    try:
        result = answer_question(args.question, CONFIGS[args.config])
    except (IndexNotFoundError, LLMError) as error:
        sys.exit(str(error))

    print("Retrieved:")
    for rank, c in enumerate(result["retrieved"], 1):
        print(f"  {rank}. {c['score']:.4f}  {c['name']}  ({c['path']})")
    print()

    output = result["output"]
    if output is None:
        print(f"[No complete answer: stop_reason={result['stop_reason']}]")
    else:
        if not output["answerable"]:
            print("[Not answerable from the retrieved code]")
        print(output["answer"])
        for c in output["citations"]:
            print(f"  - {c['file']} L{c['start_line']}-{c['end_line']}")

    turns = f" | {result['turns']} turns" if "turns" in result else ""
    print(f"\n--- tokens: {result['input_tokens']} in / {result['output_tokens']} out"
          f" | {result['latency_s']}s{turns} ---")


if __name__ == "__main__":
    main()
