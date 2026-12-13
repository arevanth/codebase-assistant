"""
Answer a question using retrieved chunks (retrieve + generate).

The CLI and the evals both call answer_question() with a RagConfig, so the
evals test exactly what the CLI runs.

Usage (after running index.py):
    python -m assistant.rag "How does the payment retry logic work?"
"""
import sys
import time

from assistant.llm import LLMError, get_llm_client
from assistant.rag_config import DEFAULT_CONFIG, RagConfig
from assistant.search import IndexNotFoundError, retrieve


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Put each retrieved chunk in its own tag, then the question last."""
    blocks = [
        f'<chunk path="{c["path"]}" name="{c["name"]}">\n{c["prompt_text"]}\n</chunk>'
        for c in chunks
    ]
    context = "\n\n".join(blocks)
    return f"<context>\n{context}\n</context>\n\n<question>{question}</question>"


def answer_question(question: str, config: RagConfig = DEFAULT_CONFIG) -> dict:
    """Retrieve chunks, ask the configured model, and return everything as a dict."""
    start = time.perf_counter()

    # 1. Retrieve
    chunks = retrieve(question, k=config.top_k, strategy=config.retrieval)

    # 2. Generate (structured output). data is None if the reply was cut off or refused.
    response = get_llm_client(config.provider).generate_json(
        model=config.model,
        system=config.system_prompt,
        prompt=build_prompt(question, chunks),
        schema=config.answer_schema,
        max_tokens=config.max_tokens,
    )

    return {
        "question": question,
        "config_version": config.version,
        "retrieved": [
            {"path": c["path"], "name": c["name"], "score": round(c["score"], 4)}
            for c in chunks
        ],
        "output": response.data,  # {"answer", "answerable", "citations"}, or None
        "stop_reason": response.stop_reason,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "latency_s": round(time.perf_counter() - start, 2),
    }


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()  # local development only; production sets real env vars

    if len(sys.argv) != 2:
        sys.exit('usage: python -m assistant.rag "<question>"')

    try:
        result = answer_question(sys.argv[1])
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

    print(f"\n--- tokens: {result['input_tokens']} in / {result['output_tokens']} out"
          f" | {result['latency_s']}s ---")