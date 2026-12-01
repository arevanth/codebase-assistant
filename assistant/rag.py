"""
Answer a question using retrieved chunks (retrieve + generate).

The CLI and the evals both call answer_question(), so the evals test exactly
what the CLI runs.

Usage (after running index.py):
    python -m assistant.rag "How does the payment retry logic work?"
"""
import functools
import json
import sys
import time

import anthropic

from assistant.retrieve import IndexNotFoundError, retrieve

MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 1024
TOP_K = 5

SYSTEM_PROMPT = """You are a senior engineer helping a teammate understand a codebase.
You are given excerpts (chunks) retrieved from the codebase, not complete files.
Answer using only these excerpts. Cite the file and line, like (orders/service.py L42).
If the excerpts don't contain the answer, say so and say what's missing instead of guessing,
and set answerable to false."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "answerable": {"type": "boolean"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["file", "start_line", "end_line"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answer", "answerable", "citations"],
    "additionalProperties": False,
}


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Put each retrieved chunk in its own tag, then the question last."""
    blocks = [
        f'<chunk path="{c["path"]}" name="{c["name"]}">\n{c["prompt_text"]}\n</chunk>'
        for c in chunks
    ]
    context = "\n\n".join(blocks)
    return f"<context>\n{context}\n</context>\n\n<question>{question}</question>"


@functools.cache
def get_client() -> anthropic.Anthropic:
    """One shared client per process, created on first use.

    The client holds a connection pool, so reusing it avoids a new TLS
    handshake per request. It's thread-safe, so concurrent callers can share it.
    Created lazily so importing this module doesn't need an API key.
    """
    return anthropic.Anthropic()


def answer_question(question: str) -> dict:
    """Retrieve chunks, ask Claude, and return everything as a dict."""
    start = time.perf_counter()

    # 1. Retrieve
    chunks = retrieve(question, k=TOP_K)

    # 2. Generate (structured output)
    response = get_client().messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
        output_config={"format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
    )

    # 3. Parse. A reply cut off by max_tokens isn't valid JSON.
    output = None
    if response.stop_reason != "max_tokens":
        # The first block can be a thinking block, so find the text block.
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is not None:
            output = json.loads(text)

    return {
        "question": question,
        "retrieved": [
            {"path": c["path"], "name": c["name"], "distance": round(c["distance"], 3)}
            for c in chunks
        ],
        "output": output,  # {"answer", "answerable", "citations"}, or None
        "stop_reason": response.stop_reason,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "latency_s": round(time.perf_counter() - start, 2),
    }


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()  # local development only; production sets real env vars

    if len(sys.argv) != 2:
        sys.exit('usage: python -m assistant.rag "<question>"')

    try:
        result = answer_question(sys.argv[1])
    except IndexNotFoundError as error:
        sys.exit(str(error))

    print("Retrieved:")
    for rank, c in enumerate(result["retrieved"], 1):
        print(f"  {rank}. {c['distance']:.3f}  {c['name']}  ({c['path']})")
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