"""
Stage 1: Ask questions about a single source file using the raw Anthropic API.

Setup:
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...

Usage:
    python ask.py path/to/file.py "What does this module do?"

After the first answer, keep typing follow-up questions. Each question and
the model's reply are appended to the conversation, so the model remembers
earlier turns. Type 'exit' / 'quit' or press Ctrl-D (or Enter on a blank
line) to stop.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads .env from the current folder

MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 1024
# Set ANSWER_IN_JSON_SCHEMA=true in .env to get replies as JSON matching
# answer_schema.json; anything else keeps the normal prose replies.
ANSWER_IN_JSON_SCHEMA = os.getenv("ANSWER_IN_JSON_SCHEMA", "false").strip().lower() in {"1", "true", "yes"}
SCHEMA_PATH = Path(__file__).with_name("answer_schema.json")

# Retry settings for model calls: wait BASE_DELAY, then 2x, 4x, ... (capped
# at MAX_DELAY, plus a little random jitter) between attempts.
MAX_ATTEMPTS = 5
BASE_DELAY = 1.0  # seconds
MAX_DELAY = 30.0  # seconds

SYSTEM_PROMPT = """You are a senior engineer helping a teammate understand code.
Answer using only the code provided. Cite line numbers like (L42).
If the answer isn't in the code, say so instead of guessing."""


def number_lines(source: str) -> str:
    # Line numbers let the model cite exact locations.
    return "\n".join(f"{i:>4} | {line}" for i, line in enumerate(source.splitlines(), 1))


def is_retryable(error: Exception) -> bool:
    """Rate limits, overload/server errors and network problems are worth retrying."""
    if isinstance(error, anthropic.APIConnectionError):  # includes timeouts
        return True
    if isinstance(error, anthropic.RateLimitError):
        return True
    if isinstance(error, anthropic.APIStatusError):
        return error.status_code >= 500  # 500, 529 overloaded, ...
    return False


def backoff_delay(attempt: int, error: Exception) -> float:
    """Exponential backoff with jitter; honors the server's retry-after if given."""
    delay = min(BASE_DELAY * (2 ** (attempt - 1)), MAX_DELAY)
    response = getattr(error, "response", None)
    if response is not None:
        try:
            delay = max(delay, float(response.headers.get("retry-after", 0)))
        except ValueError:
            pass
    return delay + random.uniform(0, 0.5)


def stream_reply(client: anthropic.Anthropic, messages: list[dict], extra: dict):
    """Stream one reply to stdout, retrying with exponential backoff on transient errors."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with client.messages.stream(
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    # Caches the conversation up to the last message (file included),
                    # so follow-up questions reuse it cheaply.
                    cache_control={"type": "ephemeral"},
                    system=SYSTEM_PROMPT,
                    messages=messages,
                    **extra,
            ) as stream:
                for text in stream.text_stream:
                    print(text, end="", flush=True)
                return stream.get_final_message()
        except anthropic.APIError as error:
            if not is_retryable(error) or attempt == MAX_ATTEMPTS:
                raise
            delay = backoff_delay(attempt, error)
            print(
                f"\n[{type(error).__name__}: attempt {attempt}/{MAX_ATTEMPTS} failed, "
                f"retrying in {delay:.1f}s]\n",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    return None


def ask(client: anthropic.Anthropic, messages: list[dict]) -> None:
    """Stream a reply to `messages` and append it to the history."""
    extra = {}
    if ANSWER_IN_JSON_SCHEMA:
        schema = json.loads(SCHEMA_PATH.read_text())
        extra["output_config"] = {"format": {"type": "json_schema", "schema": schema}}

    final = stream_reply(client, messages, extra)

    # Append the model's reply so the next turn sees it.
    messages.append({"role": "assistant", "content": final.content})

    usage = final.usage
    # input_tokens counts only uncached input; cached input is reported separately.
    cache_write = usage.cache_creation_input_tokens or 0
    cache_read = usage.cache_read_input_tokens or 0
    print(
        f"\n\n--- tokens: {usage.input_tokens} in / {usage.output_tokens} out"
        f" | cache: {cache_write} written / {cache_read} read ---"
    )
    if final.stop_reason != "end_turn":
        print(f"--- stop_reason: {final.stop_reason} ---")


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit('usage: python ask.py <file> "<question>"')

    path, question = Path(sys.argv[1]), sys.argv[2]
    code = number_lines(path.read_text())

    user_message = [
        # Fixed cache marker right after the file: caches system prompt + file only,
        # without the question. Within a single session it adds nothing (the
        # top-level cache_control in stream_reply() already caches the whole
        # conversation each turn). It's here for re-runs: running ask.py again on
        # the same file with a different question within ~5 min reads the file
        # from cache instead of paying to write it again.
        {"type": "text", "text": f"<file path=\"{path}\">\n{code}\n</file>\n", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": f"\n<question>{question}</question>"},
    ]

    # max_retries=0: retries are handled by stream_reply(), so the SDK's own
    # built-in retries are turned off to avoid retrying twice.
    client = anthropic.Anthropic(max_retries=0)  # reads ANTHROPIC_API_KEY from env

    # The file is sent once in the first turn; follow-ups reuse the history.
    messages: list[dict] = [{"role": "user", "content": user_message}]
    ask(client, messages)

    while True:
        try:
            follow_up = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not follow_up or follow_up.lower() in {"exit", "quit"}:
            break

        messages.append({"role": "user", "content": follow_up})
        print()
        ask(client, messages)


if __name__ == "__main__":
    main()
