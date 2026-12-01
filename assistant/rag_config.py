"""
One versioned definition of the RAG system. Production (the CLI) and evals
both run a RagConfig, so what you test is exactly what you ship.

To try a change (new prompt, different top_k), create a new config with a new
version instead of editing an existing one, then compare the two in evals.
"""
from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class RagConfig:
    version: str
    model: str
    max_tokens: int
    system_prompt: str
    answer_schema: dict = field(hash=False)
    top_k: int
    # Recorded for traceability only: retrieval still uses Chroma's default
    # model, set when the index was built. Changing this field changes nothing yet.
    embedding_model: str


DEFAULT_CONFIG = RagConfig(
    version="rag-v1",
    model="claude-sonnet-5-5",
    max_tokens=1024,
    system_prompt=SYSTEM_PROMPT,
    answer_schema=ANSWER_SCHEMA,
    top_k=5,
    embedding_model="chroma-default (all-MiniLM-L6-v2)",
)
