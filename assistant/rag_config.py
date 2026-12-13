"""
One versioned definition of the RAG system. Production (the CLI) and evals
both run a RagConfig, so what you test is exactly what you ship.

To try a change (new prompt, different top_k), create a new config with a new
version instead of editing an existing one, then compare the two in evals.
"""
import hashlib
import json
from dataclasses import dataclass, field, replace

from assistant.llm import Provider
from assistant.search import Strategy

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
    retrieval: Strategy = "vector"  # "vector" | "bm25" | "hybrid"; see assistant/search
    provider: Provider = "anthropic"  # which LLM client runs `model`; see assistant/llm

    def as_metadata(self) -> dict[str, str]:
        """Flat string fields for tracing tools (e.g. Langfuse run metadata).

        The prompt and schema are long, so they're recorded as short hashes.
        If either is edited without bumping `version`, the hash still changes,
        which makes the mistake visible when comparing runs.
        """
        return {
            "config_version": self.version,
            "provider": self.provider,
            "model": self.model,
            "max_tokens": str(self.max_tokens),
            "top_k": str(self.top_k),
            "retrieval": self.retrieval,
            "embedding_model": self.embedding_model,
            "system_prompt_sha": _short_hash(self.system_prompt),
            "answer_schema_sha": _short_hash(json.dumps(self.answer_schema, sort_keys=True)),
        }


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


DEFAULT_CONFIG = RagConfig(
    version="rag-v1",
    model="claude-sonnet-5-5",
    max_tokens=1024,
    system_prompt=SYSTEM_PROMPT,
    answer_schema=ANSWER_SCHEMA,
    top_k=5,
    embedding_model="chroma-default (all-MiniLM-L6-v2)",
    retrieval="vector",
)

# Same as rag-v1 except retrieval, so an eval comparison isolates the effect
# of hybrid search.
RAG_V2_HYBRID = replace(DEFAULT_CONFIG, version="rag-v2-hybrid", retrieval="hybrid")

# Every config by version, so evals can pick one by name.
CONFIGS = {config.version: config for config in (DEFAULT_CONFIG, RAG_V2_HYBRID)}
