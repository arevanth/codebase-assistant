"""
The agentic RAG agent's tools: search_code and read_lines.

Each tool pairs a definition (what the model sees) with a function (what our
code runs). The final answer isn't a tool: run_agent returns it as an Answer
(AgentConfig.output_format).
"""
from agent_core.agent import Tool
from assistant.config import RagConfig
from assistant.search import retrieve
from assistant.search.vector import get_collection
from assistant.settings import PROJECT_ROOT

MAX_READ_LINES = 120  # read_lines returns at most this many lines per call


def _indexed_paths() -> set[str]:
    """The files read_lines may open: only those in the index, never e.g. .env."""
    return {m["path"] for m in get_collection().get(include=["metadatas"])["metadatas"]}


def _format_chunks(chunks: list[dict]) -> str:
    if not chunks:
        return "No matching code found."
    return "\n\n".join(
        f'<chunk path="{c["path"]}" name="{c["name"]}">\n{c["prompt_text"]}\n</chunk>' for c in chunks
    )


def build_tools(config: RagConfig, seen: dict[str, dict]) -> tuple[Tool, ...]:
    """The agent's tools for one question. Every chunk a search returns is recorded in
    `seen` (by id), so the result can report what the agent retrieved."""

    def search_code(query: str) -> str:
        chunks = retrieve(query, k=config.top_k, strategy=config.retrieval)
        for c in chunks:
            seen.setdefault(f"{c['path']}::{c['name']}", c)
        return _format_chunks(chunks)

    allowed_paths = _indexed_paths()

    def read_lines(path: str, start_line: int, end_line: int) -> str:
        if path not in allowed_paths:
            raise ValueError(f"{path} is not an indexed file; use a path from search_code results")
        lines = (PROJECT_ROOT / path).read_text().splitlines()
        start = max(start_line, 1)
        end = min(end_line, len(lines), start + MAX_READ_LINES - 1)
        body = "\n".join(f"{n:>4} | {lines[n - 1]}" for n in range(start, end + 1))
        return f"# File: {path} (lines {start}-{end} of {len(lines)})\n{body}"

    return (
        Tool(
            definition={
                "name": "search_code",
                "description": "Search the codebase. Returns the most relevant chunks (functions, classes, "
                               "module-level code) with line numbers. Use specific names when you know them.",
                "input_schema": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "What to look for"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
            function=search_code,
        ),
        Tool(
            definition={
                "name": "read_lines",
                "description": f"Read lines of an indexed file (at most {MAX_READ_LINES} per call). "
                               "Use a path exactly as shown in search_code results.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
            function=read_lines,
        ),
    )
