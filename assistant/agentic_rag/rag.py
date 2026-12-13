"""
Agentic RAG: instead of one fixed search, the model searches with tools in a
loop (assistant/agent) and decides what to look up next from what it read.

Returns the same dict shape as the pipeline in rag.py, so the evals compare
the two directly. The agent's tools are in tools.py.
"""
import time

from pydantic import ValidationError

from agent_core.agent import AgentConfig, run_agent
from assistant.agentic_rag.tools import build_tools
from assistant.config import Answer, RagConfig


def answer_agentic(question: str, config: RagConfig) -> dict:
    """Answer with the agent loop; same result shape as rag.answer_question."""
    start = time.perf_counter()
    seen: dict[str, dict] = {}   # chunks the agent's searches returned
    submitted: dict = {}         # filled by the submit_answer tool

    agent = AgentConfig(
        version=config.version,
        llm=config.llm,
        max_tokens=config.max_tokens,
        max_turns=config.max_turns,
        system_prompt=config.system_prompt,
        tools=build_tools(config, seen, submitted),
    )
    text = run_agent(f"<question>{question}</question>", agent)

    output = None
    if submitted:
        try:
            output = Answer.model_validate(submitted).model_dump()
        except ValidationError:
            output = None  # recorded as an incomplete answer, like a cut-off reply

    return {
        "question": question,
        "config_version": config.version,
        "retrieved": [
            {"path": c["path"], "name": c["name"], "score": round(c["score"], 4)} for c in seen.values()
        ],
        "output": output,  # {"answer", "answerable", "citations"}, or None
        "stop_reason": "submitted" if submitted else "no_answer",
        # Token counts and per-call cost are recorded in the Langfuse trace by ClaudeClient.chat.
        "input_tokens": None,
        "output_tokens": None,
        "latency_s": round(time.perf_counter() - start, 2),
        "final_text": text,
    }
