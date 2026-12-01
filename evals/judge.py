"""
LLM judge for the answer eval.

For each answer, the judge checks every key fact from the answer key
(present or not), notes any contradictions, and gives a verdict:
correct / partial / incorrect. The judge sees only the answer text, the
same thing a user reads.

Used by evals/langfuse_eval.py.
"""
import functools
import json

import anthropic

# A different, stronger model than the one being graded, to reduce self-preference bias.
JUDGE_MODEL = "claude-opus-5-5"

JUDGE_SYSTEM_PROMPT = """You grade answers from a codebase Q&A assistant against an answer key.
Be strict and literal. A key fact counts as present only if the answer clearly states it;
paraphrasing is fine, but hedging ("it might", "it depends") or omitting it is not.
Judge only what the answer says. Don't reward length or style."""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "present": {"type": "boolean"},
                },
                "required": ["fact", "present"],
                "additionalProperties": False,
            },
        },
        "contradictions": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
        "reason": {"type": "string"},
    },
    "required": ["facts", "contradictions", "verdict", "reason"],
    "additionalProperties": False,
}


def judge_prompt(case: dict, answer: str) -> str:
    if case["type"] == "trap":
        task = (
            "This question cannot be answered from the code. The answer is correct only if it\n"
            "says the information isn't in the code and doesn't invent one. It is partial if it\n"
            "refuses but says something that contradicts the expected answer. Return an empty\n"
            "facts list."
        )
        facts = ""
    else:
        task = (
            "For each key fact, decide whether the answer states it. Verdict: correct if all\n"
            "key facts are present and nothing contradicts the expected answer; partial if\n"
            "some are present; incorrect if none are, or if the answer contradicts the key."
        )
        facts = "\n".join(f"- {f}" for f in case["key_facts"])
        facts = f"<key_facts>\n{facts}\n</key_facts>\n"

    return (
        f"<question>{case['question']}</question>\n"
        f"<expected_answer>{case['expected_answer']}</expected_answer>\n"
        f"{facts}"
        f"<answer_to_grade>{answer}</answer_to_grade>\n\n"
        f"{task}"
    )


@functools.cache
def get_client() -> anthropic.Anthropic:
    """One shared, thread-safe client for all judge calls, created on first use."""
    return anthropic.Anthropic()


def judge(case: dict, answer: str) -> dict:
    response = get_client().messages.create(
        model=JUDGE_MODEL,
        max_tokens=1024,
        system=JUDGE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": judge_prompt(case, answer)}],
        output_config={"format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
    )
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)
