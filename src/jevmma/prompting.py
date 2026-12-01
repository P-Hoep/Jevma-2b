"""Canonical System 1 decision prompt formatting shared across training and inference."""

from __future__ import annotations

from typing import Sequence

PROMPT_FORMAT_VERSION = "v1"

KEY_STYLES = {
    "alpha": [chr(ord("A") + i) for i in range(10)],
    "numeric": [str(i + 1) for i in range(10)],
    "index": [str(i) for i in range(10)],
}


def format_decision_prompt(
    context: str,
    choices: Sequence[str],
    question: str | None = None,
    key_style: str = "alpha",
    use_gemma_turns: bool = True,
) -> str:
    """Format a structured decision task into a deterministic System 1 prompt.

    Args:
        context: Scenario, state, or passage describing the decision context.
        choices: Sequence of 2 to 10 candidate options.
        question: Optional explicit question or evaluation instruction.
        key_style: Option prefix style ("alpha" -> A/B/C, "numeric" -> 1/2/3, "index" -> 0/1/2).
        use_gemma_turns: Wrap prompt in Gemma chat turn delimiters.
    """
    if not (2 <= len(choices) <= 10):
        raise ValueError(f"Expected between 2 and 10 choices, got {len(choices)}")
    if key_style not in KEY_STYLES:
        raise ValueError(f"Unknown key_style '{key_style}'. Expected one of {list(KEY_STYLES)}")

    keys = KEY_STYLES[key_style]
    lines = ["Evaluate the context and assign calibrated decision probabilities to each option."]
    context_clean = (context or "").strip()
    if context_clean:
        lines.append(f"\nContext:\n{context_clean}")
    if question and question.strip():
        lines.append(f"\nQuestion:\n{question.strip()}")

    lines.append("\nOptions:")
    for key, choice in zip(keys, choices):
        lines.append(f"  [{key}] {str(choice).strip()}")

    lines.append("\nDecision:")
    body = "\n".join(lines)

    if use_gemma_turns:
        return f"<start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n"
    return body
