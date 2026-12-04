"""Canonical System 1 decision prompt formatting shared across training and inference."""

from __future__ import annotations

from typing import Any, Sequence

PROMPT_FORMAT_VERSION = "v1"

KEY_STYLES = {
    "alpha": [chr(ord("A") + i) for i in range(10)],
    "numeric": [str(i + 1) for i in range(10)],
    "index": [str(i) for i in range(10)],
}


def option_key(idx: int, key_style: str = "alpha") -> str:
    """Return an option label for any choice index (supports unlimited choices for L25-v2)."""
    if key_style == "alpha":
        if idx < 26:
            return chr(ord("A") + idx)
        return f"O{idx + 1}"
    if key_style == "numeric":
        return str(idx + 1)
    if key_style == "index":
        return str(idx)
    raise ValueError(f"Unknown key_style '{key_style}'. Expected one of {list(KEY_STYLES)}")


def get_turn_tokens(native_gemma4: bool = False) -> tuple[str, str]:
    if native_gemma4:
        return "<|turn>user\n", "<turn|>\n<|turn>model\n"
    return "<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n"


def format_decision_prompt(
    context: str,
    choices: Sequence[str],
    question: str | None = None,
    key_style: str = "alpha",
    use_gemma_turns: bool = True,
    max_choices: int | None = 10,
) -> str:
    """Format a structured decision task into a deterministic System 1 prompt.

    Args:
        context: Scenario, state, or passage describing the decision context.
        choices: Sequence of candidate options (2..10 for v1, 2+ for v2 when max_choices=None).
        question: Optional explicit question or evaluation instruction.
        key_style: Option prefix style ("alpha" -> A/B/C, "numeric" -> 1/2/3, "index" -> 0/1/2).
        use_gemma_turns: Wrap prompt in Gemma chat turn delimiters.
        max_choices: Optional upper bound on choices (10 for v1, None for unlimited v2).
    """
    if len(choices) < 2 or (max_choices is not None and len(choices) > max_choices):
        bound = f"between 2 and {max_choices}" if max_choices is not None else "at least 2"
        raise ValueError(f"Expected {bound} choices, got {len(choices)}")
    if key_style not in KEY_STYLES:
        raise ValueError(f"Unknown key_style '{key_style}'. Expected one of {list(KEY_STYLES)}")

    lines = ["Evaluate the context and assign calibrated decision probabilities to each option."]
    context_clean = (context or "").strip()
    if context_clean:
        lines.append(f"\nContext:\n{context_clean}")
    if question and question.strip():
        lines.append(f"\nQuestion:\n{question.strip()}")

    lines.append("\nOptions:")
    for i, choice in enumerate(choices):
        lines.append(f"  [{option_key(i, key_style)}] {str(choice).strip()}")

    lines.append("\nDecision:")
    body = "\n".join(lines)

    if use_gemma_turns:
        return f"<start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n"
    return body


def encode_middle_truncated(
    tokenizer: Any,
    context: str,
    choices: Sequence[str],
    question: str | None = None,
    key_style: str = "alpha",
    max_length: int = 2048,
    pause_token_ids: Sequence[int] | None = None,
    native_gemma4: bool = False,
) -> list[int]:
    """Tokenize decision prompt while middle-truncating ONLY context if over max_length."""
    turn_start, turn_end = get_turn_tokens(native_gemma4)
    pause_ids = list(pause_token_ids or [])

    prefix_str = f"{turn_start}Evaluate the context and assign calibrated decision probabilities to each option."
    context_clean = (context or "").strip()
    if context_clean:
        prefix_str += "\n\nContext:\n"

    suffix_lines = []
    if question and question.strip():
        suffix_lines.append(f"\n\nQuestion:\n{question.strip()}")
    suffix_lines.append("\n\nOptions:")
    for i, choice in enumerate(choices):
        suffix_lines.append(f"\n  [{option_key(i, key_style)}] {str(choice).strip()}")
    suffix_lines.append("\n\nDecision:")
    suffix_str = "".join(suffix_lines) + turn_end

    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=True)
    suffix_ids = tokenizer.encode(suffix_str, add_special_tokens=False)
    context_ids = tokenizer.encode(context_clean, add_special_tokens=False) if context_clean else []

    budget = max_length - len(prefix_ids) - len(suffix_ids) - len(pause_ids)
    if budget < 0:
        avail = max(16, max_length - len(pause_ids))
        return (prefix_ids + suffix_ids)[-avail:] + pause_ids

    if len(context_ids) > budget:
        ellipsis_ids = tokenizer.encode("\n[...]\n", add_special_tokens=False)
        if budget > len(ellipsis_ids) + 16:
            keep = budget - len(ellipsis_ids)
            head_k = keep // 2
            tail_k = keep - head_k
            context_ids = context_ids[:head_k] + ellipsis_ids + context_ids[-tail_k:]
        else:
            context_ids = context_ids[:budget]

    return prefix_ids + context_ids + suffix_ids + pause_ids


def encode_with_option_spans(
    tokenizer: Any,
    context: str,
    choices: Sequence[str],
    question: str | None = None,
    key_style: str = "alpha",
    max_length: int = 2048,
    pause_token_ids: Sequence[int] | None = None,
    native_gemma4: bool = False,
) -> tuple[list[int], list[int], int]:
    """Tokenize with middle-truncated context and return (input_ids, option_end_indices, decision_idx)."""
    if len(choices) < 2:
        raise ValueError(f"Expected at least 2 choices, got {len(choices)}")
    turn_start, turn_end = get_turn_tokens(native_gemma4)
    pause_ids = list(pause_token_ids or [])

    prefix_str = f"{turn_start}Evaluate the context and assign calibrated decision probabilities to each option."
    context_clean = (context or "").strip()
    if context_clean:
        prefix_str += "\n\nContext:\n"

    mid_parts = []
    if question and question.strip():
        mid_parts.append(f"\n\nQuestion:\n{question.strip()}")
    mid_parts.append("\n\nOptions:")
    mid_str = "".join(mid_parts)

    option_chunks = [
        tokenizer.encode(f"\n  [{option_key(i, key_style)}] {str(choice).strip()}", add_special_tokens=False)
        for i, choice in enumerate(choices)
    ]
    footer_ids = tokenizer.encode(f"\n\nDecision:{turn_end}", add_special_tokens=False)

    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=True)
    mid_ids = tokenizer.encode(mid_str, add_special_tokens=False)
    context_ids = tokenizer.encode(context_clean, add_special_tokens=False) if context_clean else []

    opts_total_len = sum(len(c) for c in option_chunks)
    budget = max_length - len(prefix_ids) - len(mid_ids) - opts_total_len - len(footer_ids) - len(pause_ids)
    if budget < 0:
        context_ids = []
    elif len(context_ids) > budget:
        ellipsis_ids = tokenizer.encode("\n[...]\n", add_special_tokens=False)
        if budget > len(ellipsis_ids) + 16:
            keep = budget - len(ellipsis_ids)
            head_k = keep // 2
            tail_k = keep - head_k
            context_ids = context_ids[:head_k] + ellipsis_ids + context_ids[-tail_k:]
        else:
            context_ids = context_ids[:budget]

    ids = prefix_ids + context_ids + mid_ids
    option_end_indices: list[int] = []
    for chunk in option_chunks:
        ids.extend(chunk)
        option_end_indices.append(len(ids) - 1)
    ids.extend(footer_ids)
    ids.extend(pause_ids)
    decision_idx = len(ids) - 1
    return ids, option_end_indices, decision_idx
