"""Jevma-4-E2B-it: Single-pass calibrated probabilistic decision model on Gemma 4 E2B."""

from .modeling import (
    DecisionHead,
    DecisionHeadConfig,
    EquivariantHeadConfig,
    EquivariantOptionHead,
    JevmmaModel,
)
from .prompting import (
    PROMPT_FORMAT_VERSION,
    encode_middle_truncated,
    encode_with_option_spans,
    format_decision_prompt,
)

Jevmma = JevmmaModel

__all__ = [
    "DecisionHead",
    "DecisionHeadConfig",
    "EquivariantHeadConfig",
    "EquivariantOptionHead",
    "Jevmma",
    "JevmmaModel",
    "PROMPT_FORMAT_VERSION",
    "encode_middle_truncated",
    "encode_with_option_spans",
    "format_decision_prompt",
]
