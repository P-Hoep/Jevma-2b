"""Custom Hugging Face Inference Endpoints handler for p-hoep/jevma-4-E2B-it."""

from __future__ import annotations

from typing import Any

from jevmma import Jevmma


class EndpointHandler:
    """Loads the Gemma 4 E2B backbone + float32 DecisionHead on HF Inference Endpoints."""

    def __init__(self, path: str = ""):
        self.model = Jevmma.from_pretrained(path)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        inputs = data.get("inputs", data)
        if isinstance(inputs, dict):
            context = inputs.get("context") or inputs.get("state") or ""
            choices = inputs.get("choices") or inputs.get("options") or ["false", "true"]
            question = inputs.get("question")
        else:
            context = str(inputs)
            choices = data.get("choices") or data.get("options") or ["false", "true"]
            question = data.get("question")

        return self.model.decide(context=context, choices=choices, question=question)
