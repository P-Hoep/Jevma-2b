"""Apple Silicon (MLX / Metal) single-pass inference SDK for p-hoep/jevma-4-E2B-it-MLX-*."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx_lm import load as mlx_load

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
) -> str:
    if not (2 <= len(choices) <= 10):
        raise ValueError(f"Expected between 2 and 10 choices, got {len(choices)}")
    keys = KEY_STYLES[key_style]
    lines = ["Evaluate the context and assign calibrated decision probabilities to each option."]
    if context and context.strip():
        lines.append(f"\nContext:\n{context.strip()}")
    if question and question.strip():
        lines.append(f"\nQuestion:\n{question.strip()}")
    lines.append("\nOptions:")
    for key, choice in zip(keys, choices):
        lines.append(f"  [{key}] {str(choice).strip()}")
    lines.append("\nDecision:")
    body = "\n".join(lines)
    return f"<start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n"


class MLXDecisionHead(nn.Module):
    """Exact MLX port of the float32 2-layer MLP DecisionHead."""

    def __init__(self, hidden_size: int = 1536, intermediate_size: int = 512, max_choices: int = 10):
        super().__init__()
        self.max_choices = max_choices
        self.norm = nn.LayerNorm(hidden_size)
        self.dense = nn.Linear(hidden_size, intermediate_size)
        self.out_proj = nn.Linear(intermediate_size, max_choices)

    def __call__(self, x: mx.array, num_choices: int) -> mx.array:
        x = x.astype(mx.float32)
        h = nn.gelu(self.dense(self.norm(x)))
        logits = self.out_proj(h)
        return logits[:, :num_choices]


class JevmmaMLX:
    """Fast Apple Silicon (Metal / MLX) single-pass decision model."""

    def __init__(self, backbone: Any, head: MLXDecisionHead, tokenizer: Any, calibration: dict[str, float] | None = None):
        self.backbone = backbone
        self.head = head
        self.tokenizer = tokenizer
        self.calibration = calibration or {}

    @classmethod
    def from_pretrained(cls, model_id_or_path: str = "p-hoep/jevma-4-E2B-it-MLX-4bit") -> "JevmmaMLX":
        local_path = Path(model_id_or_path)
        if not local_path.is_dir():
            local_path = Path(snapshot_download(repo_id=model_id_or_path))

        backbone, tokenizer = mlx_load(str(local_path))

        head_cfg = json.loads((local_path / "decision_head_config.json").read_text(encoding="utf-8"))
        head = MLXDecisionHead(
            hidden_size=head_cfg.get("hidden_size", 1536),
            intermediate_size=head_cfg.get("intermediate_size", 512),
            max_choices=head_cfg.get("max_choices", 10),
        )
        weights = mx.load(str(local_path / "decision_head.safetensors"))
        head.load_weights([(k, v.astype(mx.float32)) for k, v in weights.items()])
        mx.eval(head.parameters())

        calibration = None
        cal_path = local_path / "calibration.json"
        if cal_path.is_file():
            calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        return cls(backbone=backbone, head=head, tokenizer=tokenizer, calibration=calibration)

    def _extract_last_hidden(self, tokens: mx.array) -> mx.array:
        # Call inner text decoder directly to skip lm_head
        if hasattr(self.backbone, "language_model") and hasattr(self.backbone.language_model, "model"):
            hidden = self.backbone.language_model.model(tokens)
        elif hasattr(self.backbone, "model"):
            hidden = self.backbone.model(tokens)
        else:
            hidden = self.backbone(tokens)
        return hidden[:, -1, :]

    def predict_logits(
        self,
        context: str,
        choices: Sequence[str],
        question: str | None = None,
        key_style: str = "alpha",
    ) -> list[float]:
        """Return unscaled float32 logits for the given choices."""
        prompt = format_decision_prompt(context=context, choices=choices, question=question, key_style=key_style)
        token_ids = self.tokenizer.encode(prompt)
        tokens = mx.array([token_ids], dtype=mx.int32)
        pooled = self._extract_last_hidden(tokens)
        logits = self.head(pooled, num_choices=len(choices))
        mx.eval(logits)
        return logits[0].tolist()

    def _get_temperature(self, num_choices: int) -> float:
        if not self.calibration:
            return 1.0
        if num_choices == 2 and "temperature_binary" in self.calibration:
            return float(self.calibration["temperature_binary"])
        if num_choices > 2 and "temperature_multi" in self.calibration:
            return float(self.calibration["temperature_multi"])
        return float(self.calibration.get("temperature", 1.0))

    def decide(
        self,
        context: str,
        choices: Sequence[str],
        question: str | None = None,
        key_style: str = "alpha",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        prompt = format_decision_prompt(context=context, choices=choices, question=question, key_style=key_style)
        token_ids = self.tokenizer.encode(prompt)
        tokens = mx.array([token_ids], dtype=mx.int32)

        pooled = self._extract_last_hidden(tokens)
        logits = self.head(pooled, num_choices=len(choices))
        temp = self._get_temperature(len(choices))
        if temp != 1.0 and temp > 0:
            logits = logits / temp
        probs_arr = mx.softmax(logits, axis=-1)
        mx.eval(probs_arr)

        probs = probs_arr[0].tolist()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        return {
            "best_index": best_idx,
            "best_choice": choices[best_idx],
            "confidence": round(probs[best_idx] * 100.0, 2),
            "probabilities": {c: round(p * 100.0, 2) for c, p in zip(choices, probs)},
            "raw_probabilities": probs,
            "latency_ms": round(latency_ms, 2),
        }
