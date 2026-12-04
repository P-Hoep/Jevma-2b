"""Apple Silicon (MLX / Metal) single-pass inference SDK for p-hoep/jevma-4-E2B-it-MLX-* (v1 & L25-v2)."""

from __future__ import annotations

import json
import math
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


def option_key(idx: int, key_style: str = "alpha") -> str:
    if key_style == "alpha":
        return chr(ord("A") + idx) if idx < 26 else f"O{idx + 1}"
    if key_style == "numeric":
        return str(idx + 1)
    if key_style == "index":
        return str(idx)
    raise ValueError(f"Unknown key_style '{key_style}'. Expected one of {list(KEY_STYLES)}")


def _tok_encode(tokenizer: Any, text: str, add_special_tokens: bool = False) -> list[int]:
    inner = getattr(tokenizer, "_tokenizer", tokenizer)
    try:
        return list(inner.encode(text, add_special_tokens=add_special_tokens))
    except TypeError:
        return list(tokenizer.encode(text))


def format_decision_prompt(
    context: str,
    choices: Sequence[str],
    question: str | None = None,
    key_style: str = "alpha",
) -> str:
    if not (2 <= len(choices) <= 10):
        raise ValueError(f"Expected between 2 and 10 choices, got {len(choices)}")
    lines = ["Evaluate the context and assign calibrated decision probabilities to each option."]
    if context and context.strip():
        lines.append(f"\nContext:\n{context.strip()}")
    if question and question.strip():
        lines.append(f"\nQuestion:\n{question.strip()}")
    lines.append("\nOptions:")
    for i, choice in enumerate(choices):
        lines.append(f"  [{option_key(i, key_style)}] {str(choice).strip()}")
    lines.append("\nDecision:")
    body = "\n".join(lines)
    return f"<start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n"


def encode_with_option_spans(
    tokenizer: Any,
    context: str,
    choices: Sequence[str],
    question: str | None = None,
    key_style: str = "alpha",
    max_length: int = 2048,
    pause_token_ids: Sequence[int] | None = None,
) -> tuple[list[int], list[int], int]:
    """Tokenize with middle-truncated context and return (input_ids, option_end_indices, decision_idx)."""
    if len(choices) < 2:
        raise ValueError(f"Expected at least 2 choices, got {len(choices)}")
    pause_ids = list(pause_token_ids or [])

    prefix_str = "<start_of_turn>user\nEvaluate the context and assign calibrated decision probabilities to each option."
    context_clean = (context or "").strip()
    if context_clean:
        prefix_str += "\n\nContext:\n"

    mid_parts = []
    if question and question.strip():
        mid_parts.append(f"\n\nQuestion:\n{question.strip()}")
    mid_parts.append("\n\nOptions:")
    mid_str = "".join(mid_parts)

    option_chunks = [
        _tok_encode(tokenizer, f"\n  [{option_key(i, key_style)}] {str(choice).strip()}", add_special_tokens=False)
        for i, choice in enumerate(choices)
    ]
    footer_ids = _tok_encode(tokenizer, "\n\nDecision:<end_of_turn>\n<start_of_turn>model\n", add_special_tokens=False)

    prefix_ids = _tok_encode(tokenizer, prefix_str, add_special_tokens=True)
    mid_ids = _tok_encode(tokenizer, mid_str, add_special_tokens=False)
    context_ids = _tok_encode(tokenizer, context_clean, add_special_tokens=False) if context_clean else []

    opts_total_len = sum(len(c) for c in option_chunks)
    budget = max_length - len(prefix_ids) - len(mid_ids) - opts_total_len - len(footer_ids) - len(pause_ids)
    if budget < 0:
        context_ids = []
    elif len(context_ids) > budget:
        ellipsis_ids = _tok_encode(tokenizer, "\n[...]\n", add_special_tokens=False)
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


class MLXDecisionHead(nn.Module):
    """Exact MLX port of the float32 2-layer MLP DecisionHead (v1)."""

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


class MLXEquivariantOptionHead(nn.Module):
    """Exact MLX port of the float32 L25-v2 EquivariantOptionHead."""

    def __init__(
        self,
        hidden_size: int = 1536,
        proj_dim: int = 512,
        num_heads: int = 4,
        use_learned_temp: bool = True,
        tau_min: float = 0.25,
        pause_token_ids: list[int] | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.proj_dim = proj_dim
        self.num_heads = num_heads
        self.head_dim = proj_dim // num_heads
        self.use_learned_temp = use_learned_temp
        self.tau_min = tau_min
        self.pause_token_ids = list(pause_token_ids or [])

        self.opt_norm = nn.LayerNorm(hidden_size)
        self.dec_norm = nn.LayerNorm(hidden_size)
        self.cond_proj = nn.Linear(hidden_size * 2, proj_dim)
        self.dec_proj = nn.Linear(hidden_size, proj_dim)

        self.attn_norm = nn.LayerNorm(proj_dim)
        self.attn_in_proj = nn.Linear(proj_dim, proj_dim * 3)
        self.attn_out_proj = nn.Linear(proj_dim, proj_dim)

        self.ffn_norm = nn.LayerNorm(proj_dim)
        self.ffn_fc1 = nn.Linear(proj_dim, proj_dim * 2)
        self.ffn_fc2 = nn.Linear(proj_dim * 2, proj_dim)

        self.scorer_norm = nn.LayerNorm(proj_dim * 2)
        self.scorer_fc1 = nn.Linear(proj_dim * 2, proj_dim // 2)
        self.scorer_fc2 = nn.Linear(proj_dim // 2, 1)

        if use_learned_temp:
            self.temp_proj = nn.Linear(proj_dim, 1)

    @staticmethod
    def remap_pytorch_weights(weights: dict[str, mx.array]) -> list[tuple[str, mx.array]]:
        mapping = {
            "cross_opt_attn.in_proj_weight": "attn_in_proj.weight",
            "cross_opt_attn.in_proj_bias": "attn_in_proj.bias",
            "cross_opt_attn.out_proj.weight": "attn_out_proj.weight",
            "cross_opt_attn.out_proj.bias": "attn_out_proj.bias",
            "ffn.0.weight": "ffn_fc1.weight",
            "ffn.0.bias": "ffn_fc1.bias",
            "ffn.3.weight": "ffn_fc2.weight",
            "ffn.3.bias": "ffn_fc2.bias",
            "scorer.0.weight": "scorer_norm.weight",
            "scorer.0.bias": "scorer_norm.bias",
            "scorer.1.weight": "scorer_fc1.weight",
            "scorer.1.bias": "scorer_fc1.bias",
            "scorer.4.weight": "scorer_fc2.weight",
            "scorer.4.bias": "scorer_fc2.bias",
        }
        remapped = []
        for k, v in weights.items():
            remapped.append((mapping.get(k, k), v.astype(mx.float32)))
        return remapped

    def __call__(self, opt_hidden: mx.array, dec_hidden: mx.array) -> mx.array:
        # opt_hidden: (B, K, H), dec_hidden: (B, H)
        opt_h = self.opt_norm(opt_hidden.astype(mx.float32))
        dec_h = self.dec_norm(dec_hidden.astype(mx.float32))
        bsz, k_len, _ = opt_h.shape
        dec_exp = mx.broadcast_to(dec_h[:, None, :], opt_h.shape)

        x = nn.gelu(self.cond_proj(mx.concatenate([opt_h, dec_exp], axis=-1)))
        d = nn.gelu(self.dec_proj(dec_h))

        # Pre-norm multi-head cross-option self-attention
        x_norm = self.attn_norm(x)
        qkv = self.attn_in_proj(x_norm)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(bsz, k_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, k_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, k_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(self.head_dim))
        attn_probs = mx.softmax(scores, axis=-1)
        ctx = (attn_probs @ v).transpose(0, 2, 1, 3).reshape(bsz, k_len, self.proj_dim)
        x = x + self.attn_out_proj(ctx)
        x = x + self.ffn_fc2(nn.gelu(self.ffn_fc1(self.ffn_norm(x))))

        d_exp = mx.broadcast_to(d[:, None, :], x.shape)
        s_in = self.scorer_norm(mx.concatenate([d_exp, x], axis=-1))
        logits = self.scorer_fc2(nn.gelu(self.scorer_fc1(s_in))).squeeze(-1)  # (B, K)

        if self.use_learned_temp:
            tau = nn.softplus(self.temp_proj(d)) + self.tau_min
            logits = logits / tau
        return logits


class JevmmaMLX:
    """Fast Apple Silicon (Metal / MLX) single-pass decision model (supports v1 & L25-v2)."""

    def __init__(
        self,
        backbone: Any,
        head: MLXDecisionHead | MLXEquivariantOptionHead,
        tokenizer: Any,
        calibration: dict[str, float] | None = None,
    ):
        self.backbone = backbone
        self.head = head
        self.tokenizer = tokenizer
        self.calibration = calibration or {}
        self.is_equivariant = isinstance(head, MLXEquivariantOptionHead)
        self.max_choices: int | None = None if self.is_equivariant else head.max_choices

    @classmethod
    def from_pretrained(cls, model_id_or_path: str = "p-hoep/jevma-4-E2B-it-L25-v2-MLX-4bit") -> "JevmmaMLX":
        local_path = Path(model_id_or_path)
        if not local_path.is_dir():
            local_path = Path(snapshot_download(repo_id=model_id_or_path))

        backbone, tokenizer = mlx_load(str(local_path))

        eq_cfg_path = local_path / "equivariant_head_config.json"
        if eq_cfg_path.is_file():
            head_cfg = json.loads(eq_cfg_path.read_text(encoding="utf-8"))
            head: MLXDecisionHead | MLXEquivariantOptionHead = MLXEquivariantOptionHead(
                hidden_size=head_cfg.get("hidden_size", 1536),
                proj_dim=head_cfg.get("proj_dim", 512),
                num_heads=head_cfg.get("num_heads", 4),
                use_learned_temp=head_cfg.get("use_learned_temp", True),
                tau_min=head_cfg.get("tau_min", 0.25),
                pause_token_ids=head_cfg.get("pause_token_ids", []),
            )
            weights = mx.load(str(local_path / "equivariant_head.safetensors"))
            head.load_weights(MLXEquivariantOptionHead.remap_pytorch_weights(weights))
        else:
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

    def _extract_full_hidden(self, tokens: mx.array) -> mx.array:
        if hasattr(self.backbone, "language_model") and hasattr(self.backbone.language_model, "model"):
            return self.backbone.language_model.model(tokens)
        if hasattr(self.backbone, "model"):
            return self.backbone.model(tokens)
        return self.backbone(tokens)

    def _extract_last_hidden(self, tokens: mx.array) -> mx.array:
        return self._extract_full_hidden(tokens)[:, -1, :]

    def predict_logits(
        self,
        context: str,
        choices: Sequence[str],
        question: str | None = None,
        key_style: str = "alpha",
        max_length: int = 2048,
    ) -> list[float]:
        """Return unscaled float32 logits for the given choices."""
        if self.is_equivariant:
            assert isinstance(self.head, MLXEquivariantOptionHead)
            ids, opt_ends, dec_idx = encode_with_option_spans(
                self.tokenizer,
                context=context,
                choices=choices,
                question=question,
                key_style=key_style,
                max_length=max_length,
                pause_token_ids=self.head.pause_token_ids,
            )
            tokens = mx.array([ids], dtype=mx.int32)
            hidden = self._extract_full_hidden(tokens)
            opt_idx = mx.array(opt_ends, dtype=mx.int32)
            opt_h = hidden[:, opt_idx, :]
            dec_h = hidden[:, dec_idx, :]
            logits = self.head(opt_h, dec_h)
        else:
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
        max_length: int = 2048,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_logits = self.predict_logits(
            context=context,
            choices=choices,
            question=question,
            key_style=key_style,
            max_length=max_length,
        )
        logits = mx.array([raw_logits], dtype=mx.float32)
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
