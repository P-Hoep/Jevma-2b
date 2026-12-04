"""Standalone zero-dependency SDK for loading and running p-hoep/jevma-4-E2B-it (v1 & L25-v2)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer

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
        tokenizer.encode(f"\n  [{option_key(i, key_style)}] {str(choice).strip()}", add_special_tokens=False)
        for i, choice in enumerate(choices)
    ]
    footer_ids = tokenizer.encode("\n\nDecision:<end_of_turn>\n<start_of_turn>model\n", add_special_tokens=False)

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


class DecisionHead(nn.Module):
    def __init__(self, hidden_size: int = 1536, intermediate_size: int = 512, max_choices: int = 10, dropout: float = 0.1):
        super().__init__()
        self.max_choices = max_choices
        self.norm = nn.LayerNorm(hidden_size)
        self.dense = nn.Linear(hidden_size, intermediate_size)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(intermediate_size, max_choices)

    def forward(self, x: torch.Tensor, num_choices: torch.Tensor | None = None) -> torch.Tensor:
        h = self.drop(self.act(self.dense(self.norm(x.float()))))
        logits = self.out_proj(h)
        if num_choices is not None:
            slots = torch.arange(self.max_choices, device=logits.device).unsqueeze(0)
            mask = slots >= num_choices.to(logits.device).unsqueeze(1)
            logits = logits.masked_fill(mask, -1e4)
        return logits


class EquivariantOptionHead(nn.Module):
    """L25-v2 permutation-equivariant per-option head with cross-option attention + learned temperature."""

    def __init__(
        self,
        hidden_size: int = 1536,
        proj_dim: int = 512,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_learned_temp: bool = True,
        tau_min: float = 0.25,
        pause_token_ids: list[int] | None = None,
    ):
        super().__init__()
        self.use_learned_temp = use_learned_temp
        self.tau_min = tau_min
        self.pause_token_ids = list(pause_token_ids or [])

        self.opt_norm = nn.LayerNorm(hidden_size)
        self.dec_norm = nn.LayerNorm(hidden_size)
        self.cond_proj = nn.Linear(hidden_size * 2, proj_dim)
        self.dec_proj = nn.Linear(hidden_size, proj_dim)

        self.attn_norm = nn.LayerNorm(proj_dim)
        self.cross_opt_attn = nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(proj_dim)
        self.ffn = nn.Sequential(
            nn.Linear(proj_dim, proj_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 2, proj_dim),
            nn.Dropout(dropout),
        )
        self.scorer = nn.Sequential(
            nn.LayerNorm(proj_dim * 2),
            nn.Linear(proj_dim * 2, proj_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim // 2, 1),
        )
        if use_learned_temp:
            self.temp_proj = nn.Linear(proj_dim, 1)
            nn.init.zeros_(self.temp_proj.weight)
            nn.init.constant_(self.temp_proj.bias, math.log(math.expm1(max(1.0 - tau_min, 1e-4))))

    def forward(self, opt_hidden: torch.Tensor, dec_hidden: torch.Tensor, opt_mask: torch.Tensor) -> torch.Tensor:
        opt_h = self.opt_norm(opt_hidden.float())
        dec_h = self.dec_norm(dec_hidden.float())
        dec_exp = dec_h.unsqueeze(1).expand_as(opt_h)

        x = F.gelu(self.cond_proj(torch.cat([opt_h, dec_exp], dim=-1)))
        d = F.gelu(self.dec_proj(dec_h))

        x_norm = self.attn_norm(x)
        attn_out, _ = self.cross_opt_attn(x_norm, x_norm, x_norm, key_padding_mask=~opt_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))

        d_exp = d.unsqueeze(1).expand_as(x)
        logits = self.scorer(torch.cat([d_exp, x], dim=-1)).squeeze(-1)

        if self.use_learned_temp:
            tau = F.softplus(self.temp_proj(d)) + self.tau_min
            logits = logits / tau

        return logits.masked_fill(~opt_mask, -1e4)


def _has_equivariant_head(model_id_or_path: str) -> bool:
    local_dir = Path(model_id_or_path)
    if local_dir.is_dir():
        return (local_dir / "equivariant_head_config.json").is_file()
    try:
        from huggingface_hub import file_exists

        return bool(file_exists(repo_id=model_id_or_path, filename="equivariant_head_config.json"))
    except Exception:
        try:
            hf_hub_download(repo_id=model_id_or_path, filename="equivariant_head_config.json")
            return True
        except Exception:
            return False


class Jevmma:
    """Single-pass calibrated decision model wrapper for p-hoep/jevma-4-E2B-it (v1 & L25-v2)."""

    def __init__(self, backbone: nn.Module, head: DecisionHead | EquivariantOptionHead, tokenizer: Any):
        self.backbone = backbone
        self.head = head
        self.tokenizer = tokenizer
        self.is_equivariant = isinstance(head, EquivariantOptionHead)
        self.max_choices: int | None = None if self.is_equivariant else head.max_choices

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str = "p-hoep/jevma-4-E2B-it-L25-v2",
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: Any = "auto",
        attn_implementation: str | None = "sdpa",
        compile_model: bool = False,
    ) -> "Jevmma":
        tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        cfg = AutoConfig.from_pretrained(model_id_or_path)
        model_type = getattr(cfg, "model_type", "")
        archs = getattr(cfg, "architectures", None) or []
        load_kwargs: dict[str, Any] = {"dtype": torch_dtype, "device_map": device_map}
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation

        if model_type == "gemma4_text" or any(a.endswith("TextModel") for a in archs):
            from transformers import AutoModel

            backbone = AutoModel.from_pretrained(model_id_or_path, **load_kwargs)
        elif model_type.startswith("gemma4") or hasattr(cfg, "text_config"):
            try:
                from transformers import AutoModelForMultimodalLM

                backbone = AutoModelForMultimodalLM.from_pretrained(model_id_or_path, **load_kwargs)
            except ImportError:
                from transformers import AutoModelForImageTextToText

                backbone = AutoModelForImageTextToText.from_pretrained(model_id_or_path, **load_kwargs)
        else:
            from transformers import AutoModelForCausalLM

            backbone = AutoModelForCausalLM.from_pretrained(model_id_or_path, **load_kwargs)

        local_dir = Path(model_id_or_path)
        device = next(backbone.parameters()).device

        if _has_equivariant_head(model_id_or_path):
            cfg_file = (
                local_dir / "equivariant_head_config.json"
                if (local_dir / "equivariant_head_config.json").is_file()
                else Path(hf_hub_download(repo_id=model_id_or_path, filename="equivariant_head_config.json"))
            )
            head_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            weights_file = (
                str(local_dir / "equivariant_head.safetensors")
                if (local_dir / "equivariant_head.safetensors").is_file()
                else hf_hub_download(repo_id=model_id_or_path, filename="equivariant_head.safetensors")
            )
            head: DecisionHead | EquivariantOptionHead = EquivariantOptionHead(
                hidden_size=head_cfg.get("hidden_size", 1536),
                proj_dim=head_cfg.get("proj_dim", 512),
                num_heads=head_cfg.get("num_heads", 4),
                dropout=head_cfg.get("dropout", 0.1),
                use_learned_temp=head_cfg.get("use_learned_temp", True),
                tau_min=head_cfg.get("tau_min", 0.25),
                pause_token_ids=head_cfg.get("pause_token_ids", []),
            )
        else:
            cfg_file = (
                local_dir / "decision_head_config.json"
                if (local_dir / "decision_head_config.json").is_file()
                else Path(hf_hub_download(repo_id=model_id_or_path, filename="decision_head_config.json"))
            )
            head_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            weights_file = (
                str(local_dir / "decision_head.safetensors")
                if (local_dir / "decision_head.safetensors").is_file()
                else hf_hub_download(repo_id=model_id_or_path, filename="decision_head.safetensors")
            )
            head = DecisionHead(
                hidden_size=head_cfg.get("hidden_size", 1536),
                intermediate_size=head_cfg.get("intermediate_size", 512),
                max_choices=head_cfg.get("max_choices", 10),
                dropout=head_cfg.get("dropout", 0.1),
            )

        head.load_state_dict(load_file(weights_file), strict=True)
        head = head.to(device=device, dtype=torch.float32).eval()
        backbone.eval()
        if compile_model and hasattr(torch, "compile"):
            backbone = torch.compile(backbone, mode="reduce-overhead")
            head = torch.compile(head, mode="reduce-overhead")
        return cls(backbone=backbone, head=head, tokenizer=tokenizer)

    def _extract_full_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "model") and hasattr(self.backbone.model, "language_model"):
            out = self.backbone.model.language_model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
            )
            return out.last_hidden_state
        if hasattr(self.backbone, "language_model"):
            lm = self.backbone.language_model
            lm_core = lm.model if hasattr(lm, "model") else lm
            out = lm_core(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
            return out.last_hidden_state
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            return out.last_hidden_state
        out = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False, return_dict=True
        )
        return out.hidden_states[-1]

    def _extract_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self._extract_full_hidden(input_ids, attention_mask)
        batch_size, seq_len = attention_mask.shape
        positions = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0).expand(batch_size, -1)
        last_idx = (positions * attention_mask.long()).max(dim=1).values
        return hidden[torch.arange(batch_size, device=hidden.device), last_idx, :]

    @torch.inference_mode()
    def decide(
        self,
        context: str,
        choices: Sequence[str],
        question: str | None = None,
        key_style: str = "alpha",
        max_length: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        device = next(self.head.parameters()).device

        if self.is_equivariant:
            assert isinstance(self.head, EquivariantOptionHead)
            ml = max_length if max_length is not None else 2048
            ids, opt_ends, dec_idx = encode_with_option_spans(
                self.tokenizer,
                context=context,
                choices=choices,
                question=question,
                key_style=key_style,
                max_length=ml,
                pause_token_ids=self.head.pause_token_ids,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            hidden = self._extract_full_hidden(input_ids, attention_mask)
            opt_end_t = torch.tensor([opt_ends], dtype=torch.long, device=device)
            opt_h = torch.gather(hidden, dim=1, index=opt_end_t.unsqueeze(-1).expand(1, len(choices), hidden.size(-1)))
            dec_h = hidden[:, dec_idx, :]
            opt_mask = torch.ones((1, len(choices)), dtype=torch.bool, device=device)
            logits = self.head(opt_h, dec_h, opt_mask)
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        else:
            ml = max_length if max_length is not None else 1024
            prompt = format_decision_prompt(context=context, choices=choices, question=question, key_style=key_style)
            enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=ml)
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            num_choices = torch.tensor([len(choices)], dtype=torch.long, device=device)
            pooled = self._extract_hidden(input_ids, attention_mask)
            logits = self.head(pooled, num_choices=num_choices)
            probs = torch.softmax(logits[:, : len(choices)], dim=-1)[0].cpu().tolist()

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
