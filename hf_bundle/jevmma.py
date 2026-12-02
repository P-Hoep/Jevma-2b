"""Standalone zero-dependency SDK for loading and running p-hoep/jevma-4-E2B-it."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer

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


class Jevmma:
    """Single-pass calibrated decision model wrapper for p-hoep/jevma-4-E2B-it."""

    def __init__(self, backbone: nn.Module, head: DecisionHead, tokenizer: Any):
        self.backbone = backbone
        self.head = head
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str = "p-hoep/jevma-4-E2B-it",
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

        device = next(backbone.parameters()).device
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

    def _extract_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "model") and hasattr(self.backbone.model, "language_model"):
            out = self.backbone.model.language_model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
            )
            hidden = out.last_hidden_state
        elif hasattr(self.backbone, "language_model"):
            lm = self.backbone.language_model
            lm_core = lm.model if hasattr(lm, "model") else lm
            out = lm_core(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
            hidden = out.last_hidden_state
        else:
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                hidden = out.last_hidden_state
            else:
                out = self.backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
                hidden = out.hidden_states[-1]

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
        max_length: int = 1024,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        prompt = format_decision_prompt(context=context, choices=choices, question=question, key_style=key_style)
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
        device = next(self.head.parameters()).device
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
