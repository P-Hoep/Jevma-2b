"""Architecture & calibration ablation helpers for Jevma-4-E2B-it (designed for thin Colab notebooks)."""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .dataset import DEFAULT_DATASET_ID, deterministic_split, normalize_record
from .losses import masked_kl_distillation_loss
from .modeling import (
    DecisionHead,
    extract_last_token_hidden_state,
    load_backbone,
    resolve_hidden_size,
    resolve_lora_target_modules,
)
from .prompting import KEY_STYLES, format_decision_prompt

# Global singleton state for the in-process JevBench FastAPI server so reloads reuse the port cleanly.
_ACTIVE_PREDICT_FN: Callable[[str, Sequence[str], str | None], list[float]] | None = None
_SERVER_STARTED_PORT: int | None = None


@dataclass
class AblationConfig:
    base_model_id: str = "p-hoep/jevma-4-E2B-it-L25"
    dataset_id: str = DEFAULT_DATASET_ID
    jevbench_dir: str = "/content/jevbench"
    reports_dir: str = "/content/ablation_reports"
    bench_port: int = 8099

    seed: int = 42
    train_samples: int = 25_000
    val_samples: int = 1_500
    head_cache_samples: int = 12_000
    max_length_train: int = 768
    max_length_eval: int = 2048
    use_native_gemma4_turns: bool = False

    # Head-only training (Exp 1 & Exp 4)
    head_epochs: int = 4
    head_batch_size: int = 64
    head_lr: float = 3e-4
    brier_weight: float = 0.5
    tau_min: float = 0.25

    # LoRA joint training (Exp 2 & Exp 3)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_batch_size: int = 4
    lora_grad_accum: int = 4
    lora_max_steps: int = 600
    lora_lr: float = 1e-4
    equiv_warmup_steps: int = 200
    equiv_use_learned_temp: bool = True

    # Pause tokens (Exp 3)
    num_pause_tokens: int = 6

    # Order consistency eval
    order_eval_samples: int = 150


# ── Prompting & Tensor Utilities ──────────────────────────────────────────────


def get_turn_tokens(native_gemma4: bool = False) -> tuple[str, str]:
    if native_gemma4:
        return "<|turn>user\n", "<turn|>\n<|turn>model\n"
    return "<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n"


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
    keys = KEY_STYLES[key_style]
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
    for key, choice in zip(keys, choices):
        suffix_lines.append(f"\n  [{key}] {str(choice).strip()}")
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
    keys = KEY_STYLES[key_style]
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
        tokenizer.encode(f"\n  [{key}] {str(choice).strip()}", add_special_tokens=False)
        for key, choice in zip(keys, choices)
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


def masked_brier_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    num_choices: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Mean Brier score sum_i (p_i - y_i)^2 over active choice slots."""
    max_choices = logits.size(-1)
    slots = torch.arange(max_choices, device=logits.device).unsqueeze(0)
    active_mask = slots < num_choices.to(logits.device).unsqueeze(1)
    probs = F.softmax(logits.masked_fill(~active_mask, -1e4), dim=-1) * active_mask.float()
    targets = target_probs.to(device=logits.device, dtype=torch.float32) * active_mask.float()
    targets = targets / targets.sum(dim=-1, keepdim=True).clamp_min(eps)
    return ((probs - targets) ** 2).masked_fill(~active_mask, 0.0).sum(dim=-1).mean()


def get_transformer_layers(backbone: nn.Module) -> nn.ModuleList:
    """Return the inner Gemma 4 decoder ModuleList whether PEFT-wrapped or raw."""
    cur = backbone
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "model") and hasattr(cur.model, "language_model"):
        cur = cur.model.language_model
    elif hasattr(cur, "language_model"):
        cur = cur.language_model
        if hasattr(cur, "model"):
            cur = cur.model
    elif hasattr(cur, "model") and hasattr(cur.model, "layers"):
        cur = cur.model
    if hasattr(cur, "layers"):
        return cur.layers
    raise AttributeError(f"Could not locate transformer layers on {type(backbone)}")


def extract_full_hidden_states(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    target = (
        backbone.base_model.model
        if hasattr(backbone, "base_model") and hasattr(backbone.base_model, "model")
        else backbone
    )
    if hasattr(target, "model") and hasattr(target.model, "language_model"):
        return target.model.language_model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
        ).last_hidden_state
    if hasattr(target, "language_model"):
        lm = target.language_model.model if hasattr(target.language_model, "model") else target.language_model
        return lm(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
        ).last_hidden_state
    return backbone(
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
    ).last_hidden_state


def gather_option_and_decision_states(
    hidden: torch.Tensor,
    opt_end_indices: torch.Tensor,
    decision_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, k = opt_end_indices.shape
    hdim = hidden.size(-1)
    idx_exp = opt_end_indices.unsqueeze(-1).expand(bsz, k, hdim)
    opt_h = torch.gather(hidden, dim=1, index=idx_exp)
    dec_h = hidden[torch.arange(bsz, device=hidden.device), decision_indices, :]
    return opt_h, dec_h


def resolve_pause_token_ids(tokenizer: Any, num_pause_tokens: int) -> list[int]:
    """Resolve fixed unused special token IDs from Gemma 4's vocabulary."""
    pause_ids: list[int] = []
    for i in range(num_pause_tokens):
        tid = tokenizer.convert_tokens_to_ids(f"<unused{i}>")
        if tid is not None and tid != tokenizer.unk_token_id:
            pause_ids.append(int(tid))
    if len(pause_ids) < num_pause_tokens:
        vocab_sz = len(tokenizer)
        pause_ids = list(range(vocab_sz - 20, vocab_sz - 20 + num_pause_tokens))
    return pause_ids


# ── Experimental Head Architectures ───────────────────────────────────────────


class LearnedTempDecisionHead(nn.Module):
    """DecisionHead with a per-prompt learned temperature scalar tau(h)."""

    def __init__(self, base: DecisionHead, tau_min: float = 0.25, init_tau: float = 1.0):
        super().__init__()
        self.config = copy.deepcopy(base.config)
        self.tau_min = tau_min
        self.norm = copy.deepcopy(base.norm)
        self.dense = copy.deepcopy(base.dense)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.config.dropout)
        self.out_proj = copy.deepcopy(base.out_proj)
        self.temp_proj = nn.Linear(self.config.intermediate_size, 1)
        nn.init.zeros_(self.temp_proj.weight)
        init_bias = math.log(math.expm1(max(init_tau - tau_min, 1e-4)))
        nn.init.constant_(self.temp_proj.bias, init_bias)

    def forward(self, hidden_states: torch.Tensor, num_choices: torch.Tensor | None = None):
        x = hidden_states.float()
        h = self.drop(self.act(self.dense(self.norm(x))))
        raw_logits = self.out_proj(h)
        tau = F.softplus(self.temp_proj(h)) + self.tau_min
        logits = raw_logits / tau
        if num_choices is not None:
            slots = torch.arange(self.config.max_choices, device=logits.device).unsqueeze(0)
            mask = slots >= num_choices.to(logits.device).unsqueeze(1)
            logits = logits.masked_fill(mask, -1e4)
        return logits, tau.squeeze(-1)


class EquivariantOptionHead(nn.Module):
    """Permutation-equivariant per-option head with cross-option self-attention + shared scorer."""

    def __init__(
        self,
        hidden_size: int = 1536,
        proj_dim: int = 512,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_learned_temp: bool = True,
        tau_min: float = 0.25,
    ):
        super().__init__()
        self.use_learned_temp = use_learned_temp
        self.tau_min = tau_min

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

    def forward(
        self,
        opt_hidden: torch.Tensor,
        dec_hidden: torch.Tensor,
        opt_mask: torch.Tensor,
    ) -> torch.Tensor:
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


class SkipReadoutDecisionHead(nn.Module):
    """Multi-layer global-attention skip-readout with learned softmax layer weights."""

    def __init__(self, base: DecisionHead, num_layers: int):
        super().__init__()
        self.num_layers = num_layers
        self.layer_norms = nn.ModuleList([nn.LayerNorm(base.config.hidden_size) for _ in range(num_layers)])
        init_w = torch.zeros(num_layers)
        init_w[-1] = 2.0
        self.layer_logits = nn.Parameter(init_w)
        self.head = copy.deepcopy(base)

    def forward(self, stacked_h: torch.Tensor, num_choices: torch.Tensor | None = None) -> torch.Tensor:
        weights = F.softmax(self.layer_logits, dim=0)
        fused = sum(weights[i] * self.layer_norms[i](stacked_h[:, i, :].float()) for i in range(self.num_layers))
        return self.head(fused, num_choices=num_choices)


# ── Datasets ──────────────────────────────────────────────────────────────────


class _EquivariantSpanDataset(Dataset):
    def __init__(
        self,
        records: Sequence[dict],
        tokenizer: Any,
        max_length: int,
        native_gemma4: bool,
        permute_choices: bool = True,
        pause_ids: Sequence[int] | None = None,
    ):
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.native_gemma4 = native_gemma4
        self.permute_choices = permute_choices
        self.pause_ids = list(pause_ids or [])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        choices = list(r["choices"])
        probs = list(r["probs"])
        k = len(choices)
        if self.permute_choices and k >= 2:
            perm = list(range(k))
            random.shuffle(perm)
            choices = [choices[i] for i in perm]
            probs = [probs[i] for i in perm]
        ids, opt_ends, dec_idx = encode_with_option_spans(
            self.tokenizer,
            r["context"],
            choices,
            r.get("question"),
            max_length=self.max_length,
            pause_token_ids=self.pause_ids,
            native_gemma4=self.native_gemma4,
        )
        return {"input_ids": ids, "opt_ends": opt_ends, "dec_idx": dec_idx, "probs": probs, "num_choices": k}


class _PauseTokenDataset(Dataset):
    def __init__(
        self,
        records: Sequence[dict],
        tokenizer: Any,
        max_length: int,
        pause_ids: Sequence[int],
        native_gemma4: bool,
        permute_choices: bool = False,
    ):
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pause_ids = list(pause_ids)
        self.native_gemma4 = native_gemma4
        self.permute_choices = permute_choices

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        choices = list(r["choices"])
        raw_probs = list(r["probs"])
        k = len(choices)
        if self.permute_choices and k >= 2:
            perm = list(range(k))
            random.shuffle(perm)
            choices = [choices[i] for i in perm]
            raw_probs = [raw_probs[i] for i in perm]
        ids = encode_middle_truncated(
            self.tokenizer,
            r["context"],
            choices,
            r.get("question"),
            max_length=self.max_length,
            pause_token_ids=self.pause_ids,
            native_gemma4=self.native_gemma4,
        )
        probs = [0.0] * 10
        for i, p in enumerate(raw_probs):
            probs[i] = p
        return {"input_ids": ids, "probs": probs, "num_choices": k}


class _EquivCollator:
    """Picklable top-level collator for multi-worker DataLoader (num_workers > 0)."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        bsz = len(batch)
        max_t = max(len(x["input_ids"]) for x in batch)
        max_k = max(x["num_choices"] for x in batch)

        input_ids = torch.full((bsz, max_t), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_t), dtype=torch.long)
        opt_ends = torch.zeros((bsz, max_k), dtype=torch.long)
        opt_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
        probs = torch.zeros((bsz, max_k), dtype=torch.float32)
        dec_idx = torch.zeros((bsz,), dtype=torch.long)
        num_choices = torch.zeros((bsz,), dtype=torch.long)

        for i, x in enumerate(batch):
            t = len(x["input_ids"])
            k = x["num_choices"]
            input_ids[i, :t] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[i, :t] = 1
            opt_ends[i, :k] = torch.tensor(x["opt_ends"], dtype=torch.long)
            opt_mask[i, :k] = True
            probs[i, :k] = torch.tensor(x["probs"], dtype=torch.float32)
            dec_idx[i] = x["dec_idx"]
            num_choices[i] = k

        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "opt_ends": opt_ends,
            "opt_mask": opt_mask,
            "dec_idx": dec_idx,
            "target_probs": probs,
            "num_choices": num_choices,
        }


# ── In-Process JevBench FastAPI Server ────────────────────────────────────────


def _as_text(val: Any) -> str:
    if val is None:
        return ""
    return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)


def _ensure_jevbench_server(port: int) -> None:
    global _SERVER_STARTED_PORT
    if _SERVER_STARTED_PORT == port:
        return

    import uvicorn
    from fastapi import FastAPI, HTTPException

    app = FastAPI()

    @app.get("/health")
    def _health():
        return {"status": "ok", "loaded": _ACTIVE_PREDICT_FN is not None}

    def _solve_q(state: Any, q: dict[str, Any]) -> dict[str, Any]:
        assert _ACTIVE_PREDICT_FN is not None
        state_str = _as_text(state)
        qtype = q.get("type", "choice")
        instructions = _as_text(q.get("instructions") or q.get("question") or "")
        criteria = q.get("criteria")

        if qtype == "noul":
            q_text = instructions
            if isinstance(criteria, dict):
                f_desc = _as_text(criteria.get("false", ""))
                t_desc = _as_text(criteria.get("true", ""))
                if f_desc or t_desc:
                    q_text = f"{instructions}\nfalse: {f_desc}\ntrue: {t_desc}".strip()
            probs = _ACTIVE_PREDICT_FN(state_str, ["false", "true"], q_text)
            return {"type": "noul", "noul": max(0.0, min(1.0, float(probs[1])))}

        if qtype == "choice":
            raw_opts = q.get("options")
            if isinstance(raw_opts, dict):
                keys = [str(k) for k in raw_opts.keys()]
                texts = [f"{k}: {_as_text(v)}" if v else str(k) for k, v in raw_opts.items()]
            elif isinstance(raw_opts, list):
                keys, texts = [], []
                for o in raw_opts:
                    if isinstance(o, dict):
                        k = str(o.get("id") or o.get("label") or o.get("name") or o.get("key") or _as_text(o))
                        d = _as_text(o.get("description") or o.get("criteria") or o.get("text") or "")
                        keys.append(k)
                        texts.append(f"{k}: {d}" if d else k)
                    else:
                        keys.append(str(o))
                        texts.append(str(o))
            elif isinstance(criteria, dict):
                keys = [str(k) for k in criteria.keys()]
                texts = [f"{k}: {_as_text(v)}" if v else str(k) for k, v in criteria.items()]
            else:
                raise HTTPException(status_code=400, detail="missing options")
            active_keys = keys[:10]
            probs = _ACTIVE_PREDICT_FN(state_str, texts[:10], instructions)
            prob_map = {k: float(p) for k, p in zip(active_keys, probs)}
            for extra_k in keys[10:]:
                prob_map[extra_k] = 0.0
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            return {"type": "choice", "choice": active_keys[best_idx], "probabilities": prob_map}

        if qtype == "score":
            if isinstance(criteria, list) and criteria:
                keys = [str(i) for i in range(len(criteria))]
                texts = [f"{i}: {_as_text(c)}" for i, c in enumerate(criteria)]
            elif isinstance(criteria, dict) and criteria:
                keys = [str(k) for k in criteria.keys()]
                texts = [f"{k}: {_as_text(v)}" for k, v in criteria.items()]
            elif isinstance(q.get("options"), list) and q["options"]:
                keys = [str(o) for o in q["options"]]
                texts = keys
            else:
                keys = [str(i) for i in range(6)]
                texts = keys
            active_keys = keys[:10]
            probs = _ACTIVE_PREDICT_FN(state_str, texts[:10], instructions)
            prob_map = {k: float(p) for k, p in zip(active_keys, probs)}
            for extra_k in keys[10:]:
                prob_map[extra_k] = 0.0
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            return {"type": "score", "score": int(best_idx), "probabilities": prob_map}

        raise HTTPException(status_code=400, detail=f"Unsupported qtype: {qtype}")

    @app.post("/v1/systemone")
    def _systemone(payload: dict[str, Any]):
        state = payload.get("state") if payload.get("state") is not None else (payload.get("context") or "")
        questions = payload.get("questions")
        if not isinstance(questions, dict):
            raise HTTPException(status_code=400, detail="missing questions")
        answers = {qn: _solve_q(state, qs) for qn, qs in questions.items()}
        return {
            "model": payload.get("model") or "ablation",
            "answers": answers,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()

    for _ in range(50):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    _SERVER_STARTED_PORT = port
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"In-process JevBench server failed to start on port {port}")


# ── Unified Ablation Runner ───────────────────────────────────────────────────


class AblationRunner:
    """Stateful orchestrator for Jevma architecture & calibration ablations."""

    def __init__(self, cfg: AblationConfig | None = None):
        self.cfg = cfg or AblationConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        self.reports_dir = Path(self.cfg.reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.jevbench_dir = Path(self.cfg.jevbench_dir)

        random.seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)

        self.train_records: list[dict] = []
        self.val_records: list[dict] = []
        self.tokenizer: Any = None
        self.base_backbone: nn.Module | None = None
        self.base_head: DecisionHead | None = None
        self.hidden_size: int = 1536
        self.results: list[dict[str, Any]] = []
        self._cached_last_hidden: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def setup(self) -> "AblationRunner":
        """Load dataset slice, start in-process JevBench server, and load base L25 model."""
        print(f"Device: {self.device} | Dtype: {self.dtype} | Base model: {self.cfg.base_model_id}")
        _ensure_jevbench_server(self.cfg.bench_port)
        print(f"In-process JevBench server ready on http://127.0.0.1:{self.cfg.bench_port}")

        if not self.train_records:
            print(f"Loading {self.cfg.dataset_id} (train={self.cfg.train_samples:,}, val={self.cfg.val_samples:,})...")
            raw_ds = load_dataset(self.cfg.dataset_id, split="train")
            for row in raw_ds:
                norm = normalize_record(row)
                if norm is None:
                    continue
                split = deterministic_split(norm["context"])
                if split == "val" and len(self.val_records) < self.cfg.val_samples:
                    self.val_records.append(norm)
                elif split == "train" and len(self.train_records) < self.cfg.train_samples:
                    self.train_records.append(norm)
                if len(self.train_records) >= self.cfg.train_samples and len(self.val_records) >= self.cfg.val_samples:
                    break
            print(f"Loaded {len(self.train_records):,} train and {len(self.val_records):,} val records.")

        if self.base_backbone is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.base_model_id)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.base_backbone = load_backbone(
                self.cfg.base_model_id,
                torch_dtype=self.dtype,
                device_map={"": self.device},
                attn_implementation="sdpa",
            )
            self.base_backbone.eval()
            self.base_head = DecisionHead.from_pretrained(self.cfg.base_model_id, device=self.device).eval()
            self.hidden_size = resolve_hidden_size(self.base_backbone.config)
            n_layers = len(get_transformer_layers(self.base_backbone))
            print(f"Loaded {self.cfg.base_model_id} | hidden_size={self.hidden_size} | layers={n_layers}")
        return self

    def _measure_order_consistency(
        self,
        predict_fn: Callable[[str, Sequence[str], str | None], list[float]],
    ) -> dict[str, float]:
        subset = [r for r in self.val_records if len(r["choices"]) >= 2][: self.cfg.order_eval_samples]
        agree = 0
        l1_drifts: list[float] = []
        for r in subset:
            choices = r["choices"]
            k = len(choices)
            perm = list(reversed(range(k)))
            p_orig = predict_fn(r["context"], choices, r.get("question"))
            p_perm = predict_fn(r["context"], [choices[i] for i in perm], r.get("question"))
            p_unperm = [0.0] * k
            for new_i, orig_i in enumerate(perm):
                p_unperm[orig_i] = p_perm[new_i]
            if int(np.argmax(p_orig)) == int(np.argmax(p_unperm)):
                agree += 1
            l1_drifts.append(float(np.sum(np.abs(np.array(p_orig) - np.array(p_unperm)))))
        return {
            "order_agree": agree / max(len(subset), 1),
            "order_l1": float(np.mean(l1_drifts)) if l1_drifts else 0.0,
        }

    def benchmark(
        self,
        name: str,
        predict_fn: Callable[[str, Sequence[str], str | None], list[float]],
        splits: tuple[str, ...] = ("easy", "original", "hard"),
    ) -> dict[str, Any]:
        """Run official JevBench + option-order consistency and record results."""
        global _ACTIVE_PREDICT_FN
        _ACTIVE_PREDICT_FN = predict_fn

        env = {**os.environ, "TYPESAFE_API_KEY": "local-colab"}
        summaries: dict[str, dict] = {}
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)

        for split in splits:
            dpath = self.jevbench_dir / "datasets" / "public" / f"{split}.jsonl"
            run_dir = self.reports_dir / f"{safe_name}_{split}"
            shutil.rmtree(run_dir, ignore_errors=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jevbench.cli",
                    "run",
                    "--tasks",
                    str(dpath),
                    "--adapter",
                    "typesafe",
                    "--endpoint",
                    f"http://127.0.0.1:{self.cfg.bench_port}",
                    "--key-env",
                    "TYPESAFE_API_KEY",
                    "--model",
                    safe_name,
                    "--price-in-per-m",
                    "0",
                    "--price-out-per-m",
                    "0",
                    "--results",
                    str(run_dir / "results.jsonl"),
                    "--raw-dir",
                    str(run_dir / "raw"),
                    "--ledger",
                    str(run_dir / "ledger.jsonl"),
                    "--manifest",
                    str(run_dir / "manifest.json"),
                ],
                cwd=str(self.jevbench_dir),
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jevbench.cli",
                    "summarize",
                    "--tasks",
                    str(dpath),
                    "--results",
                    str(run_dir / "results.jsonl"),
                    "--public-export",
                    str(run_dir / "summary.json"),
                ],
                cwd=str(self.jevbench_dir),
                check=True,
                stdout=subprocess.DEVNULL,
            )
            summaries[split] = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

        order_stats = self._measure_order_consistency(predict_fn)
        row = {
            "variant": name,
            "easy_acc": round(summaries["easy"]["accuracy"] * 100, 2) if "easy" in summaries else None,
            "easy_ece": round(summaries["easy"]["ece"]["ece"], 4) if "easy" in summaries else None,
            "orig_acc": round(summaries["original"]["accuracy"] * 100, 2) if "original" in summaries else None,
            "orig_ece": round(summaries["original"]["ece"]["ece"], 4) if "original" in summaries else None,
            "orig_para": round((summaries["original"].get("paraphrase_consistency", {}).get("agreement") or 0.0) * 100, 1)
            if "original" in summaries
            else None,
            "hard_acc": round(summaries["hard"]["accuracy"] * 100, 2) if "hard" in summaries else None,
            "hard_brier": round(summaries["hard"]["brier_mean"], 4) if "hard" in summaries else None,
            "order_agree": round(order_stats["order_agree"] * 100, 1),
            "order_l1": round(order_stats["order_l1"], 4),
            "orig_p50_ms": round(summaries["original"]["latency"]["p50_s"] * 1000, 1) if "original" in summaries else None,
        }
        # Replace existing row with same variant name if re-run
        self.results = [r for r in self.results if r["variant"] != name]
        self.results.append(row)
        print(f"\n>>> [{name}]")
        import pandas as pd

        print(pd.DataFrame([row]).to_string(index=False))
        return row

    # ── Experiment 0: Baseline vs. Middle Truncation ──────────────────────────

    def run_exp0_truncation(self) -> list[dict[str, Any]]:
        assert self.base_backbone is not None and self.base_head is not None

        @torch.inference_mode()
        def predict_right1024(context: str, choices: Sequence[str], question: str | None = None) -> list[float]:
            prompt = format_decision_prompt(context=context, choices=choices, question=question, use_gemma_turns=True)
            enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            pooled = extract_last_token_hidden_state(
                self.base_backbone, enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
            )
            logits = self.base_head(pooled, num_choices=torch.tensor([len(choices)], device=self.device))
            return F.softmax(logits[:, : len(choices)], dim=-1)[0].cpu().tolist()

        @torch.inference_mode()
        def predict_middle2048(context: str, choices: Sequence[str], question: str | None = None) -> list[float]:
            ids = encode_middle_truncated(
                self.tokenizer,
                context,
                choices,
                question,
                max_length=self.cfg.max_length_eval,
                native_gemma4=self.cfg.use_native_gemma4_turns,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            pooled = extract_last_token_hidden_state(self.base_backbone, input_ids, torch.ones_like(input_ids))
            logits = self.base_head(pooled, num_choices=torch.tensor([len(choices)], device=self.device))
            return F.softmax(logits[:, : len(choices)], dim=-1)[0].cpu().tolist()

        r1 = self.benchmark("0a_baseline_right1024", predict_right1024)
        r2 = self.benchmark("0b_fix_middle2048", predict_middle2048)
        return [r1, r2]

    # ── Experiment 1: #3 Per-Prompt Learned Temperature Head ──────────────────

    @torch.inference_mode()
    def _get_cached_last_hidden(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cached_last_hidden is not None:
            return self._cached_last_hidden
        assert self.base_backbone is not None
        n = min(len(self.train_records), self.cfg.head_cache_samples)
        print(f"Caching frozen L25 last-token hidden states for {n:,} train rows...")
        all_h, all_p, all_n = [], [], []
        pad_id = self.tokenizer.pad_token_id
        for i in tqdm(range(0, n, 16), desc="Caching hidden"):
            batch = self.train_records[i : i + 16]
            seqs = [
                encode_middle_truncated(
                    self.tokenizer,
                    r["context"],
                    r["choices"],
                    r.get("question"),
                    max_length=self.cfg.max_length_train,
                    native_gemma4=self.cfg.use_native_gemma4_turns,
                )
                for r in batch
            ]
            max_l = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=self.device)
            mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=self.device)
            for bi, s in enumerate(seqs):
                ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                mask[bi, : len(s)] = 1
            h = extract_last_token_hidden_state(self.base_backbone, ids, mask).float().cpu()
            probs = torch.zeros((len(batch), 10), dtype=torch.float32)
            nums = torch.tensor([len(r["choices"]) for r in batch], dtype=torch.long)
            for bi, r in enumerate(batch):
                probs[bi, : len(r["probs"])] = torch.tensor(r["probs"], dtype=torch.float32)
            all_h.append(h)
            all_p.append(probs)
            all_n.append(nums)
        self._cached_last_hidden = (torch.cat(all_h), torch.cat(all_p), torch.cat(all_n))
        return self._cached_last_hidden

    def run_exp1_learned_temp(self) -> dict[str, Any]:
        assert self.base_backbone is not None and self.base_head is not None
        cached_h, cached_p, cached_n = self._get_cached_last_hidden()
        temp_head = LearnedTempDecisionHead(self.base_head, tau_min=self.cfg.tau_min, init_tau=1.0).to(self.device)
        opt = torch.optim.AdamW(temp_head.parameters(), lr=self.cfg.head_lr, weight_decay=0.01)

        temp_head.train()
        perm_idx = torch.arange(len(cached_h))
        for epoch in range(self.cfg.head_epochs):
            perm_idx = perm_idx[torch.randperm(len(perm_idx))]
            ep_loss = 0.0
            last_tau = 1.0
            for i in range(0, len(perm_idx), self.cfg.head_batch_size):
                idx = perm_idx[i : i + self.cfg.head_batch_size]
                hb, pb, nb = cached_h[idx].to(self.device), cached_p[idx].to(self.device), cached_n[idx].to(self.device)
                logits, tau = temp_head(hb, num_choices=nb)
                loss = masked_kl_distillation_loss(logits, pb, nb) + self.cfg.brier_weight * masked_brier_loss(
                    logits, pb, nb
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += loss.item() * len(idx)
                last_tau = float(tau.mean().item())
            print(f"[Exp 1] Epoch {epoch + 1}/{self.cfg.head_epochs} | loss={ep_loss / len(cached_h):.4f} | mean_tau={last_tau:.3f}")

        temp_head.eval()
        tau_traces: list[float] = []

        @torch.inference_mode()
        def predict_temp(context: str, choices: Sequence[str], question: str | None = None) -> list[float]:
            ids = encode_middle_truncated(
                self.tokenizer,
                context,
                choices,
                question,
                max_length=self.cfg.max_length_eval,
                native_gemma4=self.cfg.use_native_gemma4_turns,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            pooled = extract_last_token_hidden_state(self.base_backbone, input_ids, torch.ones_like(input_ids))
            logits, tau = temp_head(pooled, num_choices=torch.tensor([len(choices)], device=self.device))
            tau_traces.append(float(tau[0].item()))
            return F.softmax(logits[:, : len(choices)], dim=-1)[0].cpu().tolist()

        res = self.benchmark("1_learned_temp_head", predict_temp)
        print(f"Predicted tau across eval: min={min(tau_traces):.3f}, median={np.median(tau_traces):.3f}, max={max(tau_traces):.3f}")
        return res

    # ── Experiment 2: #1 Permutation-Equivariant Per-Option Head ──────────────

    def _collate_equiv(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        pad_id = self.tokenizer.pad_token_id
        bsz = len(batch)
        max_t = max(len(x["input_ids"]) for x in batch)
        max_k = max(x["num_choices"] for x in batch)

        input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_t), dtype=torch.long)
        opt_ends = torch.zeros((bsz, max_k), dtype=torch.long)
        opt_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
        probs = torch.zeros((bsz, max_k), dtype=torch.float32)
        dec_idx = torch.zeros((bsz,), dtype=torch.long)
        num_choices = torch.zeros((bsz,), dtype=torch.long)

        for i, x in enumerate(batch):
            t = len(x["input_ids"])
            k = x["num_choices"]
            input_ids[i, :t] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[i, :t] = 1
            opt_ends[i, :k] = torch.tensor(x["opt_ends"], dtype=torch.long)
            opt_mask[i, :k] = True
            probs[i, :k] = torch.tensor(x["probs"], dtype=torch.float32)
            dec_idx[i] = x["dec_idx"]
            num_choices[i] = k

        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "opt_ends": opt_ends,
            "opt_mask": opt_mask,
            "dec_idx": dec_idx,
            "target_probs": probs,
            "num_choices": num_choices,
        }

    def run_exp2_equivariant_head(self) -> dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()

        equiv_backbone = load_backbone(
            self.cfg.base_model_id, torch_dtype=self.dtype, device_map={"": self.device}, attn_implementation="sdpa"
        )
        equiv_head = EquivariantOptionHead(
            hidden_size=self.hidden_size,
            proj_dim=512,
            num_heads=4,
            use_learned_temp=self.cfg.equiv_use_learned_temp,
            tau_min=self.cfg.tau_min,
        ).to(self.device)

        loader = DataLoader(
            _EquivariantSpanDataset(
                self.train_records,
                self.tokenizer,
                max_length=self.cfg.max_length_train,
                native_gemma4=self.cfg.use_native_gemma4_turns,
                permute_choices=True,
            ),
            batch_size=self.cfg.lora_batch_size,
            shuffle=True,
            collate_fn=self._collate_equiv,
        )

        # Stage A: Frozen-backbone head warmup
        print(f"[Exp 2] Stage A: Head warmup ({self.cfg.equiv_warmup_steps} steps, backbone frozen)...")
        equiv_backbone.eval()
        for p in equiv_backbone.parameters():
            p.requires_grad_(False)

        opt_a = torch.optim.AdamW(equiv_head.parameters(), lr=5e-4, weight_decay=0.01)
        equiv_head.train()
        step_a = 0
        pbar_a = tqdm(total=self.cfg.equiv_warmup_steps, desc="Exp 2 Stage A")
        opt_a.zero_grad()
        while step_a < self.cfg.equiv_warmup_steps:
            for bi, batch in enumerate(loader):
                with torch.no_grad():
                    hidden = extract_full_hidden_states(
                        equiv_backbone, batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device)
                    )
                opt_h, dec_h = gather_option_and_decision_states(
                    hidden, batch["opt_ends"].to(self.device), batch["dec_idx"].to(self.device)
                )
                logits = equiv_head(opt_h, dec_h, batch["opt_mask"].to(self.device))
                loss = (
                    masked_kl_distillation_loss(logits, batch["target_probs"].to(self.device), batch["num_choices"].to(self.device))
                    + 0.25 * masked_brier_loss(logits, batch["target_probs"].to(self.device), batch["num_choices"].to(self.device))
                ) / self.cfg.lora_grad_accum
                loss.backward()
                if (bi + 1) % self.cfg.lora_grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(equiv_head.parameters(), 1.0)
                    opt_a.step()
                    opt_a.zero_grad()
                    step_a += 1
                    pbar_a.update(1)
                    pbar_a.set_postfix(loss=f"{loss.item() * self.cfg.lora_grad_accum:.4f}")
                    if step_a >= self.cfg.equiv_warmup_steps:
                        break
        pbar_a.close()

        # Stage B: Joint LoRA + EquivariantOptionHead
        print(f"[Exp 2] Stage B: Joint LoRA + EquivariantOptionHead ({self.cfg.lora_max_steps} steps)...")
        target_mods = resolve_lora_target_modules(
            equiv_backbone, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        equiv_backbone = get_peft_model(
            equiv_backbone,
            LoraConfig(
                r=self.cfg.lora_r,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                target_modules=target_mods,
                bias="none",
            ),
        )
        equiv_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        equiv_backbone.train()

        trainable_backbone = [p for p in equiv_backbone.parameters() if p.requires_grad]
        opt_b = torch.optim.AdamW(
            [
                {"params": trainable_backbone, "lr": self.cfg.lora_lr},
                {"params": equiv_head.parameters(), "lr": self.cfg.lora_lr * 2.0},
            ],
            weight_decay=0.01,
        )
        sched_b = get_cosine_schedule_with_warmup(
            opt_b,
            num_warmup_steps=max(20, self.cfg.lora_max_steps // 10),
            num_training_steps=self.cfg.lora_max_steps,
        )

        step_b = 0
        pbar_b = tqdm(total=self.cfg.lora_max_steps, desc="Exp 2 Stage B")
        opt_b.zero_grad()
        while step_b < self.cfg.lora_max_steps:
            for bi, batch in enumerate(loader):
                hidden = extract_full_hidden_states(
                    equiv_backbone, batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device)
                )
                opt_h, dec_h = gather_option_and_decision_states(
                    hidden, batch["opt_ends"].to(self.device), batch["dec_idx"].to(self.device)
                )
                logits = equiv_head(opt_h, dec_h, batch["opt_mask"].to(self.device))
                loss = (
                    masked_kl_distillation_loss(logits, batch["target_probs"].to(self.device), batch["num_choices"].to(self.device))
                    + 0.25 * masked_brier_loss(logits, batch["target_probs"].to(self.device), batch["num_choices"].to(self.device))
                ) / self.cfg.lora_grad_accum
                loss.backward()
                if (bi + 1) % self.cfg.lora_grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(list(equiv_head.parameters()) + trainable_backbone, 1.0)
                    opt_b.step()
                    sched_b.step()
                    opt_b.zero_grad()
                    step_b += 1
                    pbar_b.update(1)
                    pbar_b.set_postfix(loss=f"{loss.item() * self.cfg.lora_grad_accum:.4f}")
                    if step_b >= self.cfg.lora_max_steps:
                        break
        pbar_b.close()

        equiv_backbone.eval()
        equiv_head.eval()

        @torch.inference_mode()
        def predict_equiv(context: str, choices: Sequence[str], question: str | None = None) -> list[float]:
            ids, opt_ends, dec_idx = encode_with_option_spans(
                self.tokenizer,
                context,
                choices,
                question,
                max_length=self.cfg.max_length_eval,
                native_gemma4=self.cfg.use_native_gemma4_turns,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            hidden = extract_full_hidden_states(equiv_backbone, input_ids, torch.ones_like(input_ids))
            opt_h, dec_h = gather_option_and_decision_states(
                hidden,
                torch.tensor([opt_ends], dtype=torch.long, device=self.device),
                torch.tensor([dec_idx], dtype=torch.long, device=self.device),
            )
            opt_mask = torch.ones((1, len(choices)), dtype=torch.bool, device=self.device)
            logits = equiv_head(opt_h, dec_h, opt_mask)
            return F.softmax(logits, dim=-1)[0].cpu().tolist()

        res = self.benchmark("2_equivariant_option_head", predict_equiv)
        del equiv_backbone
        gc.collect()
        torch.cuda.empty_cache()
        return res

    # ── Experiment 3: #2 Latent Pause / Think Tokens ──────────────────────────

    def _collate_pause(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        pad_id = self.tokenizer.pad_token_id
        bsz = len(batch)
        max_t = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_t), dtype=torch.long)
        for i, x in enumerate(batch):
            t = len(x["input_ids"])
            input_ids[i, :t] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[i, :t] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "target_probs": torch.tensor([x["probs"] for x in batch], dtype=torch.float32),
            "num_choices": torch.tensor([x["num_choices"] for x in batch], dtype=torch.long),
        }

    def run_exp3_pause_tokens(self) -> dict[str, Any]:
        assert self.base_head is not None
        gc.collect()
        torch.cuda.empty_cache()

        pause_ids = resolve_pause_token_ids(self.tokenizer, self.cfg.num_pause_tokens)
        print(f"[Exp 3] Using {len(pause_ids)} fixed pause token IDs: {pause_ids}")

        pause_backbone = load_backbone(
            self.cfg.base_model_id, torch_dtype=self.dtype, device_map={"": self.device}, attn_implementation="sdpa"
        )
        pause_head = copy.deepcopy(self.base_head).to(self.device)

        target_mods = resolve_lora_target_modules(
            pause_backbone, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        pause_backbone = get_peft_model(
            pause_backbone,
            LoraConfig(
                r=self.cfg.lora_r,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                target_modules=target_mods,
                bias="none",
            ),
        )
        pause_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        pause_backbone.train()
        pause_head.train()

        loader = DataLoader(
            _PauseTokenDataset(
                self.train_records,
                self.tokenizer,
                max_length=self.cfg.max_length_train,
                pause_ids=pause_ids,
                native_gemma4=self.cfg.use_native_gemma4_turns,
            ),
            batch_size=self.cfg.lora_batch_size,
            shuffle=True,
            collate_fn=self._collate_pause,
        )
        trainable_backbone = [p for p in pause_backbone.parameters() if p.requires_grad]
        opt_p = torch.optim.AdamW(
            [
                {"params": trainable_backbone, "lr": self.cfg.lora_lr},
                {"params": pause_head.parameters(), "lr": self.cfg.lora_lr * 2.0},
            ],
            weight_decay=0.01,
        )
        sched_p = get_cosine_schedule_with_warmup(
            opt_p,
            num_warmup_steps=max(20, self.cfg.lora_max_steps // 10),
            num_training_steps=self.cfg.lora_max_steps,
        )

        step_p = 0
        pbar_p = tqdm(total=self.cfg.lora_max_steps, desc=f"Exp 3 (Pause x{len(pause_ids)})")
        opt_p.zero_grad()
        while step_p < self.cfg.lora_max_steps:
            for bi, batch in enumerate(loader):
                pooled = extract_last_token_hidden_state(
                    pause_backbone, batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device)
                )
                logits = pause_head(pooled, num_choices=batch["num_choices"].to(self.device))
                loss = (
                    masked_kl_distillation_loss(logits, batch["target_probs"].to(self.device), batch["num_choices"].to(self.device))
                    / self.cfg.lora_grad_accum
                )
                loss.backward()
                if (bi + 1) % self.cfg.lora_grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(list(pause_head.parameters()) + trainable_backbone, 1.0)
                    opt_p.step()
                    sched_p.step()
                    opt_p.zero_grad()
                    step_p += 1
                    pbar_p.update(1)
                    pbar_p.set_postfix(loss=f"{loss.item() * self.cfg.lora_grad_accum:.4f}")
                    if step_p >= self.cfg.lora_max_steps:
                        break
        pbar_p.close()

        pause_backbone.eval()
        pause_head.eval()

        @torch.inference_mode()
        def predict_pause(context: str, choices: Sequence[str], question: str | None = None) -> list[float]:
            ids = encode_middle_truncated(
                self.tokenizer,
                context,
                choices,
                question,
                max_length=self.cfg.max_length_eval,
                pause_token_ids=pause_ids,
                native_gemma4=self.cfg.use_native_gemma4_turns,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            pooled = extract_last_token_hidden_state(pause_backbone, input_ids, torch.ones_like(input_ids))
            logits = pause_head(pooled, num_choices=torch.tensor([len(choices)], device=self.device))
            return F.softmax(logits[:, : len(choices)], dim=-1)[0].cpu().tolist()

        res = self.benchmark(f"3_pause_tokens_x{len(pause_ids)}", predict_pause)
        del pause_backbone
        gc.collect()
        torch.cuda.empty_cache()
        return res

    # ── Experiment 4: #4 Multi-Layer Global-Attention Skip-Readout ────────────

    @torch.inference_mode()
    def _extract_multilayer_last_hidden(
        self,
        backbone: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_ids: list[int],
    ) -> torch.Tensor:
        layers = get_transformer_layers(backbone)
        captured: dict[int, torch.Tensor] = {}
        hooks = []

        bsz, seq_len = attention_mask.shape
        positions = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0).expand(bsz, -1)
        last_idx = (positions * attention_mask.long()).max(dim=1).values
        batch_idx = torch.arange(bsz, device=attention_mask.device)

        for lid in layer_ids:
            def _make_hook(idx_l: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[idx_l] = h[batch_idx, last_idx, :].detach().float()
                return _hook

            hooks.append(layers[lid].register_forward_hook(_make_hook(lid)))

        try:
            _ = extract_last_token_hidden_state(backbone, input_ids, attention_mask)
        finally:
            for h in hooks:
                h.remove()

        return torch.stack([captured[lid] for lid in layer_ids], dim=1)

    def run_exp4_skip_readout(self) -> dict[str, Any]:
        assert self.base_backbone is not None and self.base_head is not None
        layer_types = getattr(self.base_backbone.config, "layer_types", None) or getattr(
            getattr(self.base_backbone.config, "text_config", None), "layer_types", []
        )
        full_attn = [i for i, t in enumerate(layer_types) if t == "full_attention"]
        fusion_layers = full_attn[-3:] if len(full_attn) >= 3 else full_attn
        print(f"[Exp 4] Detected full_attention layers: {full_attn} -> Fusing: {fusion_layers}")

        n = min(len(self.train_records), self.cfg.head_cache_samples)
        all_mh, all_mp, all_mn = [], [], []
        pad_id = self.tokenizer.pad_token_id
        for i in tqdm(range(0, n, 16), desc="Caching skip-layers"):
            batch = self.train_records[i : i + 16]
            seqs = [
                encode_middle_truncated(
                    self.tokenizer,
                    r["context"],
                    r["choices"],
                    r.get("question"),
                    max_length=self.cfg.max_length_train,
                    native_gemma4=self.cfg.use_native_gemma4_turns,
                )
                for r in batch
            ]
            max_l = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=self.device)
            mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=self.device)
            for bi, s in enumerate(seqs):
                ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                mask[bi, : len(s)] = 1
            mh = self._extract_multilayer_last_hidden(self.base_backbone, ids, mask, fusion_layers).cpu()
            probs = torch.zeros((len(batch), 10), dtype=torch.float32)
            nums = torch.tensor([len(r["choices"]) for r in batch], dtype=torch.long)
            for bi, r in enumerate(batch):
                probs[bi, : len(r["probs"])] = torch.tensor(r["probs"], dtype=torch.float32)
            all_mh.append(mh)
            all_mp.append(probs)
            all_mn.append(nums)

        cached_mh, cached_mp, cached_mn = torch.cat(all_mh), torch.cat(all_mp), torch.cat(all_mn)
        skip_head = SkipReadoutDecisionHead(self.base_head, num_layers=len(fusion_layers)).to(self.device)
        opt_s = torch.optim.AdamW(skip_head.parameters(), lr=self.cfg.head_lr, weight_decay=0.01)

        skip_head.train()
        perm_idx = torch.arange(len(cached_mh))
        for epoch in range(self.cfg.head_epochs):
            perm_idx = perm_idx[torch.randperm(len(perm_idx))]
            ep_loss = 0.0
            for i in range(0, len(perm_idx), self.cfg.head_batch_size):
                idx = perm_idx[i : i + self.cfg.head_batch_size]
                logits = skip_head(cached_mh[idx].to(self.device), num_choices=cached_mn[idx].to(self.device))
                loss = masked_kl_distillation_loss(logits, cached_mp[idx].to(self.device), cached_mn[idx].to(self.device))
                opt_s.zero_grad()
                loss.backward()
                opt_s.step()
                ep_loss += loss.item() * len(idx)
            w_str = [round(x, 3) for x in F.softmax(skip_head.layer_logits, dim=0).detach().cpu().tolist()]
            print(f"[Exp 4] Epoch {epoch + 1}/{self.cfg.head_epochs} | loss={ep_loss / len(cached_mh):.4f} | weights({fusion_layers})={w_str}")

        skip_head.eval()

        @torch.inference_mode()
        def predict_skip(context: str, choices: Sequence[str], question: str | None = None) -> list[float]:
            ids = encode_middle_truncated(
                self.tokenizer,
                context,
                choices,
                question,
                max_length=self.cfg.max_length_eval,
                native_gemma4=self.cfg.use_native_gemma4_turns,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            mh = self._extract_multilayer_last_hidden(self.base_backbone, input_ids, torch.ones_like(input_ids), fusion_layers)
            logits = skip_head(mh, num_choices=torch.tensor([len(choices)], device=self.device))
            return F.softmax(logits[:, : len(choices)], dim=-1)[0].cpu().tolist()

        return self.benchmark(f"4_skip_readout_{'_'.join(map(str, fusion_layers))}", predict_skip)

    # ── Experiment 0c: Middle-Truncation @ 1024 (isolate length OOD vs truncation) ──

    def run_exp0c_middle1024(self) -> dict[str, Any]:
        """Quick zero-retrain check: middle-truncation at 1024 vs right-truncation at 1024 and middle at 2048."""
        assert self.base_backbone is not None and self.base_head is not None

        @torch.inference_mode()
        def predict_middle1024(context: str, choices: Sequence[str], question: str | None = None) -> list[float]:
            ids = encode_middle_truncated(
                self.tokenizer,
                context,
                choices,
                question,
                max_length=1024,
                native_gemma4=self.cfg.use_native_gemma4_turns,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            pooled = extract_last_token_hidden_state(self.base_backbone, input_ids, torch.ones_like(input_ids))
            logits = self.base_head(pooled, num_choices=torch.tensor([len(choices)], device=self.device))
            return F.softmax(logits[:, : len(choices)], dim=-1)[0].cpu().tolist()

        return self.benchmark("0c_fix_middle1024", predict_middle1024)

    # ── Experiment 5: Winner Combo A — Pause Tokens x6 + Option Permutation (Zero Export Friction) ──

    def run_exp5_combo_a_pause_perm(
        self,
        max_steps: int = 1800,
        eval_lengths: tuple[int, ...] = (1024, 2048),
        save_dir: str | None = None,
    ) -> list[dict[str, Any]]:
        """Combo A: Existing DecisionHead + 6 Pause Tokens + Random Option Permutation + Merged LoRA Eval."""
        assert self.base_head is not None
        gc.collect()
        torch.cuda.empty_cache()

        pause_ids = resolve_pause_token_ids(self.tokenizer, self.cfg.num_pause_tokens)
        print(f"[Combo A] Pause x{len(pause_ids)} + Option Permutation | steps={max_steps} | pause_ids={pause_ids}")

        backbone = load_backbone(
            self.cfg.base_model_id, torch_dtype=self.dtype, device_map={"": self.device}, attn_implementation="sdpa"
        )
        head = copy.deepcopy(self.base_head).to(self.device)

        target_mods = resolve_lora_target_modules(
            backbone, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        backbone = get_peft_model(
            backbone,
            LoraConfig(
                r=self.cfg.lora_r,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                target_modules=target_mods,
                bias="none",
            ),
        )
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone.train()
        head.train()

        loader = DataLoader(
            _PauseTokenDataset(
                self.train_records,
                self.tokenizer,
                max_length=self.cfg.max_length_train,
                pause_ids=pause_ids,
                native_gemma4=self.cfg.use_native_gemma4_turns,
                permute_choices=True,
            ),
            batch_size=self.cfg.lora_batch_size,
            shuffle=True,
            collate_fn=self._collate_pause,
        )
        trainable_backbone = [p for p in backbone.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            [
                {"params": trainable_backbone, "lr": self.cfg.lora_lr},
                {"params": head.parameters(), "lr": self.cfg.lora_lr * 2.0},
            ],
            weight_decay=0.01,
        )
        sched = get_cosine_schedule_with_warmup(
            opt, num_warmup_steps=max(40, max_steps // 10), num_training_steps=max_steps
        )

        step = 0
        pbar = tqdm(total=max_steps, desc=f"Combo A (Pause x{len(pause_ids)} + Perm)")
        opt.zero_grad()
        while step < max_steps:
            for bi, batch in enumerate(loader):
                pooled = extract_last_token_hidden_state(
                    backbone, batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device)
                )
                logits = head(pooled, num_choices=batch["num_choices"].to(self.device))
                loss = (
                    masked_kl_distillation_loss(logits, batch["target_probs"].to(self.device), batch["num_choices"].to(self.device))
                    / self.cfg.lora_grad_accum
                )
                loss.backward()
                if (bi + 1) % self.cfg.lora_grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(list(head.parameters()) + trainable_backbone, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    step += 1
                    pbar.update(1)
                    pbar.set_postfix(loss=f"{loss.item() * self.cfg.lora_grad_accum:.4f}")
                    if step >= max_steps:
                        break
        pbar.close()

        # Merge LoRA into base weights for true production latency
        backbone.eval()
        merged_backbone = backbone.merge_and_unload().eval()
        head.eval()

        if save_dir is not None:
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            merged_backbone.save_pretrained(out_dir)
            self.tokenizer.save_pretrained(out_dir)
            head.save_pretrained(out_dir)
            (out_dir / "pause_tokens.json").write_text(json.dumps({"pause_token_ids": pause_ids}, indent=2) + "\n")
            print(f"[Combo A] Saved merged checkpoint to {out_dir}")

        rows = []
        for max_len in eval_lengths:
            @torch.inference_mode()
            def _predict(context: str, choices: Sequence[str], question: str | None = None, _ml: int = max_len) -> list[float]:
                ids = encode_middle_truncated(
                    self.tokenizer,
                    context,
                    choices,
                    question,
                    max_length=_ml,
                    pause_token_ids=pause_ids,
                    native_gemma4=self.cfg.use_native_gemma4_turns,
                )
                input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                pooled = extract_last_token_hidden_state(merged_backbone, input_ids, torch.ones_like(input_ids))
                logits = head(pooled, num_choices=torch.tensor([len(choices)], device=self.device))
                return F.softmax(logits[:, : len(choices)], dim=-1)[0].cpu().tolist()

            rows.append(self.benchmark(f"5_comboA_pause_perm_{max_steps}s_len{max_len}", _predict))

        del merged_backbone, backbone
        gc.collect()
        torch.cuda.empty_cache()
        return rows

    # ── Experiment 6: Winner Combo B — Equivariant Option Head + Pause Tokens x6 ──

    def _ensure_train_records(self, min_samples: int) -> None:
        if len(self.train_records) >= min_samples:
            return
        print(f"Expanding training set from {len(self.train_records):,} to {min_samples:,} unique rows...")
        raw_ds = load_dataset(self.cfg.dataset_id, split="train")
        expanded: list[dict] = []
        for row in raw_ds:
            norm = normalize_record(row)
            if norm is None:
                continue
            if deterministic_split(norm["context"]) == "train":
                expanded.append(norm)
                if len(expanded) >= min_samples:
                    break
        self.train_records = expanded
        print(f"Training set ready: {len(self.train_records):,} unique rows.")

    def run_exp6_combo_b_equiv_pause(
        self,
        max_steps: int = 6000,
        warmup_steps: int = 300,
        train_samples: int | None = 200_000,
        batch_size: int = 8,
        grad_accum: int = 4,
        num_workers: int = 4,
        eval_lengths: tuple[int, ...] = (1024, 2048),
        save_dir: str = "/content/jevma_l25_v2_comboB",
        checkpoint_every: int = 1000,
        push_to_hub_repo: str | None = None,
        resume_from: str | None = None,
    ) -> list[dict[str, Any]]:
        """Combo B (L25-v2): EquivariantOptionHead + 6 Pause Tokens + Fast DataLoader + Checkpointing + HF Upload."""
        from huggingface_hub import HfApi, snapshot_download
        from peft import PeftModel
        from safetensors.torch import load_file, save_file

        if train_samples is not None:
            self._ensure_train_records(train_samples)

        # Offload base_backbone to CPU to free ~6.2 GB VRAM for larger batch_size on Colab L4
        offloaded_base = False
        if self.base_backbone is not None:
            self.base_backbone.to("cpu")
            offloaded_base = True
        gc.collect()
        torch.cuda.empty_cache()

        pause_ids = resolve_pause_token_ids(self.tokenizer, self.cfg.num_pause_tokens)
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = out_dir / "checkpoint"
        head_cfg_dict = {
            "hidden_size": self.hidden_size,
            "proj_dim": 512,
            "num_heads": 4,
            "use_learned_temp": self.cfg.equiv_use_learned_temp,
            "tau_min": self.cfg.tau_min,
            "pause_token_ids": pause_ids,
        }

        print(
            f"[Combo B / L25-v2] EquivariantHead + Pause x{len(pause_ids)} | "
            f"rows={len(self.train_records):,} | bs={batch_size}x{grad_accum}={batch_size * grad_accum} | "
            f"warmup={warmup_steps} | steps={max_steps} | save_dir={out_dir}"
        )

        backbone = load_backbone(
            self.cfg.base_model_id, torch_dtype=self.dtype, device_map={"": self.device}, attn_implementation="sdpa"
        )
        head = EquivariantOptionHead(
            hidden_size=self.hidden_size,
            proj_dim=512,
            num_heads=4,
            use_learned_temp=self.cfg.equiv_use_learned_temp,
            tau_min=self.cfg.tau_min,
        ).to(self.device)

        loader = DataLoader(
            _EquivariantSpanDataset(
                self.train_records,
                self.tokenizer,
                max_length=self.cfg.max_length_train,
                native_gemma4=self.cfg.use_native_gemma4_turns,
                permute_choices=True,
                pause_ids=pause_ids,
            ),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=_EquivCollator(self.tokenizer.pad_token_id),
        )

        hf_api = HfApi() if push_to_hub_repo else None
        if hf_api is not None and push_to_hub_repo:
            hf_api.create_repo(repo_id=push_to_hub_repo, exist_ok=True)
            print(f"[Combo B] Hugging Face Hub target ready: https://huggingface.co/{push_to_hub_repo}")

        start_step = 0
        resumed = False
        if resume_from:
            res_path = Path(resume_from)
            if not res_path.is_dir():
                res_path = Path(snapshot_download(repo_id=resume_from))
            if (res_path / "checkpoint").is_dir():
                res_path = res_path / "checkpoint"
            head_file = res_path / "equivariant_head.safetensors"
            if head_file.is_file():
                head.load_state_dict(load_file(str(head_file)), strict=True)
            if (res_path / "adapter_config.json").is_file():
                backbone = PeftModel.from_pretrained(backbone, str(res_path), is_trainable=True)
                resumed = True
            state_file = res_path / "training_state.json"
            if state_file.is_file():
                start_step = int(json.loads(state_file.read_text(encoding="utf-8")).get("step", 0))
            print(f"[Combo B] Resumed from {res_path} at step {start_step}/{max_steps}")

        if not resumed:
            # Stage A: Frozen-backbone head warmup
            backbone.eval()
            for p in backbone.parameters():
                p.requires_grad_(False)

            opt_a = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=0.01)
            head.train()
            step_a = 0
            pbar_a = tqdm(total=warmup_steps, desc="Combo B Stage A (Warmup)")
            opt_a.zero_grad()
            while step_a < warmup_steps:
                for bi, batch in enumerate(loader):
                    with torch.no_grad():
                        hidden = extract_full_hidden_states(
                            backbone,
                            batch["input_ids"].to(self.device, non_blocking=True),
                            batch["attention_mask"].to(self.device, non_blocking=True),
                        )
                    opt_h, dec_h = gather_option_and_decision_states(
                        hidden,
                        batch["opt_ends"].to(self.device, non_blocking=True),
                        batch["dec_idx"].to(self.device, non_blocking=True),
                    )
                    logits = head(opt_h, dec_h, batch["opt_mask"].to(self.device, non_blocking=True))
                    t_probs = batch["target_probs"].to(self.device, non_blocking=True)
                    n_ch = batch["num_choices"].to(self.device, non_blocking=True)
                    loss = (
                        masked_kl_distillation_loss(logits, t_probs, n_ch)
                        + 0.25 * masked_brier_loss(logits, t_probs, n_ch)
                    ) / grad_accum
                    loss.backward()
                    if (bi + 1) % grad_accum == 0:
                        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                        opt_a.step()
                        opt_a.zero_grad()
                        step_a += 1
                        pbar_a.update(1)
                        pbar_a.set_postfix(loss=f"{loss.item() * grad_accum:.4f}")
                        if step_a >= warmup_steps:
                            break
            pbar_a.close()

            target_mods = resolve_lora_target_modules(
                backbone, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            )
            backbone = get_peft_model(
                backbone,
                LoraConfig(
                    r=self.cfg.lora_r,
                    lora_alpha=self.cfg.lora_alpha,
                    lora_dropout=self.cfg.lora_dropout,
                    target_modules=target_mods,
                    bias="none",
                ),
            )

        if hasattr(backbone, "activation_checkpointing_enable"):
            backbone.activation_checkpointing_enable()
        else:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone.train()
        head.train()

        trainable_backbone = [p for p in backbone.parameters() if p.requires_grad]
        opt_b = torch.optim.AdamW(
            [
                {"params": trainable_backbone, "lr": self.cfg.lora_lr},
                {"params": head.parameters(), "lr": self.cfg.lora_lr * 2.0},
            ],
            weight_decay=0.01,
        )
        sched_b = get_cosine_schedule_with_warmup(
            opt_b, num_warmup_steps=max(40, max_steps // 10), num_training_steps=max_steps
        )
        for _ in range(start_step):
            sched_b.step()

        def _save_checkpoint(cur_step: int) -> None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            backbone.save_pretrained(ckpt_dir)
            state = {k: v.detach().cpu().float().contiguous() for k, v in head.state_dict().items()}
            save_file(state, str(ckpt_dir / "equivariant_head.safetensors"))
            (ckpt_dir / "equivariant_head_config.json").write_text(json.dumps(head_cfg_dict, indent=2) + "\n")
            (ckpt_dir / "training_state.json").write_text(json.dumps({"step": cur_step, "max_steps": max_steps}, indent=2) + "\n")
            print(f"\n[Combo B] Saved checkpoint at step {cur_step} -> {ckpt_dir}")
            if hf_api is not None and push_to_hub_repo:
                hf_api.upload_folder(
                    folder_path=str(ckpt_dir),
                    path_in_repo="checkpoint",
                    repo_id=push_to_hub_repo,
                    commit_message=f"Checkpoint step {cur_step}/{max_steps}",
                )
                print(f"[Combo B] Pushed checkpoint step {cur_step} to {push_to_hub_repo}/checkpoint")

        step_b = start_step
        pbar_b = tqdm(total=max_steps, initial=start_step, desc="Combo B Stage B (L25-v2)")
        opt_b.zero_grad()
        while step_b < max_steps:
            for bi, batch in enumerate(loader):
                hidden = extract_full_hidden_states(
                    backbone,
                    batch["input_ids"].to(self.device, non_blocking=True),
                    batch["attention_mask"].to(self.device, non_blocking=True),
                )
                opt_h, dec_h = gather_option_and_decision_states(
                    hidden,
                    batch["opt_ends"].to(self.device, non_blocking=True),
                    batch["dec_idx"].to(self.device, non_blocking=True),
                )
                logits = head(opt_h, dec_h, batch["opt_mask"].to(self.device, non_blocking=True))
                t_probs = batch["target_probs"].to(self.device, non_blocking=True)
                n_ch = batch["num_choices"].to(self.device, non_blocking=True)
                loss = (
                    masked_kl_distillation_loss(logits, t_probs, n_ch)
                    + 0.25 * masked_brier_loss(logits, t_probs, n_ch)
                ) / grad_accum
                loss.backward()
                if (bi + 1) % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(list(head.parameters()) + trainable_backbone, 1.0)
                    opt_b.step()
                    sched_b.step()
                    opt_b.zero_grad()
                    step_b += 1
                    pbar_b.update(1)
                    pbar_b.set_postfix(loss=f"{loss.item() * grad_accum:.4f}", lr=f"{sched_b.get_last_lr()[0]:.2e}")
                    if checkpoint_every > 0 and step_b % checkpoint_every == 0 and step_b < max_steps:
                        _save_checkpoint(step_b)
                    if step_b >= max_steps:
                        break
        pbar_b.close()

        # Merge LoRA into base weights for true production latency & final export
        backbone.eval()
        merged_backbone = backbone.merge_and_unload().eval()
        head.eval()

        merged_backbone.save_pretrained(out_dir)
        self.tokenizer.save_pretrained(out_dir)
        state = {k: v.detach().cpu().float().contiguous() for k, v in head.state_dict().items()}
        save_file(state, str(out_dir / "equivariant_head.safetensors"))
        (out_dir / "equivariant_head_config.json").write_text(json.dumps(head_cfg_dict, indent=2) + "\n")
        print(f"[Combo B] Saved final merged L25-v2 model to {out_dir}")

        rows = []
        for max_len in eval_lengths:
            @torch.inference_mode()
            def _predict(context: str, choices: Sequence[str], question: str | None = None, _ml: int = max_len) -> list[float]:
                ids, opt_ends, dec_idx = encode_with_option_spans(
                    self.tokenizer,
                    context,
                    choices,
                    question,
                    max_length=_ml,
                    pause_token_ids=pause_ids,
                    native_gemma4=self.cfg.use_native_gemma4_turns,
                )
                input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                hidden = extract_full_hidden_states(merged_backbone, input_ids, torch.ones_like(input_ids))
                opt_h, dec_h = gather_option_and_decision_states(
                    hidden,
                    torch.tensor([opt_ends], dtype=torch.long, device=self.device),
                    torch.tensor([dec_idx], dtype=torch.long, device=self.device),
                )
                opt_mask = torch.ones((1, len(choices)), dtype=torch.bool, device=self.device)
                logits = head(opt_h, dec_h, opt_mask)
                return F.softmax(logits, dim=-1)[0].cpu().tolist()

            rows.append(self.benchmark(f"6_comboB_L25v2_{max_steps}s_len{max_len}", _predict))

        (out_dir / "ablation_results.json").write_text(json.dumps(rows, indent=2) + "\n")

        if hf_api is not None and push_to_hub_repo:
            print(f"[Combo B] Uploading final merged L25-v2 model to {push_to_hub_repo} ...")
            hf_api.upload_folder(
                folder_path=str(out_dir),
                repo_id=push_to_hub_repo,
                ignore_patterns=["checkpoint/**"],
                commit_message=f"Upload merged L25-v2 (EquivariantHead + Pause x{len(pause_ids)}, {max_steps} steps)",
            )
            print(f"[Combo B] Published to https://huggingface.co/{push_to_hub_repo}")

        del merged_backbone, backbone
        gc.collect()
        torch.cuda.empty_cache()
        if offloaded_base and self.base_backbone is not None:
            self.base_backbone.to(self.device)
        return rows

    def summary(self):
        import pandas as pd

        df = pd.DataFrame(self.results)
        print(df.to_markdown(index=False))
        summary_path = self.reports_dir / "ablation_summary.json"
        summary_path.write_text(json.dumps(self.results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved summary to {summary_path}")
        return df
