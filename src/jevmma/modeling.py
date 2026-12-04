"""Core Jevmma architecture: Gemma 4 E2B backbone + calibrated float32 MLP DecisionHead."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer

from .prompting import PROMPT_FORMAT_VERSION, encode_with_option_spans, format_decision_prompt

HEAD_WEIGHTS_FILENAME = "decision_head.safetensors"
HEAD_CONFIG_FILENAME = "decision_head_config.json"
EQUIVARIANT_HEAD_WEIGHTS_FILENAME = "equivariant_head.safetensors"
EQUIVARIANT_HEAD_CONFIG_FILENAME = "equivariant_head_config.json"


@dataclass
class DecisionHeadConfig:
    hidden_size: int = 1536
    intermediate_size: int = 512
    max_choices: int = 10
    dropout: float = 0.1
    prompt_format_version: str = PROMPT_FORMAT_VERSION

    def save(self, save_dir: str | os.PathLike[str]) -> Path:
        path = Path(save_dir) / HEAD_CONFIG_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path_or_repo: str | os.PathLike[str]) -> "DecisionHeadConfig":
        local_path = Path(path_or_repo) / HEAD_CONFIG_FILENAME
        if local_path.is_file():
            data = json.loads(local_path.read_text(encoding="utf-8"))
            return cls(**data)
        downloaded = hf_hub_download(repo_id=str(path_or_repo), filename=HEAD_CONFIG_FILENAME)
        data = json.loads(Path(downloaded).read_text(encoding="utf-8"))
        return cls(**data)


class DecisionHead(nn.Module):
    """Two-layer float32 MLP head with dynamic logit masking for 2..10 choices."""

    def __init__(self, config: DecisionHeadConfig | None = None):
        super().__init__()
        self.config = config or DecisionHeadConfig()
        self.norm = nn.LayerNorm(self.config.hidden_size)
        self.dense = nn.Linear(self.config.hidden_size, self.config.intermediate_size)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.config.dropout)
        self.out_proj = nn.Linear(self.config.intermediate_size, self.config.max_choices)

    def forward(
        self,
        hidden_states: torch.Tensor,
        num_choices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project final hidden state to masked choice logits in float32.

        Args:
            hidden_states: Tensor of shape ``(batch_size, hidden_size)``.
            num_choices: Optional LongTensor of shape ``(batch_size,)`` with values in ``[2, max_choices]``.
        """
        x = hidden_states.float()
        h = self.drop(self.act(self.dense(self.norm(x))))
        logits = self.out_proj(h)
        if num_choices is not None:
            slots = torch.arange(self.config.max_choices, device=logits.device).unsqueeze(0)
            mask = slots >= num_choices.to(device=logits.device).unsqueeze(1)
            logits = logits.masked_fill(mask, -1e4)
        return logits

    def save_pretrained(self, save_dir: str | os.PathLike[str]) -> None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        self.config.save(save_path)
        state = {k: v.detach().cpu().float().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(save_path / HEAD_WEIGHTS_FILENAME))

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str | os.PathLike[str],
        device: str | torch.device = "cpu",
    ) -> "DecisionHead":
        local_dir = Path(path_or_repo)
        config = DecisionHeadConfig.load(path_or_repo)
        head = cls(config)
        local_weights = local_dir / HEAD_WEIGHTS_FILENAME
        weights_file = (
            str(local_weights)
            if local_weights.is_file()
            else hf_hub_download(repo_id=str(path_or_repo), filename=HEAD_WEIGHTS_FILENAME)
        )
        head.load_state_dict(load_file(weights_file), strict=True)
        return head.to(device=device, dtype=torch.float32)


@dataclass
class EquivariantHeadConfig:
    hidden_size: int = 1536
    proj_dim: int = 512
    num_heads: int = 4
    dropout: float = 0.1
    use_learned_temp: bool = True
    tau_min: float = 0.25
    pause_token_ids: list[int] = field(default_factory=list)
    prompt_format_version: str = "v2"

    def save(self, save_dir: str | os.PathLike[str]) -> Path:
        path = Path(save_dir) / EQUIVARIANT_HEAD_CONFIG_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path_or_repo: str | os.PathLike[str]) -> "EquivariantHeadConfig":
        local_path = Path(path_or_repo) / EQUIVARIANT_HEAD_CONFIG_FILENAME
        if local_path.is_file():
            data = json.loads(local_path.read_text(encoding="utf-8"))
        else:
            downloaded = hf_hub_download(repo_id=str(path_or_repo), filename=EQUIVARIANT_HEAD_CONFIG_FILENAME)
            data = json.loads(Path(downloaded).read_text(encoding="utf-8"))
        valid_fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid_fields})


class EquivariantOptionHead(nn.Module):
    """L25-v2 permutation-equivariant per-option head with cross-option attention + learned temperature."""

    def __init__(self, config: EquivariantHeadConfig | None = None):
        super().__init__()
        self.config = config or EquivariantHeadConfig()
        hidden_size = self.config.hidden_size
        proj_dim = self.config.proj_dim
        dropout = self.config.dropout

        self.use_learned_temp = self.config.use_learned_temp
        self.tau_min = self.config.tau_min

        self.opt_norm = nn.LayerNorm(hidden_size)
        self.dec_norm = nn.LayerNorm(hidden_size)
        self.cond_proj = nn.Linear(hidden_size * 2, proj_dim)
        self.dec_proj = nn.Linear(hidden_size, proj_dim)

        self.attn_norm = nn.LayerNorm(proj_dim)
        self.cross_opt_attn = nn.MultiheadAttention(proj_dim, self.config.num_heads, dropout=dropout, batch_first=True)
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

        if self.use_learned_temp:
            self.temp_proj = nn.Linear(proj_dim, 1)
            nn.init.zeros_(self.temp_proj.weight)
            nn.init.constant_(self.temp_proj.bias, math.log(math.expm1(max(1.0 - self.tau_min, 1e-4))))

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

    def save_pretrained(self, save_dir: str | os.PathLike[str]) -> None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        self.config.save(save_path)
        state = {k: v.detach().cpu().float().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(save_path / EQUIVARIANT_HEAD_WEIGHTS_FILENAME))

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str | os.PathLike[str],
        device: str | torch.device = "cpu",
    ) -> "EquivariantOptionHead":
        local_dir = Path(path_or_repo)
        config = EquivariantHeadConfig.load(path_or_repo)
        head = cls(config)
        local_weights = local_dir / EQUIVARIANT_HEAD_WEIGHTS_FILENAME
        weights_file = (
            str(local_weights)
            if local_weights.is_file()
            else hf_hub_download(repo_id=str(path_or_repo), filename=EQUIVARIANT_HEAD_WEIGHTS_FILENAME)
        )
        head.load_state_dict(load_file(weights_file), strict=True)
        return head.to(device=device, dtype=torch.float32)


def has_equivariant_head(path_or_repo: str | os.PathLike[str]) -> bool:
    """Return True if the local directory or HF repo contains an L25-v2 EquivariantOptionHead."""
    local_dir = Path(path_or_repo)
    if local_dir.is_dir():
        return (local_dir / EQUIVARIANT_HEAD_CONFIG_FILENAME).is_file()
    try:
        from huggingface_hub import file_exists

        return bool(file_exists(repo_id=str(path_or_repo), filename=EQUIVARIANT_HEAD_CONFIG_FILENAME))
    except Exception:
        try:
            hf_hub_download(repo_id=str(path_or_repo), filename=EQUIVARIANT_HEAD_CONFIG_FILENAME)
            return True
        except Exception:
            return False


def resolve_hidden_size(config: Any) -> int:
    """Resolve text hidden size for Gemma 4 multimodal or standard causal LM configs."""
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None and getattr(text_cfg, "hidden_size", None) is not None:
        return int(text_cfg.hidden_size)
    if getattr(config, "hidden_size", None) is not None:
        return int(config.hidden_size)
    raise ValueError("Unable to determine hidden_size from model config.")


def resolve_lora_target_modules(backbone: nn.Module, target_suffixes: Sequence[str]) -> list[str]:
    """Select only supported nn.Linear / Linear4bit modules inside the text language_model.

    Skips vision/audio towers (e.g. Gemma4ClippableLinear) and automatically unwraps
    `.linear` if a language_model projection uses a clippable wrapper.
    """
    named = dict(backbone.named_modules())
    has_lm = any("language_model" in name for name in named)
    suffix_set = set(target_suffixes)
    matched: list[str] = []

    for name, module in named.items():
        if has_lm and "language_model" not in name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in suffix_set:
            continue
        if isinstance(module, nn.Linear):
            matched.append(name)
        elif hasattr(module, "linear") and isinstance(module.linear, nn.Linear):
            matched.append(f"{name}.linear")

    if not matched:
        raise ValueError(
            f"No supported Linear LoRA target modules found for suffixes {list(target_suffixes)}."
        )
    return matched


def load_backbone(
    model_id_or_path: str,
    torch_dtype: torch.dtype = torch.bfloat16,
    quantization_config: Any = None,
    device_map: Any = "auto",
    attn_implementation: str | None = None,
) -> nn.Module:
    """Load Gemma 4 E2B (AutoModelForMultimodalLM) or fallback causal LM backbone."""
    cfg = AutoConfig.from_pretrained(model_id_or_path)
    kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": device_map,
    }
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation

    model_type = getattr(cfg, "model_type", "")
    archs = getattr(cfg, "architectures", None) or []
    if model_type == "gemma4_text" or any(a.endswith("TextModel") for a in archs):
        from transformers import AutoModel

        return AutoModel.from_pretrained(model_id_or_path, **kwargs)

    is_multimodal = model_type.startswith("gemma4") or hasattr(cfg, "text_config")
    if is_multimodal:
        try:
            from transformers import AutoModelForMultimodalLM

            return AutoModelForMultimodalLM.from_pretrained(model_id_or_path, **kwargs)
        except ImportError:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText.from_pretrained(model_id_or_path, **kwargs)

    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_id_or_path, **kwargs)


def extract_full_hidden_states(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Run a single forward pass and return full sequence hidden states ``(B, T, H)``."""
    target = backbone
    if hasattr(target, "base_model") and hasattr(target.base_model, "model"):
        inner = target.base_model.model
    else:
        inner = target

    if hasattr(inner, "model") and hasattr(inner.model, "language_model"):
        outputs = inner.model.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return outputs.last_hidden_state
    if hasattr(inner, "language_model"):
        lm = inner.language_model
        lm_core = lm.model if hasattr(lm, "model") else lm
        outputs = lm_core(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return outputs.last_hidden_state
    if hasattr(inner, "model"):
        outputs = inner.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return outputs.last_hidden_state

    outputs = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        return outputs.last_hidden_state
    outputs = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    return outputs.hidden_states[-1]


def gather_option_and_decision_states(
    hidden: torch.Tensor,
    opt_end_indices: torch.Tensor,
    decision_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-option end hidden states ``(B, K, H)`` and decision hidden state ``(B, H)``."""
    batch_size, k = opt_end_indices.shape
    hdim = hidden.size(-1)
    idx_exp = opt_end_indices.unsqueeze(-1).expand(batch_size, k, hdim)
    opt_h = torch.gather(hidden, dim=1, index=idx_exp)
    dec_h = hidden[torch.arange(batch_size, device=hidden.device), decision_indices, :]
    return opt_h, dec_h


def extract_last_token_hidden_state(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Run a single forward pass and gather the final non-padding token's hidden state."""
    hidden = extract_full_hidden_states(backbone, input_ids, attention_mask)
    batch_size, seq_len = attention_mask.shape
    positions = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0).expand(batch_size, -1)
    masked_positions = positions * attention_mask.long()
    last_idx = masked_positions.max(dim=1).values
    batch_indices = torch.arange(batch_size, device=hidden.device)
    return hidden[batch_indices, last_idx, :]


class JevmmaModel(nn.Module):
    """Unified single-pass Jev decision model supporting both v1 (DecisionHead) and v2 (EquivariantOptionHead)."""

    def __init__(
        self,
        backbone: nn.Module,
        decision_head: DecisionHead | EquivariantOptionHead,
        tokenizer: Any,
    ):
        super().__init__()
        self.backbone = backbone
        self.decision_head = decision_head
        self.tokenizer = tokenizer
        self.is_equivariant = isinstance(decision_head, EquivariantOptionHead)
        self.max_choices: int | None = None if self.is_equivariant else decision_head.config.max_choices

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_choices: torch.Tensor | None = None,
        opt_end_indices: torch.Tensor | None = None,
        opt_mask: torch.Tensor | None = None,
        decision_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.is_equivariant:
            assert opt_end_indices is not None and opt_mask is not None and decision_indices is not None
            hidden = extract_full_hidden_states(self.backbone, input_ids, attention_mask)
            opt_h, dec_h = gather_option_and_decision_states(hidden, opt_end_indices, decision_indices)
            return self.decision_head(opt_h, dec_h, opt_mask)
        pooled = extract_last_token_hidden_state(self.backbone, input_ids, attention_mask)
        return self.decision_head(pooled, num_choices=num_choices)

    @torch.inference_mode()
    def decide(
        self,
        context: str,
        choices: Sequence[str],
        question: str | None = None,
        key_style: str = "alpha",
        max_length: int | None = None,
    ) -> dict[str, Any]:
        """Run single-pass calibrated decision inference (2..10 choices for v1, unlimited for v2)."""
        t0 = time.perf_counter()
        device = next(self.decision_head.parameters()).device

        if self.is_equivariant:
            ml = max_length if max_length is not None else 2048
            pause_ids = getattr(self.decision_head.config, "pause_token_ids", None) or []
            ids, opt_ends, dec_idx = encode_with_option_spans(
                self.tokenizer,
                context=context,
                choices=choices,
                question=question,
                key_style=key_style,
                max_length=ml,
                pause_token_ids=pause_ids,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            opt_end_t = torch.tensor([opt_ends], dtype=torch.long, device=device)
            opt_mask_t = torch.ones((1, len(choices)), dtype=torch.bool, device=device)
            dec_idx_t = torch.tensor([dec_idx], dtype=torch.long, device=device)
            logits = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                opt_end_indices=opt_end_t,
                opt_mask=opt_mask_t,
                decision_indices=dec_idx_t,
            )
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        else:
            ml = max_length if max_length is not None else 1024
            prompt = format_decision_prompt(
                context=context,
                choices=choices,
                question=question,
                key_style=key_style,
                use_gemma_turns=True,
            )
            encoded = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=ml,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            num_choices = torch.tensor([len(choices)], dtype=torch.long, device=device)

            logits = self.forward(input_ids=input_ids, attention_mask=attention_mask, num_choices=num_choices)
            probs = torch.softmax(logits[:, : len(choices)], dim=-1)[0].cpu().tolist()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        return {
            "best_index": best_idx,
            "best_choice": choices[best_idx],
            "confidence": round(probs[best_idx] * 100.0, 2),
            "probabilities": {choice: round(p * 100.0, 2) for choice, p in zip(choices, probs)},
            "raw_probabilities": probs,
            "latency_ms": round(latency_ms, 2),
        }

    def save_pretrained(self, save_dir: str | os.PathLike[str]) -> None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        self.decision_head.save_pretrained(save_path)

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str = "p-hoep/jevma-4-E2B-it-L25-v2",
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: Any = "auto",
        quantization_config: Any = None,
        attn_implementation: str | None = "sdpa",
        compile_model: bool = False,
    ) -> "JevmmaModel":
        tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        backbone = load_backbone(
            model_id_or_path=model_id_or_path,
            torch_dtype=torch_dtype,
            quantization_config=quantization_config,
            device_map=device_map,
            attn_implementation=attn_implementation,
        )
        head_device = next(backbone.parameters()).device
        if has_equivariant_head(model_id_or_path):
            head: DecisionHead | EquivariantOptionHead = EquivariantOptionHead.from_pretrained(
                model_id_or_path, device=head_device
            )
        else:
            head = DecisionHead.from_pretrained(model_id_or_path, device=head_device)
        backbone.eval()
        head.eval()
        if compile_model and hasattr(torch, "compile"):
            backbone = torch.compile(backbone, mode="reduce-overhead")
            head = torch.compile(head, mode="reduce-overhead")
        return cls(backbone=backbone, decision_head=head, tokenizer=tokenizer)
