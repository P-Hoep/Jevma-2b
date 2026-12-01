"""Dataset loading, normalization, and metamorphic pair generation for jev-distill-corpus-v3."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from .prompting import format_decision_prompt

DEFAULT_DATASET_ID = "SargeDev/jev-distill-corpus-v3"


def normalize_record(raw: dict[str, Any], max_choices: int = 10) -> dict[str, Any] | None:
    """Normalize a raw row from jev-distill-corpus-v3 into a canonical decision sample.

    Handles both multi-option ('choice') and binary ('noul') schemas defensively.
    Returns None if the sample is malformed or outside [2, max_choices].
    """
    context = raw.get("state") or raw.get("context") or raw.get("prompt") or ""
    question = raw.get("question") or ""
    options = raw.get("options") or raw.get("choices")

    # Target probability extraction across possible corpus column conventions
    probs = raw.get("choice")
    if probs is None:
        probs = raw.get("probs") or raw.get("probabilities") or raw.get("target")
    if probs is None and raw.get("noul") is not None:
        probs = raw["noul"]
        if options is None:
            options = ["false", "true"]

    if options is None or probs is None:
        return None
    if not isinstance(options, (list, tuple)) or not isinstance(probs, (list, tuple)):
        return None
    if len(options) != len(probs):
        return None
    if not (2 <= len(options) <= max_choices):
        return None

    try:
        float_probs = [float(p) for p in probs]
    except (TypeError, ValueError):
        return None

    if any(p < 0.0 or p != p for p in float_probs):  # NaN or negative check
        return None
    total = sum(float_probs)
    if total <= 0.0:
        return None
    norm_probs = [p / total for p in float_probs]

    return {
        "context": str(context).strip(),
        "question": str(question).strip(),
        "choices": [str(c).strip() for c in options],
        "probs": norm_probs,
        "kind": str(raw.get("kind") or raw.get("type") or "choice"),
    }


def deterministic_split(context: str, val_ratio: float = 0.025, ood_ratio: float = 0.025) -> str:
    """Hash-bucket by context text so identical/paraphrased contexts stay in one split."""
    digest = hashlib.sha256(context.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(2**32)
    if bucket < ood_ratio:
        return "ood"
    if bucket < ood_ratio + val_ratio:
        return "val"
    return "train"


class JevDecisionDataset(Dataset):
    """PyTorch Dataset returning tokenized single-pass decision examples."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 512,
        max_choices: int = 10,
        key_style: str = "alpha",
    ):
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_choices = max_choices
        self.key_style = key_style

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        prompt = format_decision_prompt(
            context=rec["context"],
            choices=rec["choices"],
            question=rec.get("question"),
            key_style=self.key_style,
            use_gemma_turns=True,
        )
        encoded = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=True,
        )
        padded_probs = [0.0] * self.max_choices
        for i, p in enumerate(rec["probs"]):
            padded_probs[i] = p

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "target_probs": padded_probs,
            "num_choices": len(rec["choices"]),
        }


class MetamorphicPairDataset(Dataset):
    """Generates metamorphic pairs (permutation / key-renaming) for Stage 3 consistency alignment."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 512,
        max_choices: int = 10,
        seed: int = 42,
    ):
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_choices = max_choices
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        n = len(rec["choices"])
        perm = list(range(n))
        if n > 2:
            self.rng.shuffle(perm)
        elif self.rng.random() < 0.5:
            perm = [1, 0]

        alt_choices = [rec["choices"][i] for i in perm]
        alt_style = self.rng.choice(["alpha", "numeric", "index"])

        prompt_a = format_decision_prompt(
            context=rec["context"],
            choices=rec["choices"],
            question=rec.get("question"),
            key_style="alpha",
            use_gemma_turns=True,
        )
        prompt_b = format_decision_prompt(
            context=rec["context"],
            choices=alt_choices,
            question=rec.get("question"),
            key_style=alt_style,
            use_gemma_turns=True,
        )

        enc_a = self.tokenizer(prompt_a, truncation=True, max_length=self.max_length, add_special_tokens=True)
        enc_b = self.tokenizer(prompt_b, truncation=True, max_length=self.max_length, add_special_tokens=True)

        # Inverse permutation maps alt logits back into original option order
        inv_perm = list(range(self.max_choices))
        for new_pos, orig_pos in enumerate(perm):
            inv_perm[orig_pos] = new_pos

        padded_probs = [0.0] * self.max_choices
        for i, p in enumerate(rec["probs"]):
            padded_probs[i] = p

        return {
            "input_ids_a": enc_a["input_ids"],
            "attention_mask_a": enc_a["attention_mask"],
            "input_ids_b": enc_b["input_ids"],
            "attention_mask_b": enc_b["attention_mask"],
            "inv_perm": inv_perm,
            "target_probs": padded_probs,
            "num_choices": n,
        }


@dataclass
class DecisionDataCollator:
    pad_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask = [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "target_probs": torch.tensor([f["target_probs"] for f in features], dtype=torch.float32),
            "num_choices": torch.tensor([f["num_choices"] for f in features], dtype=torch.long),
        }


@dataclass
class MetamorphicPairCollator:
    pad_token_id: int

    def _pad(self, seqs: list[list[int]], pad_value: int) -> torch.Tensor:
        max_len = max(len(s) for s in seqs)
        return torch.tensor([s + [pad_value] * (max_len - len(s)) for s in seqs], dtype=torch.long)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return {
            "input_ids_a": self._pad([f["input_ids_a"] for f in features], self.pad_token_id),
            "attention_mask_a": self._pad([f["attention_mask_a"] for f in features], 0),
            "input_ids_b": self._pad([f["input_ids_b"] for f in features], self.pad_token_id),
            "attention_mask_b": self._pad([f["attention_mask_b"] for f in features], 0),
            "inv_perm": torch.tensor([f["inv_perm"] for f in features], dtype=torch.long),
            "target_probs": torch.tensor([f["target_probs"] for f in features], dtype=torch.float32),
            "num_choices": torch.tensor([f["num_choices"] for f in features], dtype=torch.long),
        }


def load_jev_splits(
    dataset_id: str = DEFAULT_DATASET_ID,
    max_samples: int | None = None,
    val_ratio: float = 0.025,
    ood_ratio: float = 0.025,
) -> dict[str, list[dict[str, Any]]]:
    """Load and split jev-distill-corpus-v3 into clean train/val/ood lists."""
    ds = load_dataset(dataset_id, split="train")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "ood": []}
    for row in ds:
        norm = normalize_record(row)
        if norm is None:
            continue
        bucket = deterministic_split(norm["context"], val_ratio=val_ratio, ood_ratio=ood_ratio)
        splits[bucket].append(norm)
    return splits
