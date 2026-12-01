#!/usr/bin/env python3
"""Merge Phase 3 LoRA adapter into bfloat16 google/gemma-4-E2B-it and package HF release artifacts."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from jevmma.modeling import DecisionHead, load_backbone


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter-dir", type=str, default="checkpoints/phase3_consistency/final")
    parser.add_argument("--output-dir", type=str, default="artifacts/jevma-4-E2B-it")
    parser.add_argument("--repo-root", type=str, default=".")
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    out_dir = Path(args.output_dir)
    repo_root = Path(args.repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model {args.base_model} in bfloat16...")
    base_model = load_backbone(args.base_model, torch_dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)

    print(f"Merging LoRA weights from {adapter_dir}...")
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()

    print(f"Saving merged bfloat16 backbone & tokenizer to {out_dir}...")
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    print("Copying calibrated float32 DecisionHead...")
    head = DecisionHead.from_pretrained(adapter_dir, device="cpu")
    head.save_pretrained(out_dir)

    # Copy HF inference & documentation companion files
    hf_sdk = repo_root / "hf_bundle" / "jevmma.py"
    if hf_sdk.is_file():
        shutil.copy2(hf_sdk, out_dir / "jevmma.py")

    for fname in ("handler.py", "LICENSE"):
        src = repo_root / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    model_card = repo_root / "docs" / "MODEL_CARD_TEMPLATE.md"
    if model_card.is_file():
        shutil.copy2(model_card, out_dir / "README.md")

    print(f"Export complete! Release folder ready at: {out_dir}")


if __name__ == "__main__":
    main()
