#!/usr/bin/env python3
"""Prune unused vision/audio towers & lm_head from Gemma 4 E2B, then export bf16, 8-bit, and 4-bit variants."""

from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

from jevmma.modeling import DecisionHead, JevmmaModel, load_backbone


def dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**3)


def copy_companion_files(repo_root: Path, out_dir: Path, readme_text: str | None = None) -> None:
    hf_sdk = repo_root / "hf_bundle" / "jevmma.py"
    if hf_sdk.is_file():
        shutil.copy2(hf_sdk, out_dir / "jevmma.py")
    for fname in ("handler.py", "LICENSE"):
        src = repo_root / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)
    if readme_text is not None:
        (out_dir / "README.md").write_text(readme_text, encoding="utf-8")
    else:
        card = repo_root / "docs" / "MODEL_CARD_TEMPLATE.md"
        if card.is_file():
            shutil.copy2(card, out_dir / "README.md")


def build_quant_readme(variant_repo: str, parent_repo: str, precision_label: str, quant_tag: str) -> str:
    return f"""---
language:
  - en
license: apache-2.0
base_model:
  - {parent_repo}
datasets:
  - SargeDev/jev-distill-corpus-v3
library_name: transformers
pipeline_tag: text-classification
tags:
  - gemma4
  - gemma
  - text-only
  - pruned
  - decision-making
  - decision-model
  - probabilistic-reasoning
  - low-latency
  - jevbench
  - jev
  - {quant_tag}
---

# {variant_repo.split('/')[-1]} ({precision_label}, Text-Only Pruned)

Lightweight **text-only pruned** ({precision_label}) variant of [`{parent_repo}`](https://huggingface.co/{parent_repo}).
Unused Gemma 4 vision/audio towers and the vocabulary `lm_head` have been stripped out, leaving only the 35-layer `Gemma4TextModel` decoder + full-precision `float32` `DecisionHead` (`decision_head.safetensors`).

## Quickstart
```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("{variant_repo}")
print(model.decide(
    context="Primary database replica CPU hit 100% and connection pool is exhausted.",
    choices=["Trigger automated failover", "Restart primary daemon", "Silence alerts"],
))
```
"""


def upload_folder(folder: Path, repo_id: str, private: bool = False) -> None:
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    print(f"Uploading {folder} -> https://huggingface.co/{repo_id} ...")
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload pruned {repo_id.split('/')[-1]}",
    )
    print(f"Published: https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged-dir", type=str, default="artifacts/jevma-4-E2B-it")
    parser.add_argument("--artifacts-root", type=str, default="artifacts")
    parser.add_argument("--base-hf-repo", type=str, default="p-hoep/jevma-4-E2B-it")
    parser.add_argument("--upload", action="store_true", help="Upload pruned bf16, 4bit, and 8bit repos to HF Hub")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    repo_root = Path(".")
    merged_dir = Path(args.merged_dir)
    artifacts_root = Path(args.artifacts_root)

    pruned_bf16_dir = artifacts_root / "jevma-4-E2B-it-pruned-bf16"
    pruned_8bit_dir = artifacts_root / "jevma-4-E2B-it-8bit"
    pruned_4bit_dir = artifacts_root / "jevma-4-E2B-it-4bit"

    # ------------------------------------------------------------------
    # 1. Prune vision/audio towers + lm_head -> pure Gemma4TextModel (bf16)
    # ------------------------------------------------------------------
    print(f"Loading merged multimodal model from {merged_dir}...")
    full_backbone = load_backbone(str(merged_dir), torch_dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(merged_dir)
    head = DecisionHead.from_pretrained(merged_dir, device="cpu")

    # Extract only the text decoder (Gemma4TextModel)
    if hasattr(full_backbone, "model") and hasattr(full_backbone.model, "language_model"):
        text_model = full_backbone.model.language_model
    elif hasattr(full_backbone, "language_model"):
        lm = full_backbone.language_model
        text_model = lm.model if hasattr(lm, "model") else lm
    else:
        raise ValueError("Could not locate inner language_model to prune.")

    # Quick parity check reference output before freeing full_backbone
    full_backbone.eval()
    full_head = DecisionHead.from_pretrained(merged_dir, device=next(full_backbone.parameters()).device).eval()
    full_model = JevmmaModel(full_backbone, full_head, tokenizer)
    parity_ctx = "API latency spiked from 25ms to 900ms during peak checkout traffic."
    parity_choices = ["Auto-scale compute nodes", "Ignore latency", "Shut down checkout"]
    ref_probs = full_model.decide(parity_ctx, parity_choices)["raw_probabilities"]

    pruned_bf16_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving text-only pruned Gemma4TextModel (bf16) to {pruned_bf16_dir}...")
    text_model.save_pretrained(pruned_bf16_dir, safe_serialization=True)
    tokenizer.save_pretrained(pruned_bf16_dir)
    head.save_pretrained(pruned_bf16_dir)
    copy_companion_files(repo_root, pruned_bf16_dir)

    del full_model, full_backbone, full_head, text_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Verify numerical parity between multimodal & pruned text-only model
    pruned_model = JevmmaModel.from_pretrained(str(pruned_bf16_dir))
    pruned_probs = pruned_model.decide(parity_ctx, parity_choices)["raw_probabilities"]
    max_diff = max(abs(a - b) for a, b in zip(ref_probs, pruned_probs))
    print(f"Parity check (multimodal vs text-only pruned): max probability diff = {max_diff:.6f}")
    assert max_diff < 1e-3, f"Parity check failed: diff={max_diff}"

    del pruned_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Quantize pruned text-only model -> 4-bit NF4 & 8-bit INT8
    # ------------------------------------------------------------------
    for bits, out_dir, label, tag, suffix in [
        (4, pruned_4bit_dir, "4-bit NF4 Quantized", "4-bit", "-4bit"),
        (8, pruned_8bit_dir, "8-bit INT8 Quantized", "8-bit", "-8bit"),
    ]:
        print(f"\nQuantizing pruned text-only model to {bits}-bit -> {out_dir}...")
        if bits == 4:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)

        q_backbone = AutoModel.from_pretrained(
            str(pruned_bf16_dir),
            dtype=torch.bfloat16,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        q_backbone.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)
        head.save_pretrained(out_dir)  # float32 head stays unquantized!
        copy_companion_files(
            repo_root,
            out_dir,
            readme_text=build_quant_readme(f"{args.base_hf_repo}{suffix}", args.base_hf_repo, label, tag),
        )
        del q_backbone
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 68)
    print("PRUNING & QUANTIZATION DISK SIZE SUMMARY")
    print("=" * 68)
    print(f"Original multimodal merged (bf16) : {dir_size_gb(merged_dir):.2f} GB")
    print(f"Pruned text-only (bf16)           : {dir_size_gb(pruned_bf16_dir):.2f} GB")
    print(f"Pruned text-only (8-bit INT8)     : {dir_size_gb(pruned_8bit_dir):.2f} GB")
    print(f"Pruned text-only (4-bit NF4)      : {dir_size_gb(pruned_4bit_dir):.2f} GB")
    print("=" * 68)

    if args.upload:
        upload_folder(pruned_bf16_dir, args.base_hf_repo, private=args.private)
        upload_folder(pruned_4bit_dir, f"{args.base_hf_repo}-4bit", private=args.private)
        upload_folder(pruned_8bit_dir, f"{args.base_hf_repo}-8bit", private=args.private)


if __name__ == "__main__":
    main()
