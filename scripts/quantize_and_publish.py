#!/usr/bin/env python3
"""Create 4-bit NF4, 8-bit INT8, and LoRA model-family variants and publish them to Hugging Face Hub."""

from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer, BitsAndBytesConfig

from jevmma.modeling import DecisionHead, load_backbone


def build_variant_readme(
    variant_repo: str,
    base_repo: str,
    precision_label: str,
    quant_tag: str,
    description: str,
) -> str:
    return f"""---
language:
  - en
license: apache-2.0
base_model:
  - {base_repo}
datasets:
  - SargeDev/jev-distill-corpus-v3
library_name: transformers
pipeline_tag: text-classification
tags:
  - gemma4
  - gemma
  - decision-making
  - decision-model
  - probabilistic-reasoning
  - low-latency
  - jevbench
  - jev
  - {quant_tag}
---

# {variant_repo.split('/')[-1]} ({precision_label})

{description}

- **Parent Model:** [`{base_repo}`](https://huggingface.co/{base_repo})
- **Decision Head Precision:** `float32` (`decision_head.safetensors`, unquantized to preserve probability calibration)
- **License:** Apache 2.0

## Quickstart
```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("{variant_repo}")
result = model.decide(
    context="Primary database replica CPU hit 100% and connection pool is exhausted.",
    choices=[
        "Trigger immediate automated failover to standby replica",
        "Restart primary database daemon immediately",
        "Silence alerts for 15 minutes",
    ],
)
print(result)
```
"""


def export_quantized_variant(
    source_model_dir: Path,
    out_dir: Path,
    repo_root: Path,
    variant_repo: str,
    parent_hf_repo: str,
    bits: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if bits == 4:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        precision_label = "4-bit NF4 Quantized"
        quant_tag = "4-bit"
        desc = (
            f"Pre-quantized **4-bit NF4** (`bitsandbytes`) variant of `{parent_hf_repo}` for "
            "low-VRAM edge and workstation deployments, keeping the 2-layer MLP `DecisionHead` in full `float32`."
        )
    elif bits == 8:
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        precision_label = "8-bit INT8 Quantized"
        quant_tag = "8-bit"
        desc = (
            f"Pre-quantized **8-bit INT8** (`bitsandbytes`) variant of `{parent_hf_repo}`, "
            "balancing low memory footprint and near-bfloat16 fidelity with a full `float32` `DecisionHead`."
        )
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8.")

    print(f"\n[{bits}-bit] Loading merged model from {source_model_dir} with {bits}-bit quantization...")
    tokenizer = AutoTokenizer.from_pretrained(source_model_dir)
    backbone = load_backbone(
        str(source_model_dir),
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    print(f"[{bits}-bit] Saving quantized backbone & tokenizer to {out_dir}...")
    backbone.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    # Keep DecisionHead in full float32
    head = DecisionHead.from_pretrained(source_model_dir, device="cpu")
    head.save_pretrained(out_dir)

    # Copy companion SDK, Inference Endpoint handler, and License
    hf_sdk = repo_root / "hf_bundle" / "jevmma.py"
    if hf_sdk.is_file():
        shutil.copy2(hf_sdk, out_dir / "jevmma.py")
    for fname in ("handler.py", "LICENSE"):
        src = repo_root / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    readme = build_variant_readme(
        variant_repo=variant_repo,
        base_repo=parent_hf_repo,
        precision_label=precision_label,
        quant_tag=quant_tag,
        description=desc,
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    del backbone
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def export_lora_variant(
    adapter_dir: Path,
    out_dir: Path,
    repo_root: Path,
    variant_repo: str,
    base_model_id: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in adapter_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, out_dir / item.name)
    for fname in ("LICENSE",):
        src = repo_root / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    readme = build_variant_readme(
        variant_repo=variant_repo,
        base_repo=base_model_id,
        precision_label="PEFT LoRA Adapter + float32 DecisionHead",
        quant_tag="lora",
        description=(
            f"Lightweight PEFT LoRA adapter + `float32` `DecisionHead` trained on `{base_model_id}` "
            "for multi-tenant deployments sharing the base Gemma 4 E2B weights."
        ),
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def upload_to_hf(folder: Path, repo_id: str, private: bool = False) -> None:
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    print(f"Uploading {folder} -> https://huggingface.co/{repo_id} ...")
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {repo_id.split('/')[-1]}",
    )
    print(f"Published: https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged-dir", type=str, default="artifacts/jevma-4-E2B-it")
    parser.add_argument("--adapter-dir", type=str, default="checkpoints/phase3_consistency/final")
    parser.add_argument("--artifacts-root", type=str, default="artifacts")
    parser.add_argument("--base-hf-repo", type=str, default="p-hoep/jevma-4-E2B-it")
    parser.add_argument("--foundation-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--variants", nargs="+", default=["4bit", "8bit", "lora"], choices=["4bit", "8bit", "lora"])
    parser.add_argument("--upload", action="store_true", help="Upload exported variants to Hugging Face Hub")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    repo_root = Path(".")
    merged_dir = Path(args.merged_dir)
    adapter_dir = Path(args.adapter_dir)
    artifacts_root = Path(args.artifacts_root)

    if "4bit" in args.variants:
        repo_4bit = f"{args.base_hf_repo}-4bit"
        dir_4bit = artifacts_root / f"{merged_dir.name}-4bit"
        export_quantized_variant(merged_dir, dir_4bit, repo_root, repo_4bit, args.base_hf_repo, bits=4)
        if args.upload:
            upload_to_hf(dir_4bit, repo_4bit, private=args.private)

    if "8bit" in args.variants:
        repo_8bit = f"{args.base_hf_repo}-8bit"
        dir_8bit = artifacts_root / f"{merged_dir.name}-8bit"
        export_quantized_variant(merged_dir, dir_8bit, repo_root, repo_8bit, args.base_hf_repo, bits=8)
        if args.upload:
            upload_to_hf(dir_8bit, repo_8bit, private=args.private)

    if "lora" in args.variants and adapter_dir.is_dir():
        repo_lora = f"{args.base_hf_repo}-LoRA"
        dir_lora = artifacts_root / f"{merged_dir.name}-LoRA"
        export_lora_variant(adapter_dir, dir_lora, repo_root, repo_lora, args.foundation_model)
        if args.upload:
            upload_to_hf(dir_lora, repo_lora, private=args.private)

    print("\nAll requested variants exported cleanly!")


if __name__ == "__main__":
    main()
