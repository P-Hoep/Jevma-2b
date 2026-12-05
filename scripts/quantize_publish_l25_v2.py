#!/usr/bin/env python3
"""Quantize p-hoep/jevma-4-E2B-it-L25-v2 to CUDA 8-bit (INT8) & 4-bit (NF4) with float32 EquivariantOptionHead and publish to HF."""

from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

from jevmma.modeling import EquivariantOptionHead, JevmmaModel

REPO_ROOT = Path(__file__).resolve().parent.parent

SANITY_PROMPTS = [
    (
        "Primary database replica CPU hit 100% and connection pool is exhausted.",
        [
            "Trigger automated failover to standby replica",
            "Restart primary database daemon immediately",
            "Double connection pool limits without scaling",
            "Silence alerts for 15 minutes",
        ],
    ),
    (
        "Policy: refunds require a receipt and purchase within 30 days. Bought 12 days ago, no receipt.",
        ["false", "true"],
    ),
]


def dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**3)


def build_quant_readme(repo_id: str, base_repo: str, label: str, tag: str, disk_gb: float) -> str:
    return f"""---
language:
  - en
license: apache-2.0
base_model:
  - {base_repo}
datasets:
  - SargeDev/jev-distill-corpus-v3
tags:
  - jevma
  - gemma4
  - {tag}
  - bitsandbytes
  - system1
  - calibration
  - equivariant
---

# {repo_id.split("/")[-1]} ({label})

**{label}** (`bitsandbytes`) build of [`{base_repo}`](https://huggingface.co/{base_repo}) with an unquantized **`float32` `EquivariantOptionHead`** and 6 latent pause tokens.

- **Disk size:** `{disk_gb:.2f} GB`
- **Architecture:** 25-layer Gemma 4 E2B text backbone ({label}) + `float32` permutation-equivariant per-option head (`EquivariantOptionHead`) + 6 pause tokens + per-prompt learned temperature
- **Capabilities:** Unlimited choices, middle-truncated long contexts (`2048+` tokens), and single-pass calibrated probabilities

## Quickstart

```bash
pip install torch transformers bitsandbytes accelerate safetensors huggingface_hub
```

```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("{repo_id}")
result = model.decide(
    context="Primary database replica CPU hit 100% and connection pool is exhausted.",
    choices=[
        "Trigger automated failover to standby replica",
        "Restart primary database daemon immediately",
        "Silence alerts for 15 minutes",
    ],
)
print(result)
```

## License
Released under the **Apache 2.0 License**. Source code & benchmarks: [`P-Hoep/Jevma-2b`](https://github.com/P-Hoep/Jevma-2b).
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", type=str, default="p-hoep/jevma-4-E2B-it-L25-v2")
    parser.add_argument("--out-root", type=str, default="artifacts/cuda_quants_L25_v2")
    parser.add_argument("--upload", action="store_true", help="Upload -8bit and -4bit repos to Hugging Face Hub")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.source_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    head = EquivariantOptionHead.from_pretrained(args.source_model, device="cpu").eval()
    sdk_path = REPO_ROOT / "hf_bundle" / "jevmma.py"
    api = HfApi() if args.upload else None

    for bits, label, tag, suffix in [
        (8, "8-bit INT8 Quantized", "8-bit", "-8bit"),
        (4, "4-bit NF4 Quantized", "4-bit", "-4bit"),
    ]:
        target_repo = f"{args.source_model}{suffix}"
        out_dir = out_root / f"{args.source_model.split('/')[-1]}{suffix}"
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n>>> Quantizing {args.source_model} -> {bits}-bit ({label}) -> {out_dir}...")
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
            args.source_model,
            dtype=torch.bfloat16,
            quantization_config=bnb_cfg,
            device_map="auto",
        ).eval()

        # Quick sanity check before saving
        head_dev = next(q_backbone.parameters()).device
        test_model = JevmmaModel(backbone=q_backbone, decision_head=head.to(head_dev), tokenizer=tokenizer)
        for ctx, ch in SANITY_PROMPTS:
            res = test_model.decide(context=ctx, choices=ch)
            print(f"  [sanity {bits}bit] best='{res['best_choice']}' ({res['confidence']}%, {res['latency_ms']} ms)")

        q_backbone.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)
        head.cpu().save_pretrained(out_dir)  # float32 EquivariantOptionHead stays unquantized!
        if sdk_path.is_file():
            shutil.copy2(sdk_path, out_dir / "jevmma.py")

        disk_gb = dir_size_gb(out_dir)
        (out_dir / "README.md").write_text(
            build_quant_readme(target_repo, args.source_model, label, tag, disk_gb),
            encoding="utf-8",
        )
        print(f"Saved {label} to {out_dir} ({disk_gb:.2f} GB)")

        if api is not None:
            api.create_repo(repo_id=target_repo, exist_ok=True, private=args.private)
            api.upload_folder(
                folder_path=str(out_dir),
                repo_id=target_repo,
                commit_message=f"Upload {label} build of {args.source_model} ({disk_gb:.2f} GB, float32 EquivariantOptionHead)",
            )
            print(f"Published to https://huggingface.co/{target_repo}")

        del test_model, q_backbone
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
