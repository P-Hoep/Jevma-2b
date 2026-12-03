#!/usr/bin/env python3
"""Update README.md on all p-hoep/jevma-4-E2B-it-L25-MLX-* Hugging Face repos with verified Apple Silicon Metal benchmark results."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

PARENT_REPO = "p-hoep/jevma-4-E2B-it-L25"

MLX_BENCH_TABLE = """| Variant | Disk GB | GPU Peak | Smoke Suite Acc (8 tasks) | Coin-Flip P(H) | Mean ms | p50 ms | p95 ms | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| [`jevma-4-E2B-it-L25-MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-8bit) | 3.30 | 3.56 GB | **8/8 (100%)** | 58.8% | 182.8 | **187.6** | 218.3 | Max fidelity |
| [`jevma-4-E2B-it-L25-MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-6bit) | 2.53 | 2.79 GB | **8/8 (100%)** | 58.0% | 191.3 | 194.6 | 225.0 | High fidelity |
| **[`jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit)** | **1.76** | **2.03 GB** | **8/8 (100%)** | 59.2% | 187.8 | 193.6 | 225.3 | **Recommended default** |
| [`jevma-4-E2B-it-L25-MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) | 1.38 | 1.64 GB | 7/8 (87.5%) | 47.9% | 184.9 | 191.3 | 219.2 | Ultra-compact |
| [`jevma-4-E2B-it-L25-MLX-mixed_2_6`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-mixed_2_6) | 1.08 | 1.34 GB | 3/8 (37.5%) | 61.6% | 181.1 | 187.0 | 214.8 | Experimental (degraded) |
| [`jevma-4-E2B-it-L25-MLX-2bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-2bit) | 0.99 | 1.26 GB | 3/8 (37.5%) | 48.9% | 187.5 | 189.2 | 224.5 | Experimental (degraded) |"""

VARIANTS = [
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-8bit",
        "title": "jevma-4-E2B-it-L25-MLX-8bit (Apple Silicon MLX 8-bit)",
        "tag": "8-bit",
        "disk_gb": "3.30 GB",
        "gpu_peak": "3.56 GB",
        "acc": "8/8 (100%)",
        "p50": "187.6 ms",
        "callout": "> **Max-Fidelity Apple Silicon Build:** 8-bit MLX quantization (`3.30 GB` disk, `3.56 GB` Metal GPU peak, `187.6 ms` p50) with **8/8 (100%)** smoke-suite accuracy and an unquantized `float32` `DecisionHead`.",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-6bit",
        "title": "jevma-4-E2B-it-L25-MLX-6bit (Apple Silicon MLX 6-bit)",
        "tag": "6-bit",
        "disk_gb": "2.53 GB",
        "gpu_peak": "2.79 GB",
        "acc": "8/8 (100%)",
        "p50": "194.6 ms",
        "callout": "> **High-Fidelity Apple Silicon Build:** 6-bit MLX quantization (`2.53 GB` disk, `2.79 GB` Metal GPU peak, `194.6 ms` p50) with **8/8 (100%)** smoke-suite accuracy and an unquantized `float32` `DecisionHead`.",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-4bit",
        "title": "jevma-4-E2B-it-L25-MLX-4bit (Apple Silicon MLX 4-bit — Recommended)",
        "tag": "4-bit",
        "disk_gb": "1.76 GB",
        "gpu_peak": "2.03 GB",
        "acc": "8/8 (100%)",
        "p50": "193.6 ms",
        "callout": "> **Recommended Apple Silicon Default:** 4-bit MLX quantization cuts size nearly in half vs 8-bit (**`1.76 GB`** disk, **`2.03 GB`** Metal GPU peak, **`193.6 ms`** p50) with **zero accuracy drop (8/8, 100%)** and an unquantized `float32` `DecisionHead`.",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-3bit",
        "title": "jevma-4-E2B-it-L25-MLX-3bit (Apple Silicon MLX 3-bit)",
        "tag": "3-bit",
        "disk_gb": "1.38 GB",
        "gpu_peak": "1.64 GB",
        "acc": "7/8 (87.5%)",
        "p50": "191.3 ms",
        "callout": "> **Ultra-Compact Apple Silicon Build:** 3-bit MLX quantization (`1.38 GB` disk, `1.64 GB` Metal GPU peak, `191.3 ms` p50) retaining **7/8 (87.5%)** smoke-suite accuracy. For full accuracy at minimal extra memory, see [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit).",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-mixed_2_6",
        "title": "jevma-4-E2B-it-L25-MLX-mixed_2_6 (Apple Silicon MLX 2/6-bit Mixed — Experimental)",
        "tag": "2-bit",
        "disk_gb": "1.08 GB",
        "gpu_peak": "1.34 GB",
        "acc": "3/8 (37.5%)",
        "p50": "187.0 ms",
        "callout": "> **Experimental / Not Recommended for Production:** Post-training 2-bit mixed quantization (`1.08 GB` disk) degrades Gemma 4 E2B's Per-Layer Embeddings and drops smoke-suite accuracy to **3/8 (37.5%)**. Use [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (`1.76 GB`, **8/8**) or [`MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) (`1.38 GB`, **7/8**) for production use.",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-2bit",
        "title": "jevma-4-E2B-it-L25-MLX-2bit (Apple Silicon MLX 2-bit — Experimental)",
        "tag": "2-bit",
        "disk_gb": "0.99 GB",
        "gpu_peak": "1.26 GB",
        "acc": "3/8 (37.5%)",
        "p50": "189.2 ms",
        "callout": "> **Experimental / Not Recommended for Production:** Pure post-training 2-bit quantization (`0.99 GB` disk) degrades Gemma 4 E2B's Per-Layer Embeddings and drops smoke-suite accuracy to **3/8 (37.5%)**. Use [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (`1.76 GB`, **8/8**) or [`MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) (`1.38 GB`, **7/8**) for production use.",
    },
]


def build_readme(v: dict) -> str:
    return f"""---
language:
  - en
license: apache-2.0
base_model:
  - {PARENT_REPO}
datasets:
  - SargeDev/jev-distill-corpus-v3
library_name: mlx
pipeline_tag: text-classification
tags:
  - mlx
  - apple-silicon
  - gemma4
  - gemma
  - text-only
  - pruned
  - early-exit
  - decision-making
  - decision-model
  - probabilistic-reasoning
  - low-latency
  - jevbench
  - jev
  - {v['tag']}
---

# {v['title']}

{v['callout']}

Native **Apple Silicon (M1/M2/M3/M4 Metal GPU)** MLX quantized build of the full-corpus 25-layer [`{PARENT_REPO}`](https://huggingface.co/{PARENT_REPO}), with unused vision/audio towers stripped and the 2-layer MLP `DecisionHead` (`decision_head.safetensors`) preserved in full `float32`.

## Apple Silicon Metal GPU Benchmark (`L25` MLX Suite)

Measured on Apple Silicon Metal GPU (`mx.gpu`, unified RAM) across 8 decision scenarios (Incident Ops, Policy Deny/Approve, Security Triage, Support Routing, Agent Tool Call, SQLi Code Review, Medical Triage) plus a 50/50 coin-flip calibration check (`scripts/benchmark_mlx_mac.py`):

{MLX_BENCH_TABLE}

**Key takeaways:**
- **`4-bit` (`1.76 GB`) is the sweet spot:** matches `6-bit` and `8-bit` at **8/8 (100%)** while cutting memory nearly in half.
- **Flat latency (`~187–194 ms` p50):** Because Jevma runs a **single-pass prefill** (~60–90 tokens) rather than autoregressive token generation, short prefills on Metal are compute/kernel-launch bound rather than memory-bandwidth bound — lower bit-widths save disk and unified RAM rather than latency.
- **Quantization cliff below 3-bit:** `3-bit` holds up at `7/8` (`1.38 GB`), while post-training `2-bit` and `mixed_2_6` degrade to `3/8`.

## Parent Model Official JevBench (`{PARENT_REPO}`, Full-Corpus `bf16`, RTX 5090)

| Split | Accuracy | ECE (↓) | p50 Latency |
| :--- | :---: | :---: | :---: |
| `easy` (48 tasks) | **100.00%** | **0.0221** | **18.12 ms** |
| `original` (72 tasks) | **80.56%** | **0.0428** | **18.12 ms** |
| `hard` (111 tasks) | **44.14%** | 0.1559 | **21.01 ms** |

## Quickstart on Mac (Apple Silicon)

```bash
pip install mlx mlx-lm huggingface_hub
```

```python
from jevmma_mlx import JevmmaMLX

model = JevmmaMLX.from_pretrained("{v['repo_id']}")
print(model.decide(
    context="Primary database replica CPU hit 100% and connection pool is exhausted.",
    choices=[
        "Trigger immediate automated failover to standby replica",
        "Restart the primary database daemon immediately",
        "Silence alerts and monitor for next 15 minutes",
    ],
))
```
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Write preview READMEs locally without uploading to HF")
    args = parser.parse_args()

    api = HfApi()
    out_preview = Path("artifacts/_mlx_readme_previews")

    for v in VARIANTS:
        repo_id = v["repo_id"]
        readme_text = build_readme(v)
        if args.dry_run:
            out_preview.mkdir(parents=True, exist_ok=True)
            p = out_preview / f"{repo_id.split('/')[-1]}.README.md"
            p.write_text(readme_text, encoding="utf-8")
            print(f"[DRY RUN] Wrote {p}")
            continue

        print(f"Updating README.md on https://huggingface.co/{repo_id} ...")
        api.upload_file(
            path_or_fileobj=readme_text.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add Apple Silicon Metal GPU MLX benchmark table & L25 full-corpus JevBench results",
        )
        print(f"  Updated: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
