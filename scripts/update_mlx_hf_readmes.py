#!/usr/bin/env python3
"""Update README.md on all p-hoep/jevma-4-E2B-it-L25-MLX-* Hugging Face repos with official Apple Silicon JevBench + Metal smoke results."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

PARENT_REPO = "p-hoep/jevma-4-E2B-it-L25"

OFFICIAL_MLX_JEVBENCH_TABLE = """| Variant | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier (↓) | `original` p50 ms | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **[`jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit)** | **1.76** | **100.00%** | 0.0423 | **80.56%** | 0.0723 | **88.9%** | **44.14%** | **0.6905** | **301.7 ms** | **Recommended default** |
| [`jevma-4-E2B-it-L25-MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-6bit) | 2.53 | **100.00%** | **0.0220** | **80.56%** | 0.0596 | 83.3% | 41.44% | 0.7670 | 320.5 ms | High fidelity |
| [`jevma-4-E2B-it-L25-MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-8bit) | 3.30 | **100.00%** | 0.0224 | **80.56%** | **0.0444** | 83.3% | 41.44% | 0.7861 | 453.1 ms | Max calibration (`original` ECE) |
| [`jevma-4-E2B-it-L25-MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) | 1.38 | 97.92% | 0.1598 | 72.22% | 0.1888 | 77.8% | 36.04% | 0.6868 | 284.5 ms | Ultra-compact |"""

SMOKE_BENCH_TABLE = """| Variant | Disk GB | GPU Peak | Smoke Suite Acc (8 tasks) | Coin-Flip P(H) | Mean ms | p50 ms | p95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`jevma-4-E2B-it-L25-MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-8bit) | 3.30 | 3.56 GB | **8/8 (100%)** | 58.8% | 182.8 | **187.6** | 218.3 |
| [`jevma-4-E2B-it-L25-MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-6bit) | 2.53 | 2.79 GB | **8/8 (100%)** | 58.0% | 191.3 | 194.6 | 225.0 |
| **[`jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit)** | **1.76** | **2.03 GB** | **8/8 (100%)** | 59.2% | 187.8 | 193.6 | 225.3 |
| [`jevma-4-E2B-it-L25-MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) | 1.38 | 1.64 GB | 7/8 (87.5%) | 47.9% | 184.9 | 191.3 | 219.2 |
| [`jevma-4-E2B-it-L25-MLX-mixed_2_6`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-mixed_2_6) | 1.08 | 1.34 GB | 3/8 (37.5%) | 61.6% | 181.1 | 187.0 | 214.8 |
| [`jevma-4-E2B-it-L25-MLX-2bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-2bit) | 0.99 | 1.26 GB | 3/8 (37.5%) | 48.9% | 187.5 | 189.2 | 224.5 |"""

VARIANTS = [
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-4bit",
        "title": "jevma-4-E2B-it-L25-MLX-4bit (Apple Silicon MLX 4-bit — Recommended)",
        "tag": "4-bit",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.0423, "orig_acc": 0.8056, "orig_ece": 0.0723, "hard_acc": 0.4414},
        "callout": "> **Recommended Apple Silicon Default (`1.76 GB`):** Matches full-precision RTX 5090 `bf16` on Official JevBench (**`easy 100.0%`**, **`original 80.56%`** with **`88.9%` paraphrase consistency**, **`hard 44.14%`** with **`0.6905` Brier**) at **`236–302 ms`** on an Apple M2 (`2.03 GB` peak GPU memory) with an unquantized `float32` `DecisionHead`.",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-6bit",
        "title": "jevma-4-E2B-it-L25-MLX-6bit (Apple Silicon MLX 6-bit)",
        "tag": "6-bit",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.0220, "orig_acc": 0.8056, "orig_ece": 0.0596, "hard_acc": 0.4144},
        "callout": "> **High-Fidelity Apple Silicon Build (`2.53 GB`):** Official JevBench **`easy 100.0%`** (`ECE 0.0220`), **`original 80.56%`** (`Brier 0.2503`, `ECE 0.0596`, `83.3%` paraphrase), **`hard 41.44%`** on Apple M2 (`2.79 GB` peak GPU memory).",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-8bit",
        "title": "jevma-4-E2B-it-L25-MLX-8bit (Apple Silicon MLX 8-bit)",
        "tag": "8-bit",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.0224, "orig_acc": 0.8056, "orig_ece": 0.0444, "hard_acc": 0.4144},
        "callout": "> **Max-Calibration Apple Silicon Build (`3.30 GB`):** Official JevBench **`easy 100.0%`** (`Brier 0.0080`, `ECE 0.0224`), **`original 80.56%`** (**`ECE 0.0444`**, `83.3%` paraphrase), **`hard 41.44%`** on Apple M2 (`3.56 GB` peak GPU memory).",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-3bit",
        "title": "jevma-4-E2B-it-L25-MLX-3bit (Apple Silicon MLX 3-bit)",
        "tag": "3-bit",
        "jb": {"easy_acc": 0.9792, "easy_ece": 0.1598, "orig_acc": 0.7222, "orig_ece": 0.1888, "hard_acc": 0.3604},
        "callout": "> **Ultra-Compact Apple Silicon Build (`1.38 GB`):** Official JevBench `easy 97.92%`, `original 72.22%`, `hard 36.04%` (`1.64 GB` peak GPU memory). For full accuracy at only +380 MB, use [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit).",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-mixed_2_6",
        "title": "jevma-4-E2B-it-L25-MLX-mixed_2_6 (Apple Silicon MLX 2/6-bit Mixed — Experimental)",
        "tag": "2-bit",
        "jb": None,
        "callout": "> **Experimental / Not Recommended for Production (`1.08 GB`):** Post-training 2-bit mixed quantization degrades Gemma 4 E2B's Per-Layer Embeddings (`3/8` smoke accuracy). Use [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (`1.76 GB`, **100% easy / 80.56% original / 44.14% hard**) instead.",
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-2bit",
        "title": "jevma-4-E2B-it-L25-MLX-2bit (Apple Silicon MLX 2-bit — Experimental)",
        "tag": "2-bit",
        "jb": None,
        "callout": "> **Experimental / Not Recommended for Production (`0.99 GB`):** Pure post-training 2-bit quantization degrades Gemma 4 E2B's Per-Layer Embeddings (`3/8` smoke accuracy). Use [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (`1.76 GB`, **100% easy / 80.56% original / 44.14% hard**) instead.",
    },
]


def build_model_index(v: dict) -> str:
    jb = v.get("jb")
    if not jb:
        return ""
    name = v["repo_id"].split("/")[-1]
    return f"""model-index:
  - name: {name}
    results:
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (easy, 48 tasks)
          type: jevbench-public-easy
        metrics:
          - name: Accuracy
            type: accuracy
            value: {jb['easy_acc']}
          - name: Expected Calibration Error (ECE)
            type: ece
            value: {jb['easy_ece']}
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (original, 72 tasks)
          type: jevbench-public-original
        metrics:
          - name: Accuracy
            type: accuracy
            value: {jb['orig_acc']}
          - name: Expected Calibration Error (ECE)
            type: ece
            value: {jb['orig_ece']}
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (hard, 111 tasks)
          type: jevbench-public-hard
        metrics:
          - name: Accuracy
            type: accuracy
            value: {jb['hard_acc']}
"""


def build_readme(v: dict) -> str:
    model_index = build_model_index(v)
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
{model_index}---

# {v['title']}

{v['callout']}

Native **Apple Silicon (M1/M2/M3/M4 Metal GPU)** MLX quantized build of the full-corpus 25-layer [`{PARENT_REPO}`](https://huggingface.co/{PARENT_REPO}), with unused vision/audio towers stripped and the 2-layer MLP `DecisionHead` (`decision_head.safetensors`) preserved in full `float32`.

## Official JevBench Results on Apple Silicon (M2, MLX 0.32.5)

Evaluated across all **231 official `fstandhartinger/jevbench` public tasks** (`easy` 48, `original` 72, `hard` 111; **0 failures / 100% strict schema validity**):

{OFFICIAL_MLX_JEVBENCH_TABLE}

**Highlights:**
- **`MLX-4bit` (`1.76 GB`) is the standout winner:** matches full-precision `bf16` on **`easy` (100.0%)**, **`original` (80.56%)**, and **`hard` (44.14%)**, achieves **`88.9%` paraphrase consistency** and **`0.6905` hard Brier**, and runs **~33% faster** than `MLX-8bit` on Apple M2 (`301.7 ms` vs `453.1 ms` on `original`, `1857.6 ms` vs `2619.0 ms` on `hard`).

## Apple Silicon Metal GPU Smoke & Memory Benchmark

{SMOKE_BENCH_TABLE}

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
            commit_message="Add official Apple Silicon M2 JevBench results & model-index metrics",
        )
        print(f"  Updated: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
