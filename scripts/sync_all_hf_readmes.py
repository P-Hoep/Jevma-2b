#!/usr/bin/env python3
"""Homogenize and publish consistent, publication-grade README.md cards across all 15 Jevma Hugging Face repos."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
LOGO_PATH = REPO_ROOT / "docs" / "assets" / "jevma_logo.png"

LINKS_BAR = (
    "[**Live Demo (HF Space)**](https://huggingface.co/spaces/p-hoep/jevma-playground) · "
    "[**Live Demo (Cloudflare)**](https://jevma-playground.pages.dev) · "
    "[**GitHub Repo**](https://github.com/P-Hoep/Jevmma-2b) · "
    "[**All Jevma Models**](https://huggingface.co/p-hoep)"
)

L25_JEVBENCH_TABLE = """| Variant / Hardware | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier (↓) | `original` p50 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`L25` `bf16`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25)** (RTX 5090) | 6.19 | **100.00%** | **0.0221** | **80.56%** | **0.0428** | — | **44.14%** | — | **18.1 ms** |
| **[`L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit)** (Apple M2) | **1.76** | **100.00%** | 0.0423 | **80.56%** | 0.0723 | **88.9%** | **44.14%** | **0.6905** | 301.7 ms |
| **[`L25-ONNX-Q4`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-ONNX-Q4)** (WebGPU / ORT) | **1.96** | **100.00%** | 0.0413 | 79.17% | 0.0463 | 86.1% | 42.34% | 0.7108 | 209.0 ms (CUDA) |
| [`L25-MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-6bit) (Apple M2) | 2.53 | **100.00%** | **0.0220** | **80.56%** | 0.0596 | 83.3% | 41.44% | 0.7670 | 320.5 ms |
| [`L25-MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-8bit) (Apple M2) | 3.30 | **100.00%** | 0.0224 | **80.56%** | 0.0444 | 83.3% | 41.44% | 0.7861 | 453.1 ms |
| [`L25-MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) (Apple M2) | 1.38 | 97.92% | 0.1598 | 72.22% | 0.1888 | 77.8% | 36.04% | 0.6868 | 284.5 ms |"""

L35_JEVBENCH_TABLE = """| Variant / Hardware | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier (↓) | `original` p50 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`L35` `bf16`](https://huggingface.co/p-hoep/jevma-4-E2B-it)** (Colab L4) | 8.65 | **100.00%** | 0.1285 | **81.94%** | 0.0988 | 77.8% | **41.44%** | 0.7299 | **73.0 ms** |
| [`L35` `8-bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-8bit) (Colab L4) | 6.91 | 97.92% | **0.1150** | **81.94%** | **0.0709** | 75.0% | **41.44%** | **0.7219** | 322.8 ms |
| [`L35` `4-bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-4bit) (Colab L4) | 6.06 | **100.00%** | 0.1438 | 77.78% | 0.1371 | 77.8% | 36.04% | 0.7566 | 117.8 ms |
| [`L35-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-MLX-4bit) (Mac Metal) | **2.46** | **100.00%** | 0.1629 | **81.94%** | 0.1507 | 77.8% | 39.64% | 0.7175 | 572.1 ms |
| [`L35-MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-MLX-8bit) (Mac Metal) | 4.61 | **100.00%** | 0.1290 | **81.94%** | 0.1004 | **80.6%** | 36.94% | 0.7591 | 1638.5 ms |"""

FAMILY_LINKS = """## Jevma Model Family

- **Recommended `L25` (25-layer, Full-Corpus):**
  - CUDA: [`p-hoep/jevma-4-E2B-it-L25`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25) (`bf16`, 6.19 GB, **18.1 ms** RTX 5090) · [`L25-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-8bit) · [`L25-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-4bit)
  - Apple Silicon MLX: **[`L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit)** (1.76 GB, recommended) · [`MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-6bit) · [`MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-8bit) · [`MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit)
  - Browser WebGPU: **[`L25-ONNX-Q4`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-ONNX-Q4)** (1.96 GB, runs in Chrome/Edge/Safari)
- **Original `L35` (35-layer, 150k slice):**
  - CUDA: [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it) (`bf16`, 8.65 GB) · [`8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-8bit) · [`4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-4bit)
  - Apple Silicon MLX: [`MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-MLX-4bit) (2.46 GB) · [`MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-MLX-8bit) (4.61 GB)"""

FOOTER = """## License & Attribution

- Released under the **Apache 2.0 License** (matching [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it)).
- Single-pass MLP decision-head methodology inspired by [`AnkitNayak-dev/QJev-1.5B`](https://github.com/AnkitNayak-dev/QJev-1.5B).
- Trained on [`SargeDev/jev-distill-corpus-v3`](https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3); evaluated on official [`fstandhartinger/jevbench`](https://github.com/fstandhartinger/jevbench)."""


def quickstart_for(runtime: str, repo_id: str) -> str:
    if runtime == "mlx":
        return f"""## Quickstart (Apple Silicon Mac)

```bash
pip install mlx mlx-lm huggingface_hub
```

```python
from jevmma_mlx import JevmmaMLX

model = JevmmaMLX.from_pretrained("{repo_id}")
print(model.decide(
    context="Production database primary replica CPU reached 100% and connection pool is exhausted.",
    choices=[
        "Trigger immediate automated failover to standby replica",
        "Restart the primary database daemon immediately",
        "Silence alerts and monitor for next 15 minutes",
    ],
))
```"""
    if runtime == "onnx":
        return f"""## Quickstart (Browser WebGPU via `onnxruntime-web`)

- **Model Graph:** `https://huggingface.co/{repo_id}/resolve/main/model.onnx`
- **External Weights:** `https://huggingface.co/{repo_id}/resolve/main/model.onnx.data`

```js
import * as ort from 'onnxruntime-web/webgpu';

const session = await ort.InferenceSession.create(
  'https://huggingface.co/{repo_id}/resolve/main/model.onnx',
  {{
    executionProviders: ['webgpu', 'wasm'],
    externalData: [{{
      path: 'model.onnx.data',
      data: 'https://huggingface.co/{repo_id}/resolve/main/model.onnx.data',
    }}],
  }},
);
```"""
    return f"""## Quickstart (Python / CUDA)

> **Note:** Jevma uses a custom `float32` 2-layer MLP decision head (`decision_head.safetensors`). Use the bundled `jevmma.py` loader or `serve.py` rather than generic `pipeline("text-classification")`.

```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("{repo_id}")
print(model.decide(
    context="Production database primary replica CPU reached 100% and connection pool is exhausted.",
    choices=[
        "Trigger immediate automated failover to standby replica",
        "Restart the primary database daemon immediately",
        "Silence alerts and monitor for next 15 minutes",
    ],
))
```

Or run the FastAPI microservice (with native `/v1/systemone` JevBench support):
```bash
python serve.py --model {repo_id} --port 8000
```"""


REPOS = [
    # --- L25 Full-Corpus Family ---
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25",
        "title": "Jevma-4-E2B-it-L25 (25-Layer Full-Corpus Flagship)",
        "family": "L25",
        "runtime": "pytorch",
        "library": "transformers",
        "base_model": "p-hoep/jevma-4-E2B-it",
        "extra_tags": ["early-exit", "bfloat16"],
        "callout": "> **Recommended CUDA Flagship (`6.19 GB` `bf16`):** 25 of 35 Gemma 4 E2B layers trained across the full `SargeDev/jev-distill-corpus-v3` corpus. Hits **`18.1 ms`** p50 on RTX 5090, **`100.0%` `easy`** (`ECE 0.0221`), **`80.56%` `original`** (`ECE 0.0428`), and **`44.14%` `hard`** on official JevBench.",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.0221, "orig_acc": 0.8056, "orig_ece": 0.0428, "hard_acc": 0.4414},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-ONNX-Q4",
        "title": "Jevma-4-E2B-it-L25-ONNX-Q4 (In-Browser WebGPU 4-bit)",
        "family": "L25",
        "runtime": "onnx",
        "library": "onnx",
        "base_model": "p-hoep/jevma-4-E2B-it-L25",
        "extra_tags": ["early-exit", "onnx", "webgpu", "browser", "4-bit", "quantized"],
        "callout": "> **In-Browser WebGPU Build (`1.96 GB`):** Unified single-pass ONNX graph (symmetric 4-bit `MatMulNBits` + `GatherBlockQuantized` with `float32` activations and unquantized `float32` `DecisionHead`). Scores **`100.0%` `easy`**, **`79.17%` `original`** (`ECE 0.0463`, `86.1%` paraphrase), and **`42.34%` `hard`** on official JevBench with 0 failures.",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.0413, "orig_acc": 0.7917, "orig_ece": 0.0463, "hard_acc": 0.4234},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-4bit",
        "title": "Jevma-4-E2B-it-L25-MLX-4bit (Apple Silicon MLX 4-bit — Recommended)",
        "family": "L25",
        "runtime": "mlx",
        "library": "mlx",
        "base_model": "p-hoep/jevma-4-E2B-it-L25",
        "extra_tags": ["early-exit", "mlx", "apple-silicon", "4-bit", "quantized"],
        "callout": "> **Recommended Apple Silicon Default (`1.76 GB`):** Matches full-precision RTX 5090 `bf16` on official JevBench (**`100.0%` `easy`**, **`80.56%` `original`** with **`88.9%` paraphrase**, **`44.14%` `hard`** with **`0.6905` Brier**) at `2.03 GB` peak Metal GPU memory.",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.0423, "orig_acc": 0.8056, "orig_ece": 0.0723, "hard_acc": 0.4414},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-6bit",
        "title": "Jevma-4-E2B-it-L25-MLX-6bit (Apple Silicon MLX 6-bit)",
        "family": "L25",
        "runtime": "mlx",
        "library": "mlx",
        "base_model": "p-hoep/jevma-4-E2B-it-L25",
        "extra_tags": ["early-exit", "mlx", "apple-silicon", "6-bit", "quantized"],
        "callout": "> **High-Fidelity Apple Silicon Build (`2.53 GB`):** Official JevBench **`100.0%` `easy`** (`ECE 0.0220`), **`80.56%` `original`** (`Brier 0.2503`, `83.3%` paraphrase), **`41.44%` `hard`** on Apple M2 (`2.79 GB` peak GPU memory).",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.0220, "orig_acc": 0.8056, "orig_ece": 0.0596, "hard_acc": 0.4144},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-8bit",
        "title": "Jevma-4-E2B-it-L25-MLX-8bit (Apple Silicon MLX 8-bit)",
        "family": "L25",
        "runtime": "mlx",
        "library": "mlx",
        "base_model": "p-hoep/jevma-4-E2B-it-L25",
        "extra_tags": ["early-exit", "mlx", "apple-silicon", "8-bit", "quantized"],
        "callout": "> **Max-Calibration Apple Silicon Build (`3.30 GB`):** Official JevBench **`100.0%` `easy`** (`Brier 0.0080`), **`80.56%` `original`** (**`ECE 0.0444`**, `83.3%` paraphrase), **`41.44%` `hard`** on Apple M2 (`3.56 GB` peak GPU memory).",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.0224, "orig_acc": 0.8056, "orig_ece": 0.0444, "hard_acc": 0.4144},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-3bit",
        "title": "Jevma-4-E2B-it-L25-MLX-3bit (Apple Silicon MLX 3-bit)",
        "family": "L25",
        "runtime": "mlx",
        "library": "mlx",
        "base_model": "p-hoep/jevma-4-E2B-it-L25",
        "extra_tags": ["early-exit", "mlx", "apple-silicon", "3-bit", "quantized"],
        "callout": "> **Ultra-Compact Apple Silicon Build (`1.38 GB`):** Official JevBench `97.92%` `easy`, `72.22%` `original`, `36.04%` `hard` (`1.64 GB` peak GPU memory). For full accuracy at only +380 MB, use [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit).",
        "jb": {"easy_acc": 0.9792, "easy_ece": 0.1598, "orig_acc": 0.7222, "orig_ece": 0.1888, "hard_acc": 0.3604},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-mixed_2_6",
        "title": "Jevma-4-E2B-it-L25-MLX-mixed_2_6 (Apple Silicon 2/6-bit — Experimental)",
        "family": "L25",
        "runtime": "mlx",
        "library": "mlx",
        "base_model": "p-hoep/jevma-4-E2B-it-L25",
        "extra_tags": ["early-exit", "mlx", "apple-silicon", "2-bit", "quantized", "experimental"],
        "callout": "> **Experimental / Not Recommended for Production (`1.08 GB`):** Post-training 2-bit mixed quantization degrades Gemma 4 E2B's Per-Layer Embeddings (`3/8` smoke accuracy). Use [`L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (`1.76 GB`, **100% / 80.56% / 44.14%**) instead.",
        "jb": None,
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-MLX-2bit",
        "title": "Jevma-4-E2B-it-L25-MLX-2bit (Apple Silicon 2-bit — Experimental)",
        "family": "L25",
        "runtime": "mlx",
        "library": "mlx",
        "base_model": "p-hoep/jevma-4-E2B-it-L25",
        "extra_tags": ["early-exit", "mlx", "apple-silicon", "2-bit", "quantized", "experimental"],
        "callout": "> **Experimental / Not Recommended for Production (`0.99 GB`):** Pure post-training 2-bit quantization degrades Gemma 4 E2B's Per-Layer Embeddings (`3/8` smoke accuracy). Use [`L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (`1.76 GB`, **100% / 80.56% / 44.14%**) instead.",
        "jb": None,
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-8bit",
        "title": "Jevma-4-E2B-it-L25-8bit (CUDA INT8 `bitsandbytes`)",
        "family": "L25",
        "runtime": "pytorch",
        "library": "transformers",
        "base_model": "p-hoep/jevma-4-E2B-it-L25",
        "extra_tags": ["early-exit", "bitsandbytes", "8-bit", "quantized"],
        "callout": "> **CUDA 8-bit Quantized `L25`:** `bitsandbytes` INT8 quantization of the full-corpus 25-layer [`p-hoep/jevma-4-E2B-it-L25`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25) with the 2-layer MLP `DecisionHead` preserved in full `float32`.",
        "jb": None,
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-4bit",
        "title": "Jevma-4-E2B-it-L25-4bit (CUDA NF4 `bitsandbytes`)",
        "family": "L25",
        "runtime": "pytorch",
        "library": "transformers",
        "base_model": "p-hoep/jevma-4-E2B-it-L25",
        "extra_tags": ["early-exit", "bitsandbytes", "4-bit", "nf4", "quantized"],
        "callout": "> **CUDA 4-bit NF4 Quantized `L25`:** `bitsandbytes` NF4 quantization of the full-corpus 25-layer [`p-hoep/jevma-4-E2B-it-L25`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25) with the 2-layer MLP `DecisionHead` preserved in full `float32`.",
        "jb": None,
    },
    # --- L35 Original 35-Layer Family ---
    {
        "repo_id": "p-hoep/jevma-4-E2B-it",
        "title": "Jevma-4-E2B-it (35-Layer Pruned Text-Only `bf16`)",
        "family": "L35",
        "runtime": "pytorch",
        "library": "transformers",
        "base_model": "google/gemma-4-E2B-it",
        "extra_tags": ["bfloat16"],
        "callout": "> **35-Layer Text-Only Pruned Model (`8.65 GB` `bf16`):** Stripped 1,411 unused vision/audio/`lm_head` tensors (`0.000000` parity diff). Scores **`100.0%` `easy`**, **`81.94%` `original`**, and **`41.44%` `hard`** on official JevBench (`73 ms` L4, **13.6× faster p95** than autoregressive Gemma 4 E2B). For our faster full-corpus 25-layer flagship (including `1.76 GB` MLX & `1.96 GB` WebGPU ONNX), see [`p-hoep/jevma-4-E2B-it-L25`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25).",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.1285, "orig_acc": 0.8194, "orig_ece": 0.0988, "hard_acc": 0.4144},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-8bit",
        "title": "Jevma-4-E2B-it-8bit (35-Layer CUDA INT8 `bitsandbytes`)",
        "family": "L35",
        "runtime": "pytorch",
        "library": "transformers",
        "base_model": "p-hoep/jevma-4-E2B-it",
        "extra_tags": ["bitsandbytes", "8-bit", "quantized"],
        "callout": "> **35-Layer CUDA INT8 (`6.91 GB` disk, `7.50 GB` VRAM):** Matches `bf16` on JevBench `original` (**`81.94%`**, best L35 ECE **`0.0709`**) and `hard` (**`41.44%`**) with unquantized `float32` `DecisionHead`.",
        "jb": {"easy_acc": 0.9792, "easy_ece": 0.1150, "orig_acc": 0.8194, "orig_ece": 0.0709, "hard_acc": 0.4144},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-4bit",
        "title": "Jevma-4-E2B-it-4bit (35-Layer CUDA NF4 `bitsandbytes`)",
        "family": "L35",
        "runtime": "pytorch",
        "library": "transformers",
        "base_model": "p-hoep/jevma-4-E2B-it",
        "extra_tags": ["bitsandbytes", "4-bit", "nf4", "quantized"],
        "callout": "> **35-Layer CUDA NF4 (`6.06 GB` disk, `6.46 GB` VRAM):** Official JevBench **`100.0%` `easy`**, `77.78%` `original` (`77.8%` paraphrase), `36.04%` `hard`, with best 1k held-out KL (`0.1197`) in the L35 family.",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.1438, "orig_acc": 0.7778, "orig_ece": 0.1371, "hard_acc": 0.3604},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-MLX-4bit",
        "title": "Jevma-4-E2B-it-MLX-4bit (35-Layer Apple Silicon MLX 4-bit)",
        "family": "L35",
        "runtime": "mlx",
        "library": "mlx",
        "base_model": "p-hoep/jevma-4-E2B-it",
        "extra_tags": ["mlx", "apple-silicon", "4-bit", "quantized"],
        "callout": "> **35-Layer Apple Silicon MLX 4-bit (`2.46 GB`):** Official JevBench **`100.0%` `easy`**, **`81.94%` `original`** (`77.8%` paraphrase), `39.64%` `hard` (`0.7175` Brier). For a smaller, 2× faster, higher-scoring Mac build, see [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (`1.76 GB`, `44.14%` hard).",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.1629, "orig_acc": 0.8194, "orig_ece": 0.1507, "hard_acc": 0.3964},
    },
    {
        "repo_id": "p-hoep/jevma-4-E2B-it-MLX-8bit",
        "title": "Jevma-4-E2B-it-MLX-8bit (35-Layer Apple Silicon MLX 8-bit)",
        "family": "L35",
        "runtime": "mlx",
        "library": "mlx",
        "base_model": "p-hoep/jevma-4-E2B-it",
        "extra_tags": ["mlx", "apple-silicon", "8-bit", "quantized"],
        "callout": "> **35-Layer Apple Silicon MLX 8-bit (`4.61 GB`):** Official JevBench **`100.0%` `easy`** (`0.0534` Brier), **`81.94%` `original`** (`0.2759` Brier, `80.6%` paraphrase), `36.94%` `hard`. Also see [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit).",
        "jb": {"easy_acc": 1.0, "easy_ece": 0.1290, "orig_acc": 0.8194, "orig_ece": 0.1004, "hard_acc": 0.3694},
    },
]


def build_model_index(repo_id: str, jb: dict | None) -> str:
    if not jb:
        return ""
    name = repo_id.split("/")[-1]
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


def build_card(spec: dict) -> str:
    base_tags = [
        "gemma4",
        "gemma",
        "text-only",
        "pruned",
        "decision-making",
        "decision-model",
        "probabilistic-reasoning",
        "low-latency",
        "jevbench",
        "jev",
    ]
    tags = []
    for t in base_tags + spec["extra_tags"]:
        if t not in tags:
            tags.append(t)
    tags_yaml = "\n".join(f"  - {t}" for t in tags)
    model_index = build_model_index(spec["repo_id"], spec["jb"])
    table = L25_JEVBENCH_TABLE if spec["family"] == "L25" else L35_JEVBENCH_TABLE
    family_label = "L25 Full-Corpus Family (25 Layers)" if spec["family"] == "L25" else "L35 Family (35 Layers)"

    return f"""---
language:
  - en
license: apache-2.0
base_model:
  - {spec['base_model']}
datasets:
  - SargeDev/jev-distill-corpus-v3
library_name: {spec['library']}
pipeline_tag: text-classification
tags:
{tags_yaml}
{model_index}---

<p align="center">
  <img src="./jevma_logo.png" alt="Jevma Logo" width="320" />
</p>

# {spec['title']}

<p align="center">{LINKS_BAR}</p>

{spec['callout']}

**Jevma** is a single-pass calibrated **Jev (System 1) probabilistic decision model** built by pruning Google's Apache 2.0 [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) to a text-only `Gemma4TextModel` decoder and attaching an unquantized `float32` 2-layer MLP `DecisionHead` (`1536 → 512 → 10`) with dynamic logit masking across 2–10 options.

## Official JevBench Results — {family_label}

Evaluated across all **231 official [`fstandhartinger/jevbench`](https://github.com/fstandhartinger/jevbench) public tasks** (`easy` 48, `original` 72, `hard` 111; **0 failures / 100% strict schema validity**):

{table}

{quickstart_for(spec['runtime'], spec['repo_id'])}

{FAMILY_LINKS}

{FOOTER}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Write preview cards locally without pushing to HF")
    args = parser.parse_args()

    api = HfApi()
    preview_dir = REPO_ROOT / "artifacts" / "_hf_card_previews"

    for spec in REPOS:
        repo_id = spec["repo_id"]
        card = build_card(spec)
        if args.dry_run:
            preview_dir.mkdir(parents=True, exist_ok=True)
            p = preview_dir / f"{repo_id.split('/')[-1]}.README.md"
            p.write_text(card, encoding="utf-8")
            print(f"[DRY] {p}")
            continue

        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=[CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8"))],
            commit_message="Homogenize Jevma Model Card (logo, JevBench tables, model-index, live demo & family links)",
        )
        print(f"[OK] https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
