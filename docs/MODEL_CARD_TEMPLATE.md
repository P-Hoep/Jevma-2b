---
language:
  - en
license: apache-2.0
base_model:
  - google/gemma-4-E2B-it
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
  - ai-agents
  - action-selection
  - probabilistic-reasoning
  - classification
  - low-latency
  - qlora
  - jevbench
  - jev
model-index:
  - name: jevma-4-E2B-it
    results:
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (original, 72 tasks)
          type: jevbench-public-original
        metrics:
          - name: Accuracy
            type: accuracy
            value: 0.8194
          - name: Expected Calibration Error (ECE)
            type: ece
            value: 0.0988
          - name: Brier Score
            type: brier
            value: 0.2788
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (easy, 48 tasks)
          type: jevbench-public-easy
        metrics:
          - name: Accuracy
            type: accuracy
            value: 1.0
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (hard, 111 tasks)
          type: jevbench-public-hard
        metrics:
          - name: Accuracy
            type: accuracy
            value: 0.4144
---

# Jevma-4-E2B-it — Single-Pass Probabilistic Decision Model on Gemma 4 E2B

`p-hoep/jevma-4-E2B-it` is a lightweight, single-pass **Jev (System 1) probabilistic decision model** built by modifying [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) with a calibrated 2-layer `float32` MLP `DecisionHead` and stripping out unused multimodal (vision/audio) towers and the vocabulary `lm_head`.

Instead of autoregressive token-by-token generation (which incurs high tail latency and frequent formatting failures), **Jevma-4-E2B-it** runs a **single forward pass** through the 35-layer `Gemma4TextModel` decoder (`hidden_size = 1536`) and produces a normalized, calibrated probability distribution across **2 to 10 candidate options** in **~69–73 ms** on a Colab L4 GPU (**13.6× faster p95 tail latency** than autoregressive `google/gemma-4-E2B-it`).

---

## Key Characteristics
- **Official JevBench Scores (`pruned-bf16`):** **100.00%** on `easy` (48/48), **81.94%** on `original` (`0.0988` ECE, `77.8%` paraphrase consistency), **41.44%** on `hard` (111/111), with **100.0% strict schema validity** across all 231 public tasks.
- **Single Forward Pass Execution:** ~69–73 ms median latency on L4 (13.6× faster p95 than autoregressive Gemma 4 E2B), with zero sampling variance.
- **100% Structured Output Guarantee:** Dynamic logit masking across 2–10 options eliminates JSON/regex parsing failures (vs. 10% parseable rate on base Gemma 4 E2B).
- **Text-Only Pruned Architecture:** Stripped 1,411 unused vision/audio/`lm_head` tensors (`1,951 → 540` tensors) with **0.000000** verified probability parity diff.
- **Native Precision:** Pruned `bfloat16` `Gemma4TextModel` backbone + unquantized `float32` `DecisionHead` (`decision_head.safetensors`).
- **Permissive License:** Pure **Apache 2.0** (inherited from `google/gemma-4-E2B-it`, no license gate).

---

## Model Family & Quantization Comparison

All variants share the exact same pruned `Gemma4TextModel` architecture (`540` tensors) and keep `decision_head.safetensors` in full **`float32`** to preserve probability calibration.

| Variant | Repository | Disk Size | Peak VRAM (L4) | Val Top-1 (1k) | Val KL (↓) | Val L1 (↓) | Val ECE (↓) | p50 Latency | Recommended Use Case |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pruned `bf16` (Flagship)** | [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it) | 8.65 GB | 9.05 GB | **75.00%** | 0.1323 | 0.2613 | 0.1089 | **68.93 ms** | Fastest CUDA latency & highest top-1 accuracy |
| **Pruned `8-bit` (INT8)** | [`p-hoep/jevma-4-E2B-it-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-8bit) | 6.91 GB | 7.50 GB | 74.50% | 0.1341 | 0.2640 | 0.1067 | 318.33 ms | Matches `bf16` on JevBench `original`/`hard` with best JevBench ECE (`0.0709`) |
| **Pruned `4-bit` (NF4)** | [`p-hoep/jevma-4-E2B-it-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-4bit) | **6.06 GB** | **6.46 GB** | 73.40% | **0.1197** | **0.2473** | **0.1038** | 113.10 ms | Lowest VRAM & best held-out distillation KL/ECE |
| **Apple Silicon MLX 4-bit** | [`p-hoep/jevma-4-E2B-it-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-MLX-4bit) | **2.46 GB** | ~2.7 GB | — | — | — | — | ~306 ms (Mac) | Native macOS (M1/M2/M3/M4) Metal GPU inference |
| **Apple Silicon MLX 8-bit** | [`p-hoep/jevma-4-E2B-it-MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-MLX-8bit) | 4.61 GB | ~4.9 GB | — | — | — | — | — | Higher-precision macOS Metal GPU inference |

---

## Official Benchmarks

### 1. Official JevBench Public Suite ([`fstandhartinger/jevbench`](https://github.com/fstandhartinger/jevbench), `typesafe` `/v1/systemone` adapter, Colab L4)

All 693 trials across all 3 variants completed with **0 failures** and **100.0% strict schema validity**.

| Variant / Split | Tasks | Accuracy | Brier (↓) | ECE (↓) | Strict Valid | Paraphrase | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pruned-bf16` / `easy`** | 48 | **100.00%** | **0.0534** | 0.1285 | 100.0% | — | **73.31 ms** |
| **`pruned-bf16` / `original`** | 72 | **81.94%** | **0.2788** | 0.0988 | 100.0% | **77.8%** | **72.98 ms** |
| **`pruned-bf16` / `hard`** | 111 | **41.44%** | 0.7299 | 0.1696 | 100.0% | — | **88.82 ms** |
| **`pruned-8bit` / `easy`** | 48 | 97.92% | 0.0561 | **0.1150** | 100.0% | — | 328.07 ms |
| **`pruned-8bit` / `original`** | 72 | **81.94%** | 0.2822 | **0.0709** | 100.0% | 75.0% | 322.81 ms |
| **`pruned-8bit` / `hard`** | 111 | **41.44%** | **0.7219** | **0.1608** | 100.0% | — | 346.76 ms |
| **`pruned-4bit` / `easy`** | 48 | **100.00%** | 0.0574 | 0.1438 | 100.0% | — | 119.02 ms |
| **`pruned-4bit` / `original`** | 72 | 77.78% | 0.3317 | 0.1371 | 100.0% | **77.8%** | 117.78 ms |
| **`pruned-4bit` / `hard`** | 111 | 36.04% | 0.7566 | 0.2025 | 100.0% | — | 136.08 ms |
| **`MLX-4bit` / `easy` (Mac, 2.46 GB)** | 48 | **100.00%** | 0.0751 | 0.1629 | 100.0% | — | 408.11 ms |
| **`MLX-4bit` / `original` (Mac, 2.46 GB)** | 72 | **81.94%** | 0.3062 | 0.1507 | 100.0% | **77.8%** | 572.14 ms |
| **`MLX-4bit` / `hard` (Mac, 2.46 GB)** | 111 | 39.64% | **0.7175** | 0.1777 | 100.0% | — | 3,065.68 ms |
| **`MLX-8bit` / `easy` (Mac, 4.61 GB)** | 48 | **100.00%** | **0.0534** | 0.1290 | 100.0% | — | 972.14 ms |
| **`MLX-8bit` / `original` (Mac, 4.61 GB)** | 72 | **81.94%** | **0.2759** | 0.1004 | 100.0% | **80.6%** | 1,638.46 ms |
| **`MLX-8bit` / `hard` (Mac, 4.61 GB)** | 111 | 36.94% | 0.7591 | 0.2515 | 100.0% | — | 5,175.99 ms |

### 2. Head-to-Head vs. Base `google/gemma-4-E2B-it` (50 held-out samples, Colab L4)

| Metric | Base `google/gemma-4-E2B-it` (Autoregressive) | `p-hoep/jevma-4-E2B-it` (Single-Pass) |
| :--- | :---: | :---: |
| **Top-1 Accuracy** | 6.00% | **70.00%** (**11.7× higher**) |
| **Parseable / Valid Output** | 10.00% | **100.00% (native)** |
| **Median Latency (p50)** | 80.69 ms | **68.85 ms** |
| **Tail Latency (p95)** | 1,112.92 ms | **82.07 ms** (**13.6× faster**) |
| **Throughput** | 12.39 dec/s | **14.52 dec/s** |

---

## Custom Inference & Loading

> **Inference Notice:** `jevma-4-E2B-it` uses a custom 2-layer `float32` MLP decision head (`decision_head.safetensors`). Standard `pipeline("text-classification")` will not automatically bind the decision head weights. Use the bundled `jevmma.py` loader or `handler.py` for Hugging Face Inference Endpoints.

### Option A: Single-Line SDK (`jevmma.py`)
```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("p-hoep/jevma-4-E2B-it")
result = model.decide(
    context="Production database primary replica CPU reached 100% and connection pool is exhausted.",
    choices=[
        "Trigger immediate automated failover to standby replica",
        "Restart the primary database daemon immediately",
        "Double connection pool limits without scaling compute",
        "Silence alerts and monitor for next 15 minutes",
    ],
)

print(f"Recommended Action: {result['best_choice']} ({result['confidence']}%)")
for choice, prob in result["probabilities"].items():
    print(f"  [{prob:5.2f}%]  {choice}")
```

### Option B: FastAPI Microservice (`serve.py`)
```bash
python serve.py --model p-hoep/jevma-4-E2B-it --port 8000
```
Endpoints:
- `POST /v1/decide` — Direct decision endpoint returning calibrated probabilities.
- `POST /v1/systemone` — Official JevBench / TypeSafe native evaluation protocol (`noul`, `choice`, `score`).
- `POST /v1/chat/completions` — OpenAI-compatible drop-in proxy.

---

## Architecture

```text
[Canonical System 1 Prompt: Context + Formatted Choices (2..10)]
                               │
                               ▼
       ┌───────────────────────────────────────────────┐
       │  Pruned Gemma4TextModel Decoder (bf16)        │
       │  (35 layers, 540 tensors, QLoRA merged)       │
       └───────────────────────┬───────────────────────┘
                               │ Final non-pad hidden state (1536 dim)
                               ▼
       ┌───────────────────────────────────────────────┐
       │             LayerNorm(1536) [fp32]            │
       └───────────────────────┬───────────────────────┘
                               ▼
       ┌───────────────────────────────────────────────┐
       │       Linear(1536 -> 512) + GELU + Drop(0.1)  │
       └───────────────────────┬───────────────────────┘
                               ▼
       ┌───────────────────────────────────────────────┐
       │     Linear(512 -> 10) + Dynamic Logit Mask    │
       └───────────────────────┬───────────────────────┘
                               ▼
              [Calibrated Softmax Probabilities]
```

---

## Training Summary
- **Base Model:** [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it)
- **Dataset:** [`SargeDev/jev-distill-corpus-v3`](https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3) (150k-sample training slice, hash-split by context to prevent leakage)
- **Hardware:** 1× NVIDIA L4 (24 GB) on Google Colab
- **Stage 1 (Frozen-Backbone Head Warmup, 1h 12m):** 4,000 steps (`lr=1e-3`, cosine decay), reaching `val_kl = 0.2997`, `top1 = 64.65%`.
- **Stage 2 (QLoRA Joint Optimization, 9h 15m):** 4-bit NF4 QLoRA (`r=16`, `alpha=32`, 100 `language_model` attention modules, 5.36M trainable params) jointly trained with `DecisionHead` (`lora_lr=2e-4`, `head_lr=5e-4`), reaching `val_kl = 0.1160` (QLoRA) / `0.1323` (merged `bf16`), `top1 = 75.0%`.
- **Pruning:** Extracted pure `Gemma4TextModel` (`1,951 → 540` tensors) with `0.000000` verified probability parity difference.

---

## Attribution & License
- **License:** Apache 2.0
- **Base Model:** Google Gemma 4 (`google/gemma-4-E2B-it`)
- **Dataset:** `SargeDev/jev-distill-corpus-v3`
- **Code & Reproducibility:** [`P-Hoep/Jevmma-2b`](https://github.com/P-Hoep/Jevmma-2b)
- **Inspiration & Blueprint:** `AnkitNayak-dev/QJev-1.5B` and `fstandhartinger/jevbench`
