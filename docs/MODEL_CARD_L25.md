---
language:
  - en
license: apache-2.0
base_model:
  - p-hoep/jevma-4-E2B-it
datasets:
  - SargeDev/jev-distill-corpus-v3
library_name: transformers
pipeline_tag: text-classification
tags:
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
model-index:
  - name: jevma-4-E2B-it-L25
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
            value: 1.0
          - name: Expected Calibration Error (ECE)
            type: ece
            value: 0.0221
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (original, 72 tasks)
          type: jevbench-public-original
        metrics:
          - name: Accuracy
            type: accuracy
            value: 0.8056
          - name: Expected Calibration Error (ECE)
            type: ece
            value: 0.0428
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (hard, 111 tasks)
          type: jevbench-public-hard
        metrics:
          - name: Accuracy
            type: accuracy
            value: 0.4414
---

# Jevma-4-E2B-it-L25 (25-Layer Full-Corpus Fast Variant)

Layer-truncated (**25 of 35 layers**, ending cleanly on `full_attention` layer 24 with proportionally sliced Per-Layer Embeddings) variant of [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it), trained across the **full `SargeDev/jev-distill-corpus-v3` corpus** (100k recovery + 525,152 remaining rows in native `bfloat16` LoRA) with an unquantized `float32` `DecisionHead` (`decision_head.safetensors`).

- **1k Validation Calibration:** **`80.9%` top-1 accuracy** (up from `75.0%` on 35L), **`0.0383` KL** (3.4× lower than 35L's `0.1323`), **`0.1168` L1 error** (cut in half), **`6.55 GB` peak VRAM**.
- **Official JevBench (RTX 5090, `bf16`):** **`100.0%` `easy`** (`0.0221` ECE, **`18.1 ms`**), **`80.56%` `original`** (**`0.0428` ECE** — >2× better calibrated than 35L's `0.0988`, **`18.1 ms`**), **`44.14%` `hard`** (**beats 35-layer `jevma-4-E2B-it`'s `41.44%`**, **`21.0 ms`**).

## Official JevBench Comparison (`L25` Full-Corpus vs. `L35`)

| Variant / Hardware | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier (↓) | `original` p50 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`jevma-4-E2B-it-L25` (`bf16`, RTX 5090)** | **6.19** | **100.00%** | **0.0221** | **80.56%** | **0.0428** | — | **44.14%** | — | **18.1 ms** |
| **[`jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (Apple M2)** | **1.76** | **100.00%** | 0.0423 | **80.56%** | 0.0723 | **88.9%** | **44.14%** | **0.6905** | 301.7 ms |
| [`jevma-4-E2B-it-L25-MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-6bit) (Apple M2) | 2.53 | **100.00%** | **0.0220** | **80.56%** | 0.0596 | 83.3% | 41.44% | 0.7670 | 320.5 ms |
| [`jevma-4-E2B-it-L25-MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-8bit) (Apple M2) | 3.30 | **100.00%** | 0.0224 | **80.56%** | **0.0444** | 83.3% | 41.44% | 0.7861 | 453.1 ms |
| [`jevma-4-E2B-it-L25-MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) (Apple M2) | 1.38 | 97.92% | 0.1598 | 72.22% | 0.1888 | 77.8% | 36.04% | 0.6868 | 284.5 ms |
| `jevma-4-E2B-it` (35L, `bf16`, Colab L4) | 8.65 | **100.00%** | 0.1285 | **81.94%** | 0.0988 | 77.8% | 41.44% | 0.7299 | 73.0 ms |

## Companion Quantized Repos (`L25`)
- **Apple Silicon MLX (Recommended):** [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (`1.76 GB`, **100% easy / 80.56% original / 44.14% hard**), [`MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-6bit) (`2.53 GB`), [`MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-8bit) (`3.30 GB`), [`MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) (`1.38 GB`)
- **CUDA `bitsandbytes`:** [`p-hoep/jevma-4-E2B-it-L25-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-8bit), [`p-hoep/jevma-4-E2B-it-L25-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-4bit)
- **Browser WebGPU ONNX:** [`p-hoep/jevma-4-E2B-it-L25-ONNX-Q4`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-ONNX-Q4)

## Quickstart
```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("p-hoep/jevma-4-E2B-it-L25")
print(model.decide(
    context="Production database primary replica CPU hit 100% and connection pool is exhausted.",
    choices=["Trigger automated failover", "Restart primary daemon", "Silence alerts"],
))
```
