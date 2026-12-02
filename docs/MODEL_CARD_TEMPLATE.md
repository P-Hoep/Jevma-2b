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
          name: jev-distill-corpus-v3 (Held-out Validation, 1,000 samples)
          type: SargeDev/jev-distill-corpus-v3
        metrics:
          - name: Top-1 Accuracy
            type: accuracy
            value: 0.75
          - name: Validation KL Divergence
            type: kl_divergence
            value: 0.1323
          - name: Expected Calibration Error (ECE)
            type: ece
            value: 0.1089
---

# Jevma-4-E2B-it — Single-Pass Probabilistic Decision Model on Gemma 4 E2B

`p-hoep/jevma-4-E2B-it` is a lightweight, single-pass **Jev (System 1) probabilistic decision model** built by modifying [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) with a calibrated 2-layer `float32` MLP `DecisionHead` and stripping out unused multimodal (vision/audio) towers and the vocabulary `lm_head`.

Instead of autoregressive token-by-token generation (which incurs high tail latency and frequent formatting failures), **Jevma-4-E2B-it** runs a **single forward pass** through the 35-layer `Gemma4TextModel` decoder (`hidden_size = 1536`) and produces a normalized, calibrated probability distribution across **2 to 10 candidate options** in **~70 ms** on a Colab L4 GPU (**13.6× faster p95 tail latency** than autoregressive `google/gemma-4-E2B-it`).

---

## Key Characteristics
- **Single Forward Pass Execution:** ~69–70 ms median latency on L4 (13.6× faster p95 than autoregressive Gemma 4 E2B), with zero sampling variance.
- **100% Structured Output Guarantee:** Dynamic logit masking across 2–10 options eliminates JSON/regex parsing failures (vs. 10% parseable rate on base Gemma 4 E2B).
- **Text-Only Pruned Architecture:** Stripped 1,411 unused vision/audio/`lm_head` tensors (`1,951 → 540` tensors) with **0.000000** verified probability parity diff.
- **Native Precision:** Pruned `bfloat16` `Gemma4TextModel` backbone + unquantized `float32` `DecisionHead` (`decision_head.safetensors`).
- **Permissive License:** Pure **Apache 2.0** (inherited from `google/gemma-4-E2B-it`, no license gate).

---

## Model Family

| Variant | Repository | Format | Disk Size | Recommended Use Case |
| :--- | :--- | :--- | :---: | :--- |
| **Flagship (Pruned `bf16`)** | [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it) | Pruned `Gemma4TextModel` (`bf16`) + `fp32` head | 8.65 GB | Production microservices, servers, highest fidelity |
| **8-bit Quantized** | [`p-hoep/jevma-4-E2B-it-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-8bit) | Pruned INT8 (`bitsandbytes`) + `fp32` head | 6.91 GB | CUDA workstations balancing memory and fidelity |
| **4-bit Quantized** | [`p-hoep/jevma-4-E2B-it-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-4bit) | Pruned NF4 (`bitsandbytes`) + `fp32` head | 6.06 GB | Low-VRAM CUDA GPUs |
| **Apple Silicon MLX** | `p-hoep/jevma-4-E2B-it-MLX-4bit` / `-8bit` | Native MLX Metal + `fp32` head | — | Local macOS (M1/M2/M3/M4) agents |

---

## Benchmarks

### 1. Held-Out Validation Set (`SargeDev/jev-distill-corpus-v3`, 1,000 samples, Colab L4)
| Metric | Value |
| :--- | :---: |
| **Top-1 Accuracy** | **75.00%** |
| **Validation KL Divergence** | **0.1323** |
| **L1 Probability Error** | **0.2613** |
| **Expected Calibration Error (ECE)** | **0.1089** |
| **Median Latency (p50)** | **70.28 ms** |
| **Tail Latency (p95)** | **88.78 ms** |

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
- `POST /v1/systemone` — Official JevBench / BenchmarkHeaven evaluation protocol.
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
