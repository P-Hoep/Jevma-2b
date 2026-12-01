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
          name: JevBench-Mini
          type: jevbench-mini
        metrics:
          - name: Strict Calibration Score (tol=0.05)
            type: accuracy
            value: 0.0
          - name: Relaxed Calibration Score (tol=0.10)
            type: accuracy
            value: 0.0
---

# Jevma-4-E2B-it — Single-Pass Probabilistic Decision Model on Gemma 4 E2B

`p-hoep/jevma-4-E2B-it` is a lightweight, single-pass **Jev (System 1) decision model** built on [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) for structured action selection, AI agent routing, and calibrated multi-option probability estimation.

Instead of autoregressive token-by-token generation, **Jevma-4-E2B-it** runs a single forward pass through the Gemma 4 E2B text decoder (`hidden_size = 1536`) and projects the final non-padding token's hidden representation through a calibrated 2-layer `float32` MLP `DecisionHead` with dynamic logit masking across **2 to 10 candidate options**.

---

## Key Characteristics
- **Single Forward Pass Execution:** Direct calibrated probability output without sampling variance or autoregressive decoding latency.
- **Dynamic Choice Support (2–10 Options):** Logit masking automatically constrains softmax mass to active choices.
- **Native Precision:** Fused `bfloat16` Gemma 4 E2B backbone + `float32` `DecisionHead` (`decision_head.safetensors`).
- **3-Phase Distillation & Consistency Pipeline:** Head warmup → QLoRA joint optimization on `SargeDev/jev-distill-corpus-v3` → symmetric KL metamorphic consistency alignment.
- **Permissive License:** Apache 2.0 (inherited from `google/gemma-4-E2B-it`).

---

## Custom Inference & Loading

> **Inference Notice:** `jevma-4-E2B-it` uses a custom 2-layer MLP decision head (`decision_head.safetensors`). Standard `pipeline("text-classification")` will not automatically bind the decision head weights. Use the bundled `jevmma.py` loader or `handler.py` for Hugging Face Inference Endpoints.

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
       │  google/gemma-4-E2B-it Text Decoder (bf16)    │
       │  (35 layers, QLoRA adapted & merged)          │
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

## Benchmarks (JevBench)

*(Update these tables with measured values from `reports/jevbench/` and `reports/calibration_summary.json` after Phase 6 evaluation.)*

| Metric | Phase 2 (Pre-Consistency) | Phase 3 (Consistency Aligned) |
| :--- | :---: | :---: |
| **JevBench Strict (`tol=0.05`)** | _TBD_ | _TBD_ |
| **JevBench Relaxed (`tol=0.10`)** | _TBD_ | _TBD_ |
| **Validation ECE** | _TBD_ | _TBD_ |
| **Median Latency (p50, ms)** | _TBD_ | _TBD_ |
| **Peak GPU VRAM (GB)** | _TBD_ | _TBD_ |

---

## Training Details
- **Base Model:** [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it)
- **Dataset:** [`SargeDev/jev-distill-corpus-v3`](https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3)
- **Stage 1:** Frozen backbone, `float32` `DecisionHead` warmup (masked KL divergence).
- **Stage 2:** 4-bit NF4 QLoRA (`r=16`, `alpha=32`, `q_proj/k_proj/v_proj/o_proj`) jointly optimized with `DecisionHead`.
- **Stage 3:** Symmetric KL cross-format consistency alignment across permuted options and renamed option keys.

---

## Attribution & License
- **License:** Apache 2.0
- **Base Model:** Google Gemma 4 (`google/gemma-4-E2B-it`)
- **Dataset:** `SargeDev/jev-distill-corpus-v3`
- **Inspiration & Blueprint:** `AnkitNayak-dev/QJev-1.5B` and `fstandhartinger/jevbench`
