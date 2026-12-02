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
            value: 0.0421
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (original, 72 tasks)
          type: jevbench-public-original
        metrics:
          - name: Accuracy
            type: accuracy
            value: 0.7361
          - name: Expected Calibration Error (ECE)
            type: ece
            value: 0.1265
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (hard, 111 tasks)
          type: jevbench-public-hard
        metrics:
          - name: Accuracy
            type: accuracy
            value: 0.3694
---

# Jevma-4-E2B-it-L25 (25-Layer Early-Exit Fast Variant)

Layer-truncated (**25 of 35 layers**, ending cleanly on `full_attention` layer 24 with proportionally sliced Per-Layer Embeddings) variant of [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it), recovered via 100k-sample QLoRA + unquantized `float32` `DecisionHead` (`decision_head.safetensors`).

Runs **~28–30% faster** than the 35-layer flagship (**52.2 ms** p50 on Colab L4) with **100% accuracy & 0.0421 ECE** on JevBench `easy` and stronger Brier calibration (`0.7268`) on JevBench `hard`.

## Official JevBench Comparison (`L35` vs. `L25`, Colab L4)

| Variant / Split | Accuracy | Brier (↓) | ECE (↓) | Paraphrase | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `jevma-4-E2B-it` (35L) / `easy` | 100.00% | 0.0534 | 0.1285 | — | 73.31 ms |
| **`jevma-4-E2B-it-L25` (25L) / `easy`** | **100.00%** | **0.0116** | **0.0421** | — | **52.23 ms** |
| `jevma-4-E2B-it` (35L) / `original` | 81.94% | 0.2788 | 0.0988 | 77.8% | 72.98 ms |
| **`jevma-4-E2B-it-L25` (25L) / `original`** | 73.61% | 0.3040 | 0.1265 | 69.4% | **53.10 ms** |
| `jevma-4-E2B-it` (35L) / `hard` | 41.44% | 0.7299 | 0.1696 | — | 88.82 ms |
| **`jevma-4-E2B-it-L25` (25L) / `hard`** | 36.94% | **0.7268** | 0.1883 | — | **62.27 ms** |

## Quickstart
```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("p-hoep/jevma-4-E2B-it-L25")
print(model.decide(
    context="Production database primary replica CPU hit 100% and connection pool is exhausted.",
    choices=["Trigger automated failover", "Restart primary daemon", "Silence alerts"],
))
```
