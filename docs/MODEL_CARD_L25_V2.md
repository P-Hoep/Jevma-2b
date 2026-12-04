---
language:
  - en
license: apache-2.0
base_model:
  - p-hoep/jevma-4-E2B-it-L25
datasets:
  - SargeDev/jev-distill-corpus-v3
tags:
  - jevma
  - gemma4
  - system1
  - calibration
  - decision-making
  - equivariant
---

# Jevma-4-E2B-it-L25-v2

**Flagship v2 single-pass calibrated System 1 (Jev) probabilistic decision model** built on 25-layer `gemma-4-E2B-it` (`L25`).

## What’s New in `L25-v2`
1. **Permutation-Equivariant Per-Option Head (`EquivariantOptionHead`):** Extracts a dedicated hidden state at the end of each option span (`[h_1, …, h_K]`) plus the final decision state (`h_d`), runs a 1-layer cross-option self-attention block, and scores every option with a shared MLP.
   - Slashes option-order L1 probability drift by **22.6×** (`0.8214 → 0.0364`) and raises option-order agreement from **`18.7% → 88.0%`**.
   - **Removes the 10-option limit** — scores any number of candidate choices (`2..N`) in one single forward pass.
2. **6 Latent "Pause / Think" Tokens:** Appends 6 fixed unused Gemma 4 vocab tokens (`[6, 7, 8, 9, 10, 11]`) after `Decision:` for extra single-pass reasoning compute at only ~1–2 ms overhead.
3. **Per-Prompt Learned Temperature (`tau(h)`):** Dynamically scales logits per prompt for sharper easy predictions (`0.0171` easy ECE) and better uncertainty on hard/ambiguous queries.
4. **Middle-Truncated Long Contexts (`2048+` tokens):** Trims only the middle of `Context` so `Question`, `Options`, and `Decision:` are never cut off — `hard` accuracy actually *improves* from `1024 → 2048` (`45.05% → 45.95%`).

---

## Official JevBench Results (`fstandhartinger/jevbench`)

Evaluated on all 231 public tasks (`easy` 48, `original` 72, `hard` 111) via `/v1/systemone` with **0 failures / 100.0% strict schema validity**:

| Model | `easy` Acc | `easy` ECE (↓) | `original` Acc | `original` ECE (↓) | `original` Paraphrase | `hard` Acc | `hard` Brier (↓) | Order Agree | Order L1 (↓) | `original` p50 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L25-v2` (`len2048`, Flagship)** | **100.00%** | **0.0171** | **84.72%** | 0.0703 | **86.1%** | **45.95%** | **0.7325** | **88.0%** | **0.0364** | 55.5 ms (L4) |
| `L25-v2` (`len1024`) | **100.00%** | **0.0171** | **84.72%** | 0.0703 | **86.1%** | 45.05% | 0.7350 | **88.0%** | **0.0364** | 56.0 ms (L4) |
| `L25` v1 (`right1024`) | 100.00% | 0.0213 | 80.56% | **0.0421** | 83.3% | 44.14% | 0.7046 | 18.7% | 0.8214 | 54.4 ms (L4) |
| `L35` (35-layer `bf16`) | 100.00% | 0.1285 | 81.94% | 0.0988 | 77.8% | 41.44% | 0.7299 | — | — | 73.0 ms (L4) |

---

## Quickstart

### Python / PyTorch (`jevmma` package or bundled `jevmma.py`)
```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("p-hoep/jevma-4-E2B-it-L25-v2")
result = model.decide(
    context="Primary database replica CPU hit 100% and connection pool is exhausted.",
    choices=[
        "Trigger automated failover to standby replica",
        "Restart primary database daemon immediately",
        "Double connection pool limits without scaling",
        "Silence alerts for 15 minutes",
    ],
)
print(result)
```

### FastAPI Server (`/v1/decide` & `/v1/systemone`)
```bash
python serve.py --model p-hoep/jevma-4-E2B-it-L25-v2 --port 8000
```

## License & Attribution
- Released under the **Apache 2.0 License** (matching `google/gemma-4-E2B-it`).
- Source code, ablation notebooks, and ONNX/MLX exporters: [`P-Hoep/Jevma-2b`](https://github.com/P-Hoep/Jevma-2b).
- Distillation corpus: [`SargeDev/jev-distill-corpus-v3`](https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3).
- Benchmark: [`fstandhartinger/jevbench`](https://github.com/fstandhartinger/jevbench).
