<div align="center">

<img src="docs/assets/jevma_logo.png" alt="Jevma" width="280" />

<h1>Jevma-4-E2B-it — Calibrated Single-Pass Decision Model | Gemma 4 E2B</h1>

<h3>System 1 decisions for AI agents: calibrated probabilities over 2–10 options in one forward pass (~18 ms on RTX 5090)</h3>

<a href="https://huggingface.co/p-hoep/jevma-4-E2B-it-L25"><img src="https://img.shields.io/badge/Hugging%20Face-p--hoep%2Fjevma--4--E2B--it--L25-FFD21E?logo=huggingface&logoColor=white" alt="Hugging Face"></a>
<a href="https://github.com/P-Hoep/Jevmma-2b"><img src="https://img.shields.io/badge/GitHub-P--Hoep%2FJevmma--2b-181717?logo=github" alt="GitHub"></a>
<a href="https://jevma-playground.pages.dev"><img src="https://img.shields.io/badge/Live%20Demo-WebGPU%20in%20browser-2A78D6" alt="Live demo"></a>

<br/>

<img src="https://img.shields.io/badge/JevBench%20Original-80.56%25-7B2FE0" alt="JevBench original">
<img src="https://img.shields.io/badge/JevBench%20Hard-44.14%25-3178C6" alt="JevBench hard">
<img src="https://img.shields.io/badge/JevBench%20Easy-100%25-2EA44F" alt="JevBench easy">
<img src="https://img.shields.io/badge/License-Apache%202.0-4C9A2A" alt="License">

<br/><br/>

<a href="#official-jevbench-highlights">Benchmarks</a> •
<a href="#documentation">Documentation</a> •
<a href="#quickstart-local--colab--vastai">Quickstart</a> •
<a href="#license--attribution">License</a>

</div>

**Model repo:** `p-hoep/jevma-4-E2B-it`

A lightweight, single-pass calibrated **Jev (System 1) probabilistic decision model** built by modifying [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) with a 2-layer `float32` MLP `DecisionHead` and dynamic logit masking (2–10 choices).

- **Base Model:** `google/gemma-4-E2B-it` (Apache 2.0, `text_config.hidden_size = 1536`, 35 layers)
- **Flagship Full-Corpus Fast Model (25L):** [`p-hoep/jevma-4-E2B-it-L25`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25) (`bf16`, **`18.1 ms`** on RTX 5090) & [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (**`1.76 GB`** on Apple Silicon)
- **35-Layer Model:** [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it)
- **Training Corpus:** [`SargeDev/jev-distill-corpus-v3`](https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3)
- **Benchmark Harness:** [`fstandhartinger/jevbench`](https://github.com/fstandhartinger/jevbench)

---

## Official JevBench Highlights

| Model / Hardware | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier | `original` p50 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`jevma-4-E2B-it-L25`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25) (25L, `bf16`, RTX 5090)** | 6.19 | **100.00%** | **0.0221** | 80.56% | **0.0428** | — | **44.14%** | — | **18.1 ms** |
| **[`jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) (Apple M2)** | **1.76** | **100.00%** | 0.0423 | 80.56% | 0.0723 | **88.9%** | **44.14%** | **0.6905** | 301.7 ms |
| [`jevma-4-E2B-it-L25-MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-6bit) (Apple M2) | 2.53 | **100.00%** | **0.0220** | 80.56% | 0.0596 | 83.3% | 41.44% | 0.7670 | 320.5 ms |
| [`jevma-4-E2B-it-L25-MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-8bit) (Apple M2) | 3.30 | **100.00%** | 0.0224 | 80.56% | **0.0444** | 83.3% | 41.44% | 0.7861 | 453.1 ms |
| [`jevma-4-E2B-it-L25-MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) (Apple M2) | 1.38 | 97.92% | 0.1598 | 72.22% | 0.1888 | 77.8% | 36.04% | 0.6868 | 284.5 ms |
| [`jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it) (35L, `bf16`, Colab L4) | 8.65 | **100.00%** | 0.1285 | **81.94%** | 0.0988 | 77.8% | 41.44% | 0.7299 | 73.0 ms |

---

## Documentation
- **[PLAN.md](PLAN.md)** — Complete end-to-end roadmap (architecture, 3-stage training, evaluation, and HF publishing)
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Gemma 4 E2B text-decoder extraction & `DecisionHead` specification
- **[docs/MODEL_CARD_TEMPLATE.md](docs/MODEL_CARD_TEMPLATE.md)** — Hugging Face Model Card (with YAML frontmatter)
- **[docs/TRAINING_LOG.md](docs/TRAINING_LOG.md)** — Run log for Colab / Vast.ai experiments

---

## Quickstart (Local / Colab / Vast.ai)

### 1. Install
```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Notebooks
- **Google Colab (Primary):** [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb)
- **Vast.ai (Full-Corpus GPU Instance):** [`notebooks/train_vastai.ipynb`](notebooks/train_vastai.ipynb)

### 3. CLI Training Pipeline
```bash
# Phase 1: Freeze Gemma 4 E2B backbone, train float32 MLP DecisionHead
python scripts/train_phase1.py --config configs/phase1_head.yaml

# Phase 2: QLoRA joint optimization across SargeDev/jev-distill-corpus-v3
python scripts/train_phase2.py --config configs/phase2_qlora.yaml

# Phase 3: Metamorphic cross-format consistency alignment
python scripts/train_phase3.py --config configs/phase3_consistency.yaml

# Merge LoRA -> bfloat16 and package release folder
python scripts/merge_and_export.py

# Evaluate calibration, ECE, latency & peak VRAM
python scripts/eval_calibration.py --model artifacts/jevma-4-E2B-it

# Publish to Hugging Face Hub
python scripts/publish_hf.py --folder artifacts/jevma-4-E2B-it --repo-id p-hoep/jevma-4-E2B-it
```

### 4. Inference & Serving
```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("p-hoep/jevma-4-E2B-it")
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

Start the FastAPI server (including `/v1/systemone` for JevBench):
```bash
python serve.py --model p-hoep/jevma-4-E2B-it --port 8000
```

## License & Attribution
- Code and `Jevma-4-E2B-it` weights are released under the **Apache 2.0 License** (matching `google/gemma-4-E2B-it`).
- Architecture and 3-phase methodology inspired by [`AnkitNayak-dev/QJev-1.5B`](https://github.com/AnkitNayak-dev/QJev-1.5B).
- Distillation data provided by [`SargeDev/jev-distill-corpus-v3`](https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3).
