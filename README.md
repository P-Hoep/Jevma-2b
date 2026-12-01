# Jevma-4-E2B-it (`p-hoep/jevma-4-E2B-it`)

A lightweight, single-pass calibrated **Jev (System 1) probabilistic decision model** built by modifying [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) with a 2-layer `float32` MLP `DecisionHead` and dynamic logit masking (2–10 choices).

- **Base Model:** `google/gemma-4-E2B-it` (Apache 2.0, `text_config.hidden_size = 1536`, 35 layers)
- **Target Hugging Face Repo:** [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it)
- **Training Corpus:** [`SargeDev/jev-distill-corpus-v3`](https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3)
- **Benchmark Harness:** [`fstandhartinger/jevbench`](https://github.com/fstandhartinger/jevbench)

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
