<p align="center">
  <img src="docs/assets/jevma_logo.png" alt="Jevma Logo" width="320" />
</p>

<h1 align="center">Jevma-4-E2B-it</h1>

<p align="center">
  <strong>Single-pass calibrated System 1 (Jev) probabilistic decision models built on Google's Apache 2.0 <code>gemma-4-E2B-it</code>.</strong><br/>
  Runs on <strong>CUDA GPUs (17.1 ms on RTX 5090)</strong>, <strong>Apple Silicon Metal (1.78 GB MLX)</strong>, and <strong>100% locally in the browser via WebGPU (2.02 GB ONNX)</strong>.
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/p-hoep/jevma-playground"><strong>Live Demo (Hugging Face Space)</strong></a> ·
  <a href="https://jevma-playground.pages.dev"><strong>Live Demo (Cloudflare Pages)</strong></a> ·
  <a href="https://huggingface.co/p-hoep"><strong>All 22+ Models on Hugging Face</strong></a>
</p>

---

## Overview

Instead of generating text token-by-token (which causes high tail latency, sampling variance, and JSON parsing failures), **Jevma** strips the unused vision/audio towers and `lm_head` from [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) and attaches a calibrated `float32` decision head (`EquivariantOptionHead` in **`L25-v2`**, or 2-layer MLP `DecisionHead` in `L25` v1).

In **one single forward pass**, Jevma outputs a normalized, calibrated probability distribution across **unlimited candidate options** (`L25-v2`) with **100% strict schema validity**:

- **NEW `L25-v2` Flagship Family ([`p-hoep/jevma-4-E2B-it-L25-v2`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2)):** Replaces the fixed 10-slot MLP with a **Permutation-Equivariant Per-Option Head** (`EquivariantOptionHead`), **6 latent pause tokens**, **per-prompt learned temperature**, and **middle-truncated long contexts (`2048+` tokens)** — hitting **`17.1 ms`** p50 / **`17.5 ms`** p95 on RTX 5090, **`100.0%` `easy`** (`0.0168` ECE), **`84.72%` `original`** (`+4.16%` over `L25`, `86.1%` paraphrase), **`45.95%` `hard`**, and **`88.0%` option-order agreement** (`22.6×` lower order drift).
- **Zero-Loss `L25-v2` Edge Quantization:** Our **`2.02 GB` Browser WebGPU ONNX Q4** (`L25-v2-ONNX-Q4`) hits **`47.75%` `hard`** (`0.0464` `original` ECE, **`91.7%` paraphrase**), **`2.55 GB` Apple Silicon MLX 6-bit** hits **`86.11%` `original`** (`0.0151` `easy` ECE), and **`1.78 GB` Apple Silicon MLX 4-bit** hits **`46.85%` `hard`** (`0.6811` Brier).
- **13.6× faster p95 tail latency** and **11.7× higher top-1 accuracy** than autoregressive `google/gemma-4-E2B-it` (`70%` vs `6%` on held-out eval, `100%` vs `10%` parseable).

---

## Live Model Family (Hugging Face)

### Recommended: `L25-v2` Flagship Family (25 Layers, Equivariant Head + 6 Pause Tokens, Unlimited Choices)

| Variant | Hugging Face Repo | Runtime | Disk Size | Official JevBench (`easy` / `orig` / `hard`) | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **CUDA `bf16` (`L25-v2` Flagship)** | [`p-hoep/jevma-4-E2B-it-L25-v2`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2) | PyTorch / CUDA | 6.28 GB | **100% / 84.7% / 46.0%** | **`17.1 ms` p50 / `17.5 ms` p95** on RTX 5090, `0.0168` easy ECE, `88.0%` order agree |
| **Apple Silicon MLX 4-bit** | [`p-hoep/jevma-4-E2B-it-L25-v2-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2-MLX-4bit) | macOS Metal | **1.78 GB** | **100% / 80.6% / 46.9%** | **Best compact Mac build** (`0.6811` hard Brier — best in family) |
| **Apple Silicon MLX 6-bit** | [`p-hoep/jevma-4-E2B-it-L25-v2-MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2-MLX-6bit) | macOS Metal | 2.55 GB | **100% / 86.1% / 43.2%** | **Highest `original` accuracy (`86.11%`)** & `0.0151` easy ECE |
| **Apple Silicon MLX 8-bit** | [`p-hoep/jevma-4-E2B-it-L25-v2-MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2-MLX-8bit) | macOS Metal | 3.32 GB | **100% / 83.3% / 44.1%** | High-fidelity Mac Metal (`0.0674` orig ECE) |
| **Browser WebGPU ONNX Q4** | [`p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4) | `onnxruntime-web` | **2.02 GB** | **100% / 81.9% / 47.8%** | **Best `hard` accuracy (`47.75%`)**, `0.0464` orig ECE, **`91.7%` paraphrase** |
| **CUDA `8-bit` (INT8)** | [`p-hoep/jevma-4-E2B-it-L25-v2-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2-8bit) | PyTorch / bnb | 5.06 GB | **100% / 83.3% / 45.1%** | `0.0517` orig ECE, `float32` `EquivariantOptionHead` |
| **CUDA `4-bit` (NF4)** | [`p-hoep/jevma-4-E2B-it-L25-v2-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2-4bit) | PyTorch / bnb | 4.51 GB | 100% / 75.0% / 40.5% | `27.8 ms` p50 on RTX 5090 (`88.9%` paraphrase) |

### Previous `L25` (v1) Full-Corpus Family (25 Layers, Fixed 10-Slot `DecisionHead`)

| Variant | Hugging Face Repo | Runtime | Disk Size | Official JevBench (`easy` / `orig` / `hard`) | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **CUDA `bf16` (`L25` v1)** | [`p-hoep/jevma-4-E2B-it-L25`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25) | PyTorch / CUDA | 6.19 GB | 100% / 80.6% / 44.1% | `18.1 ms` p50 on RTX 5090, `0.0428` orig ECE |
| **Apple Silicon MLX 4-bit** | [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit) | macOS Metal | **1.76 GB** | 100% / 80.6% / 44.1% | `88.9%` paraphrase, `0.6905` hard Brier |
| **Browser WebGPU ONNX Q4** | [`p-hoep/jevma-4-E2B-it-L25-ONNX-Q4`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-ONNX-Q4) | `onnxruntime-web` | **1.96 GB** | 100% / 79.2% / 42.3% | `0.0463` orig ECE, `86.1%` paraphrase |
| **Apple Silicon MLX 6/8/3-bit** | [`MLX-6bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-6bit) · [`MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-8bit) · [`MLX-3bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-3bit) | macOS Metal | 1.38–3.30 GB | 97.9–100% / 72.2–80.6% / 36–41% | Legacy v1 Apple Silicon builds |
| **CUDA `8-bit` / `4-bit`** | [`L25-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-8bit) · [`L25-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-4bit) | PyTorch / bnb | ~4.5–5.2 GB | — | Legacy v1 low-VRAM CUDA builds |
| **Experimental 2-bit MLX** | [`MLX-mixed_2_6`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-mixed_2_6) · [`MLX-2bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-2bit) | macOS Metal | 0.99–1.08 GB | *Experimental (degraded)* | Post-training 2-bit degrades Gemma 4 PLE; use 4-bit instead |

### Original `L35` 35-Layer Family (150k Training Slice)

| Variant | Hugging Face Repo | Disk Size | Official JevBench (`easy` / `orig` / `hard`) |
| :--- | :--- | :---: | :---: |
| **35L `bf16` (Pruned Text-Only)** | [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it) | 8.65 GB | 100% / **81.9%** / 41.4% (`73 ms` L4) |
| **35L `8-bit` (INT8)** | [`p-hoep/jevma-4-E2B-it-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-8bit) | 6.91 GB | 97.9% / **81.9%** / 41.4% (`0.0709` orig ECE) |
| **35L `4-bit` (NF4)** | [`p-hoep/jevma-4-E2B-it-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-4bit) | 6.06 GB | 100% / 77.8% / 36.0% |
| **35L Apple Silicon MLX** | [`MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-MLX-4bit) (2.46 GB) · [`MLX-8bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-MLX-8bit) (4.61 GB) | 2.46–4.61 GB | 100% / **81.9%** / 39.6% (`4bit`) |

---

## Official JevBench Results (`fstandhartinger/jevbench`)

All 231 public tasks (`easy` 48, `original` 72, `hard` 111) evaluated via the native `/v1/systemone` endpoint over `127.0.0.1` loopback with **0 failures / 100.0% strict schema validity**:

| Model / Hardware | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier (↓) | `original` p50 / p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L25-v2` `bf16` (RTX 5090, Flagship)** | 6.28 | **100.00%** | 0.0168 | **84.72%** | 0.0682 | 86.1% | **45.95%** | 0.7316 | **17.1 / 17.5 ms** |
| **`L25-v2-ONNX-Q4` (WebGPU / ORT)** | **2.02** | **100.00%** | 0.0189 | 81.94% | **0.0464** | **91.7%** | **47.75%** | 0.7129 | 68.0 ms (L4 CUDA) |
| **`L25-v2-MLX-4bit` (Apple Silicon)** | **1.78** | **100.00%** | 0.0313 | 80.56% | 0.0944 | 77.8% | **46.85%** | **0.6811** | 358.3 ms |
| **`L25-v2-MLX-6bit` (Apple Silicon)** | 2.55 | **100.00%** | **0.0151** | **86.11%** | 0.0828 | 83.3% | 43.24% | 0.7335 | 342.2 ms |
| **`L25-v2-MLX-8bit` (Apple Silicon)** | 3.32 | **100.00%** | 0.0163 | 83.33% | 0.0674 | 83.3% | 44.14% | 0.7345 | 333.5 ms |
| **`L25-v2-8bit` (RTX 5090)** | 5.06 | **100.00%** | 0.0201 | 83.33% | 0.0517 | 83.3% | 45.05% | 0.7218 | 74.9 / 76.0 ms |
| **`L25-v2-4bit` (RTX 5090)** | 4.51 | **100.00%** | 0.0366 | 75.00% | 0.1058 | 88.9% | 40.54% | 0.7480 | 27.8 / 28.4 ms |
| `L25` v1 `bf16` (RTX 5090) | 6.19 | **100.00%** | 0.0221 | 80.56% | **0.0428** | 83.3% | 44.14% | 0.7046 | 18.1 ms |
| `L35` `bf16` (Colab L4) | 8.65 | **100.00%** | 0.1285 | 81.94% | 0.0988 | 77.8% | 41.44% | 0.7299 | 73.0 ms |

---

## Quickstart

### 1. Python / CUDA (`p-hoep/jevma-4-E2B-it-L25-v2`)
```bash
pip install -r requirements.txt
pip install -e .
```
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

### 2. Apple Silicon Mac (`p-hoep/jevma-4-E2B-it-L25-v2-MLX-4bit`, 1.78 GB)
```bash
pip install mlx mlx-lm huggingface_hub
```
```python
from jevmma_mlx import JevmmaMLX

model = JevmmaMLX.from_pretrained("p-hoep/jevma-4-E2B-it-L25-v2-MLX-4bit")
print(model.decide(
    context="Primary database replica CPU hit 100% and connection pool is exhausted.",
    choices=["Trigger automated failover", "Restart primary daemon", "Silence alerts"],
))
```

### 3. FastAPI Microservice (PyTorch, MLX, or ONNX)
```bash
python serve.py --model p-hoep/jevma-4-E2B-it-L25-v2 --port 8000                     # PyTorch / CUDA
python serve.py --model p-hoep/jevma-4-E2B-it-L25-v2-MLX-4bit --mlx --port 8000      # Apple Silicon MLX
python serve.py --model p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4 --onnx --port 8000      # ONNX Runtime
```
Exposes `/health`, `/v1/decide`, `/v1/systemone` (native JevBench `TypeSafeAdapter`), and `/v1/chat/completions`.

### 4. Browser WebGPU (`onnxruntime-web`)
See the live playground in [`web/`](web/) (deployed to [Hugging Face Spaces](https://huggingface.co/spaces/p-hoep/jevma-playground) and [Cloudflare Pages](https://jevma-playground.pages.dev)) or load directly:
```js
import * as ort from 'onnxruntime-web/webgpu';

const session = await ort.InferenceSession.create(
  'https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4/resolve/main/model.onnx',
  {
    executionProviders: ['webgpu', 'wasm'],
    externalData: [{
      path: 'model.onnx.data',
      data: 'https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4/resolve/main/model.onnx.data',
    }],
  },
);
```

---

## Repository Map

- **`src/jevmma/`** — Core package (`modeling.py`, `prompting.py`, `dataset.py`, `losses.py`, `tracking.py`)
- **`serve.py` & `handler.py`** — FastAPI server (PyTorch / MLX / ONNX) and Hugging Face Inference Endpoints handler
- **`hf_bundle/`** — Standalone `jevmma.py` (PyTorch) and `jevmma_mlx.py` (Apple Silicon) SDKs bundled into HF repos
- **`web/`** — React + Vite + `onnxruntime-web` WebGPU interactive playground (Cloudflare Pages & HF Static Space)
- **`notebooks/`** — Flagship reproducible notebooks (older Colab runs summarized in [`docs/TRAINING_LOG.md`](docs/TRAINING_LOG.md)):
  - [`experiment_architecture_ablations_colab.ipynb`](notebooks/experiment_architecture_ablations_colab.ipynb) — Architecture ablation lab & `L25-v2` Colab trainer
  - [`export_l25_v2_webgpu_q4_colab.ipynb`](notebooks/export_l25_v2_webgpu_q4_colab.ipynb) — `L25-v2` (`EquivariantOptionHead`) 4-bit WebGPU ONNX exporter + JevBench verifier
  - [`Train_Jevma_L25_5090_VastAI_Local.ipynb`](notebooks/Train_Jevma_L25_5090_VastAI_Local.ipynb) — Full-corpus `L25` training on Vast.ai RTX 5090 ($3.16)
  - [`export_l25_webgpu_q4_fp32act_colab.ipynb`](notebooks/export_l25_webgpu_q4_fp32act_colab.ipynb) — Fixed `float32`-activation WebGPU 4-bit ONNX exporter (`L25` v1)
- **`scripts/`** — Training, pruning, MLX export (`publish_l25_mlx_mac.sh`), ONNX export (`export_onnx_browser.py`), benchmarking (`benchmark_mlx_jevbench_mac.py`), HF card sync (`sync_all_hf_readmes.py`), and HF Space deploy (`deploy_hf_space.py`)
- **`docs/` & [`PLAN.md`](PLAN.md)** — Architecture notes, model cards, quantization roadmap, and full project tracking log

---

## License & Attribution

- Code and `Jevma-4-E2B-it` weights are released under the **Apache 2.0 License** (matching [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it)).
- Single-pass MLP decision-head methodology inspired by [`AnkitNayak-dev/QJev-1.5B`](https://github.com/AnkitNayak-dev/QJev-1.5B).
- Distillation corpus provided by [`SargeDev/jev-distill-corpus-v3`](https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3).
- Evaluated using the official [`fstandhartinger/jevbench`](https://github.com/fstandhartinger/jevbench) benchmark harness.
