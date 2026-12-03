---
language:
  - en
license: apache-2.0
base_model:
  - p-hoep/jevma-4-E2B-it-L25
datasets:
  - SargeDev/jev-distill-corpus-v3
pipeline_tag: text-classification
tags:
  - onnx
  - webgpu
  - 4-bit
  - quantized
  - browser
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
  - name: jevma-4-E2B-it-L25-ONNX-Q4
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
            value: 0.0413
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (original, 72 tasks)
          type: jevbench-public-original
        metrics:
          - name: Accuracy
            type: accuracy
            value: 0.7917
          - name: Expected Calibration Error (ECE)
            type: ece
            value: 0.0463
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (hard, 111 tasks)
          type: jevbench-public-hard
        metrics:
          - name: Accuracy
            type: accuracy
            value: 0.4234
---

# Jevma-4-E2B-it-L25-ONNX-Q4 (In-Browser WebGPU 4-bit ONNX)

In-browser **WebGPU 4-bit ONNX** build (~1.96 GB) of the full-corpus 25-layer [`p-hoep/jevma-4-E2B-it-L25`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25) for single-pass calibrated **Jev (System 1)** probabilistic decision making directly inside Chrome, Edge, or Safari via `onnxruntime-web` — zero server GPU required.

- **Try it live in your browser:** [Hugging Face Space (`p-hoep/jevma-playground`)](https://huggingface.co/spaces/p-hoep/jevma-playground) · [Cloudflare Pages Demo](https://jevma-playground.pages.dev)
- **Architecture:** Unified single-pass ONNX graph (`Gemma4TextModel` 25 layers + last-token gather + unquantized `float32` 2-layer MLP `DecisionHead`).
- **Quantization:** Symmetric 4-bit (`block_size=32`, `MatMulNBits` + `GatherBlockQuantized`) for full `onnxruntime-web` WebGPU shader compatibility, with **`float32` activations** (eliminating Gemma 4 `float16` overflow) and **`float32` `DecisionHead`** (`dense` + `out_proj`).

## Official JevBench Results (`fstandhartinger/jevbench`)

Evaluated across all **231 official JevBench public tasks** (`easy` 48, `original` 72, `hard` 111) via `serve.py --onnx` (`onnxruntime-gpu`, **0 failures / 100% strict schema validity**):

| Split | Tasks | Accuracy | Brier (↓) | ECE (↓) | Paraphrase | Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`easy`** | 48 | **100.00%** | **0.0162** | **0.0413** | — | 0 |
| **`original`** | 72 | **79.17%** | **0.2704** | **0.0463** | **86.1%** | 0 |
| **`hard`** | 111 | **42.34%** | 0.7108 | 0.1846 | — | 0 |

## Direct URLs & Quickstart (`onnxruntime-web`)

- **Model Graph:** `https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-ONNX-Q4/resolve/main/model.onnx`
- **External Weights:** `https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-ONNX-Q4/resolve/main/model.onnx.data`

```js
import * as ort from 'onnxruntime-web/webgpu';

const session = await ort.InferenceSession.create(
  'https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-ONNX-Q4/resolve/main/model.onnx',
  {
    executionProviders: ['webgpu', 'wasm'],
    externalData: [
      {
        path: 'model.onnx.data',
        data: 'https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-ONNX-Q4/resolve/main/model.onnx.data',
      },
    ],
  },
);
```

## Companion Model Family
- **Full-Precision (`bf16`, RTX 5090 18 ms):** [`p-hoep/jevma-4-E2B-it-L25`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25)
- **Apple Silicon MLX (1.76 GB, Recommended on Mac):** [`p-hoep/jevma-4-E2B-it-L25-MLX-4bit`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-MLX-4bit)
- **Code & Benchmarks:** [P-Hoep/Jevmma-2b](https://github.com/P-Hoep/Jevmma-2b)
