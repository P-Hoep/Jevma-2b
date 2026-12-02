# Advanced Quantization Plan — `p-hoep/jevma-4-E2B-it` & `L25`

`bitsandbytes` 4-bit/8-bit is great for quick QLoRA training, but poor for production serving: on our Colab L4 benchmarks, `bitsandbytes` INT8 was **4.6× slower** (`318 ms` vs `69 ms`) and NF4 was **1.6× slower** (`113 ms` vs `69 ms`) than `bf16` due to runtime dequantization, and neither quantized Gemma 4's large embedding / Per-Layer Embedding (PLE) tables (`6.06 GB` vs. MLX's `2.46 GB`).

This plan outlines **4 production-grade quantization targets** that are genuinely **smaller, faster, and better-calibrated** than `bitsandbytes` — while always keeping `decision_head.safetensors` in unquantized **`float32`**.

---

## 1. Target Matrix

| Priority | Format | Target Hardware | Est. Size (`L25`) | Speed vs. `bf16` | Why It Beats `bitsandbytes` |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | **Apple MLX (`Q4` / `Q6` / `Q8`)** | macOS M1/M2/M3/M4 (Metal) | **~1.7–1.9 GB** (`Q4`) | **Faster** (fused Metal) | Quantizes embeddings + PLE tables; already matched full `bf16` (`81.94%`) on JevBench `original`. |
| **2** | **Native FP8 (`W8A8` / `W8A16`)** | CUDA Ada/Hopper/Blackwell (L4, 4090, 5090, H100) | ~3.5–4.5 GB | **1.4×–1.8× faster** | Uses hardware FP8 Tensor Cores directly + `torch.compile`; near-zero KL/ECE degradation. |
| **3** | **AWQ / GPTQ + Marlin (`W4A16`)** | Any NVIDIA CUDA GPU (3090, 4090, 5090, A100, L4) | ~2.8–3.5 GB | **1.2×–1.6× faster** | Activation-aware calibration on 512 real `jev-distill-corpus-v3` prompts preserves `DecisionHead` channels; fused Marlin kernels beat `bf16`. |
| **4** | **ONNX `Q4F16` (Unified Graph)** | **Desktop Browser (WebGPU)**, CPU, Edge, Node.js | **~1.8–2.2 GB** | Zero-server / local | Fuses `Gemma4TextModel + DecisionHead` into 1 static `.onnx` file (no KV-cache loop!), runs in Chrome/Safari WebGPU & HF Static Spaces. |

---

## 2. Step-by-Step Implementation Plan

### Track A — Apple Silicon MLX (`L25-MLX-4bit` & `L25-MLX-6bit`) *(Fastest Win, ~5 min)*
1. Wait for the Vast.ai RTX 5090 `L25` full-741k run to upload `p-hoep/jevma-4-E2B-it-L25`.
2. Extend `scripts/export_mlx_mac.py` to accept `--bits 4 6 8` (adding the **6-bit** sweet spot).
3. Run locally on Mac:
   ```bash
   python scripts/export_mlx_mac.py \
       --source p-hoep/jevma-4-E2B-it-L25 \
       --base-hf-repo p-hoep/jevma-4-E2B-it-L25 \
       --bits 4 6 --upload
   ```
4. Benchmark on local Mac against official JevBench (`easy`, `original`, `hard`) via `serve.py --mlx`.

### Track B — CUDA Native FP8 (`torchao >= 0.16` or `llm-compressor`) *(Best CUDA Speed)*
1. Create `scripts/export_fp8_cuda.py` targeting `L4` / `RTX 4090` / `RTX 5090` / `H100`:
   - Quantize all linear layers inside `Gemma4TextModel` to `float8_weight_only` / `W8A8_FP8` (keeping `DecisionHead` in `float32`).
   - Combine with `torch.compile(mode="reduce-overhead")` in `serve.py`.
2. Benchmark p50/p95 latency (target: **`~15–25 ms`** on RTX 5090 / **`~30–40 ms`** on L4) and JevBench accuracy/ECE vs. `bf16`.
3. Publish to `p-hoep/jevma-4-E2B-it-L25-FP8`.

### Track C — Activation-Aware 4-Bit (`llm-compressor` AWQ/GPTQ + Marlin) *(Best Low-VRAM CUDA)*
1. Build a 512-sample calibration dataset from `SargeDev/jev-distill-corpus-v3` (balanced across 2–10 choices and `noul`/`choice` formats).
2. Create `scripts/export_awq_marlin.py` using `llm-compressor` (`W4A16`, group size 128, symmetric) calibrated on those 512 real decision prompts so quantization error is minimized on the exact hidden-state directions `DecisionHead` reads.
3. Verify Marlin fused-kernel latency and JevBench scores; publish to `p-hoep/jevma-4-E2B-it-L25-AWQ`.

### Track D — Unified ONNX `Q4F16` for Browser WebGPU & Edge (`onnxruntime-web`)
1. Create `scripts/export_onnx_q4.py`:
   - Wrap `Gemma4TextModel (L25)` + last-non-pad token gather + `float32` `DecisionHead` into a single `nn.Module` (`forward(input_ids, attention_mask) -> logits[B, 10]`).
   - Export with `torch.onnx.export(..., opset_version=18, dynamic_axes=...)`.
   - Quantize linear layers AND embedding/PLE tables with `onnxruntime.quantization.matmul_nbits_quantizer` (`bits=4, block_size=32, accuracy_level=4`).
   - Verify max probability diff vs. PyTorch `bf16` on 100 validation prompts.
2. Build a minimal 30-line JS SDK (`hf_bundle/jevmma_web.js`) using `onnxruntime-web` (WebGPU) + `@huggingface/transformers` tokenizer.
3. Publish `p-hoep/jevma-4-E2B-it-L25-ONNX-Q4` + optional zero-GPU **Hugging Face Static Space** live browser demo!

---

## 3. Release Quality Gate (Every Quant Must Pass Before Upload)
- [ ] `decision_head.safetensors` (or fused ONNX head) remains in **`float32`**.
- [ ] **1,000-sample validation eval** (`Val KL`, `Top-1 Acc`, `ECE`) within acceptable tolerance of `bf16` (`ΔTop-1 <= 2%`, `ΔKL <= 0.02`).
- [ ] **Official JevBench** (`easy`, `original`, `hard`) completes with **0 failures** and **100% strict schema validity**.
- [ ] **Speed & Size table** updated in the parent Model Card (`p-hoep/jevma-4-E2B-it-L25/README.md`) with exact disk size, VRAM/RAM, and p50/p95 latency.
