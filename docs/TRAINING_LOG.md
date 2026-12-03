# Training Log — `p-hoep/jevma-4-E2B-it`

## Environment & Hardware
- **Base Model:** `google/gemma-4-E2B-it` (Apache 2.0, `text_config.hidden_size=1536`, 35 layers)
- **Dataset:** `SargeDev/jev-distill-corpus-v3`
- **Platform:** Google Colab — 1× NVIDIA L4 (22.03 GiB VRAM)
- **W&B Project:** `https://wandb.ai/spirit-train/jevma-4-E2B-it`

---

## Stage 1: Frozen-Backbone MLP Head Warmup
- **Config:** `configs/phase1_head.yaml`
- **W&B Run:** `1vwdxb2e`
- **Samples / Steps:** 100k slice / 4,000 steps (`batch_size=16`, `grad_accum=2`, `lr=1e-3`)
- **Runtime:** 1h 12m
- **Best Val KL Loss:** `0.2997` (Step 3000)
- **Val Top-1 Accuracy / L1 / ECE:** `60.85%` / `0.5013` / `0.0797` (Step 3000); `64.65%` top-1 at Step 4000

## Stage 2: QLoRA Joint Optimization (Selected Release Candidate)
- **Config:** `configs/phase2_qlora.yaml`
- **W&B Run:** `nkhs052h`
- **Samples / Steps:** 150k slice / 1 epoch (17,719 micro-batches / 4,430 optim steps, `5.36M` trainable params across 100 `language_model` modules)
- **Runtime:** 9h 15m
- **Best Val KL Loss (QLoRA):** `0.1160` (Step 4000; final train KL `0.0392`)
- **Merged `bfloat16` Val Metrics (1,000 samples):** `top1_accuracy=75.00%`, `val_kl_loss=0.1323`, `l1_prob_error=0.2613`, `ece=0.1089`, `latency_p50=70.28 ms`, `latency_p95=88.78 ms`

## Stage 3: Metamorphic Consistency Alignment (Ablation)
- **W&B Runs:** `0qrc3uig` (v1), `bwqgpj77` (v2, fixed cosine LR decay)
- **Result:** v2 achieved `71.9%` top-1 / `0.2016` val KL — lower than merged Phase 2 (`75.0%` / `0.1323` KL), so merged Phase 2 (`phase2_qlora/final`) was selected for release.

## Pruning & Quantization
- **Parity check (multimodal vs. text-only pruned `Gemma4TextModel`):** `max probability diff = 0.000000` (`1,951 → 540` tensors)
- **Disk Sizes:**
  - Original multimodal merged (`bf16`): `9.54 GB`
  - Pruned text-only (`bf16`): `8.65 GB`
  - Pruned text-only (`8-bit INT8`): `6.91 GB`
  - Pruned text-only (`4-bit NF4`): `6.06 GB`

## Release Verification (`p-hoep/jevma-4-E2B-it`)
- [x] Merged `bfloat16` parity check passed (`0.000000` diff after pruning)
- [x] Uploaded to `https://huggingface.co/p-hoep/jevma-4-E2B-it` (`bf16`, `-4bit`, `-8bit`)
- [x] Apple Silicon Mac MLX variants (`-MLX-4bit`, `-MLX-8bit`) exported & uploaded
- [x] Clean-runtime `Jevmma.from_pretrained("p-hoep/jevma-4-E2B-it")` smoke test passed

---

## L25 Early-Exit & Full-Corpus RTX 5090 Continuation (`p-hoep/jevma-4-E2B-it-L25`)
- **Truncation (`scripts/train_early_exit.py`):** Pruned 35 → 25 layers (ending cleanly on `full_attention` layer 24, `num_kv_shared_layers=10`, proportionally sliced `embed_tokens_per_layer` `(262144, 6400)`), recovered with 100k QLoRA on Colab L4 (`easy 100%`, `original 73.61%`, `hard 36.94%`, `52 ms` p50).
- **Full-Corpus Continuation (`notebooks/Train_Jevma_L25_5090_VastAI_Local.ipynb` + `scripts/train_vast_l25_5090.py`):**
  - **Hardware / Cost:** Vast.ai 1× RTX 5090 (`383.9 min` / 6.4 hrs, **`$3.16`** total), native `bfloat16` LoRA across remaining `525,152` rows (`BATCH_SIZE=32`, `16,411` optim steps).
  - **1k Val Calibration:** `top1_accuracy=80.9%`, `val_kl_loss=0.0383` (best `0.0360`), `l1_prob_error=0.1168`, `p50=17.54 ms / p95=19.95 ms`, `peak_vram_gb=6.551 GB`.
  - **Official JevBench (RTX 5090):** `easy 100.0%` (`ECE 0.0221`, `18.12 ms`), `original 80.56%` (`ECE 0.0428`, `18.12 ms`), `hard 44.14%` (`ECE 0.1559`, `21.01 ms`).

## Apple Silicon MLX & Browser WebGPU ONNX Notes (Archived Colab Learnings)
- **Apple Silicon MLX (`scripts/publish_l25_mlx_mac.sh`, `scripts/benchmark_mlx_jevbench_mac.py` on Apple M2, MLX 0.32.5):**
  - `mlx_lm convert` requires `"model."`-prefixed weight keys for `gemma4_text`.
  - **`L25-MLX-4bit` (`1.76 GB`):** `easy 100.0%` (`236 ms`), `original 80.56%` (`88.9%` paraphrase, `302 ms`), `hard 44.14%` (`0.6905` Brier) — zero loss vs RTX 5090 `bf16`.
  - **`L25-MLX-6bit` (`2.53 GB`) & `MLX-8bit` (`3.30 GB`):** `100% / 80.56% / 41.44%` (`0.0444` orig ECE on 8-bit).
  - **`L25-MLX-3bit` (`1.38 GB`):** `97.92% / 72.22% / 36.04%`.
  - **`2-bit` & `mixed_2_6`:** Degraded to `3/8` smoke accuracy because post-training 2-bit breaks Gemma 4 Per-Layer Embeddings (flagged experimental).
- **Browser WebGPU ONNX (`notebooks/export_l25_webgpu_q4_fp32act_colab.ipynb` + `scripts/export_onnx_browser.py`):**
  - Gemma 4 full-corpus `bf16` checkpoints can overflow `float16` (`> 65,504`); exporting in **`float32`** with **`--symmetric`** 4-bit (`MatMulNBits` + `GatherBlockQuantized`, `block_size=32`) and auto-excluding `head.dense` + `head.out_proj` avoids both `fp16` overflow and `onnxruntime-web@1.21.0`'s WebGPU asymmetric `zero_points` shader bug.
  - Head-to-head Official JevBench (`onnxruntime-gpu`): Old 100k ONNX (`100% / 70.83% / 38.74%`, `0.1071` orig ECE) vs **New Full-Corpus `L25-ONNX-Q4`** (**`100.0%` / `79.17%` / `42.34%`**, **`0.0463` orig ECE**, **`86.1%` paraphrase**, 0 failures across 231 tasks).
  - **Colab tip:** `MatMulNBitsQuantizer` on `embed_tokens_per_layer` `(262144, 6400)` peaks at ~18 GB RAM; use Colab **L4 GPU (53 GB RAM)** rather than 12 GB T4.
  - **HF Cache tip:** Pass `local_dir=...` to `snapshot_download()` when loading ONNX models with external `.data` files so ONNX Runtime's symlink security check passes.
- **Archived One-Off Notebooks (removed from `notebooks/`):** `train_colab.ipynb`, `train_early_exit_colab.ipynb`, `train_vastai.ipynb`, `quantize_and_benchmark_l25_full_colab.ipynb`, and `compare_l25_onnx_jevbench_colab.ipynb` (all superseded by the CLI scripts and the two kept notebooks: `Train_Jevma_L25_5090_VastAI_Local.ipynb` and `export_l25_webgpu_q4_fp32act_colab.ipynb`).
