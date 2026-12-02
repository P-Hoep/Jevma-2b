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
- [x] `docs/MODEL_CARD_TEMPLATE.md` updated with final measured metrics
- [ ] Uploaded to `https://huggingface.co/p-hoep/jevma-4-E2B-it` (`bf16`, `-4bit`, `-8bit`)
- [ ] Apple Silicon Mac MLX variants (`-MLX-4bit`, `-MLX-8bit`) exported & uploaded
- [ ] Clean-runtime `Jevmma.from_pretrained("p-hoep/jevma-4-E2B-it")` smoke test passed
