# Training Log — `p-hoep/jevma-4-E2B-it`

Record each training run here so the final Hugging Face Model Card has exact, reproducible provenance.

## Environment & Hardware
- **Base Model:** `google/gemma-4-E2B-it`
- **Dataset:** `SargeDev/jev-distill-corpus-v3`
- **Platform:** Colab / Vast.ai (_fill in GPU model, e.g., L4 24GB / RTX 4090 / A100 40GB_)
- **PyTorch / Transformers / PEFT versions:** _fill in from notebook cell 1_

---

## Stage 1: Frozen-Backbone MLP Head Warmup
- **Config:** `configs/phase1_head.yaml`
- **Samples / Steps:** _TBD_
- **Runtime & Cost:** _TBD_
- **Best Val KL Loss:** _TBD_
- **Val Top-1 Accuracy / ECE:** _TBD_

## Stage 2: QLoRA Joint Optimization
- **Config:** `configs/phase2_qlora.yaml`
- **Samples / Epochs:** _TBD_
- **Runtime & Cost:** _TBD_
- **Best Val KL Loss:** _TBD_
- **Val Top-1 Accuracy / ECE:** _TBD_

## Stage 3: Metamorphic Consistency Alignment
- **Config:** `configs/phase3_consistency.yaml`
- **Steps / Lambda:** _TBD_
- **Runtime & Cost:** _TBD_
- **JevBench Strict (`tol=0.05`):** _TBD_
- **JevBench Relaxed (`tol=0.10`):** _TBD_

## Release Verification (`p-hoep/jevma-4-E2B-it`)
- [ ] Merged `bfloat16` parity check passed
- [ ] `reports/jevbench/` JSON archived
- [ ] `docs/MODEL_CARD_TEMPLATE.md` updated with final numbers and copied to `artifacts/jevma-4-E2B-it/README.md`
- [ ] Uploaded to `https://huggingface.co/p-hoep/jevma-4-E2B-it`
- [ ] Clean-runtime `Jevmma.from_pretrained("p-hoep/jevma-4-E2B-it")` smoke test passed
