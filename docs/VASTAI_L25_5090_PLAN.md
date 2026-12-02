# Vast.ai RTX 5090 Training Plan — `p-hoep/jevma-4-E2B-it-L25` (Full Remaining ~641k Corpus)

This plan covers continuing training of your 25-layer early-exit model (**`p-hoep/jevma-4-E2B-it-L25`**) across the **entire remaining ~641,000 unseen samples** of `SargeDev/jev-distill-corpus-v3` (rows `100,000 → 741,000`) on a rented **1× NVIDIA RTX 5090 (32 GB)** orchestrated directly from your Mac.

---

## 1. Why RTX 5090 + Native `bfloat16` LoRA?
- **No 4-bit QLoRA overhead or merge drift:** `p-hoep/jevma-4-E2B-it-L25` is already pruned to 25 text-only layers (~6.2 GB in `bfloat16`). On a **32 GB RTX 5090**, native `bfloat16` LoRA + gradient checkpointing fits effortlessly at `batch_size=16` (`grad_accum=2`, effective batch `32`) — faster than 4-bit `bitsandbytes` and bit-for-bit exact upon `merge_and_unload()`.
- **Zero wasted compute:** Starts directly from `p-hoep/jevma-4-E2B-it-L25` (already trained on rows `0..100,000`) and slices `--start-sample 100000` so every step trains on fresh, unseen data while preserving the exact same leak-free `deterministic_split` validation bucket.
- **Estimated Time & Cost:**
  - **Training (~609k train rows after 5% val/ood split):** ~19,000 optim steps ≈ **4.5 – 6.5 hours** on 1× RTX 5090.
  - **Evaluation (1,000 val + 231 official JevBench tasks) + HF Upload:** ~10 minutes.
  - **Estimated Total Spend:** **~$2.50 – $4.50** (at ~$0.45–$0.70/hr on Vast.ai).

---

## 2. Orchestration Workflow (Run Locally on Mac)
Use [`notebooks/Train_Jevma_L25_5090_VastAI_Local.ipynb`](../notebooks/Train_Jevma_L25_5090_VastAI_Local.ipynb) — modeled directly on your `ascii-tune` Vast.ai orchestration notebook:

1. **Pre-flight (Cell 1–2):** Set `VAST_API_KEY`, `WANDB_API_KEY` (or `WANDB`), and `HF_TOKEN`; verify Vast.ai balance and auto-register `~/.ssh/id_ed25519.pub`.
2. **Search & Rent (Cell 3–4):** Query verified 1× `RTX_5090` (`gpu_ram>=30`, `cuda_vers>=12.8`, `disk_space>=80`, `reliability>=0.98`, `dph_total<=0.85`) with Docker image `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel`.
3. **Bootstrap & Detached Launch (Cell 5):**
   - Securely `scp` `.secrets.env` (`chmod 600`) to `/workspace/jevmma_l25_run/`.
   - Clone/pull `P-Hoep/Jevmma-2b` and `fstandhartinger/jevbench`, install dependencies.
   - Launch `scripts/train_vast_l25_5090.py` detached with `setsid nohup` (survives Mac sleep/disconnects!).
4. **Automated Remote Pipeline (`scripts/train_vast_l25_5090.py`):**
   - Native `bf16` LoRA continuation (`r=16`, `alpha=32`, `lora_lr=1.5e-4`, `head_lr=3e-4`, cosine decay to `0`) over rows `100,000 → end`.
   - Periodic validation every 1,500 optim steps (saving `best/` on lowest `val_kl_loss`) + live W&B telemetry (`vast-5090-L25-full741k`).
   - Exact `merge_and_unload()` into `bfloat16` + copy `decision_head.safetensors`, `jevmma.py`, `handler.py`, `LICENSE`.
   - Run `eval_calibration.py` (1,000 held-out val samples) + official **JevBench** (`easy`, `original`, `hard`) via local `serve.py`.
   - Generate updated `README.md` with measured L25-full741k JevBench scores and upload directly to `p-hoep/jevma-4-E2B-it-L25` (when `HF_TOKEN` is set).
   - Write `DONE.json` (or `FAILED.json` on exception).
5. **Monitor, Pull & Auto-Destroy (Cell 6–9):**
   - Poll live GPU stats, `train.log` tail, and running `$` cost from your Mac.
   - `rsync` reports, JevBench JSONs, and logs back to `./runs/vast_l25_5090/`.
   - Immediately destroy the Vast.ai instance (plus standalone Cell 9 emergency kill-all).
6. **Optional Post-Run Mac Export:**
   ```bash
   python scripts/export_mlx_mac.py \
       --source p-hoep/jevma-4-E2B-it-L25 \
       --base-hf-repo p-hoep/jevma-4-E2B-it-L25 \
       --bits 4 --upload
   ```
   Creates an ultra-compact **~1.7 GB Apple Silicon MLX 4-bit** L25 model!

---

## 3. Target Success Criteria (vs. L25-100k Baseline)
| Metric | L25 (100k Colab Baseline) | L25 Full-741k Target (RTX 5090) |
| :--- | :---: | :---: |
| **JevBench `easy`** | `100.00%` (`Brier 0.0116`, `ECE 0.0421`) | `100.00%` |
| **JevBench `original`** | `73.61%` (`ECE 0.1265`) | **`80% – 85%+`** (`ECE < 0.09`) |
| **JevBench `hard`** | `36.94%` (`Brier 0.7268`) | **`43% – 50%+`** |
| **p50 Latency** | `52 ms` (L4) | **`~20 – 30 ms`** (RTX 5090) / `52 ms` (L4) |

---

## 4. Current Execution Status

- **Status:** **IN PROGRESS** — Full remaining ~641k-row Phase 2 run launched detached on Vast.ai RTX 5090 instance `63738673`.
- **Active Run Config:** `BATCH_SIZE=32`, `GRAD_ACCUM_STEPS=1` (effective batch `32`), `16,411` total optimizer steps, measured throughput `~1.41–1.45 s/step` (ETA `~6.3–6.5 hrs`, est. cost `~$3.00–$3.50`).
- **Bootstrap Fixes Applied (Cell 5):**
  1. Excluded `torch` from `pip install -U` (`grep -v '^torch'` + `pip install --no-deps -e`) and uninstalled `torchvision`/`torchaudio` to preserve the container's CUDA 12.8 PyTorch build and prevent `RuntimeError: operator torchvision::nms does not exist`.
  2. Uninstalled `brotlipy`/`brotlicffi` and force-reinstalled `Brotli` to fix `httpx2` `TypeError: process() takes no keyword arguments` during Hugging Face downloads.
- **Completed 5,000-Sample Smoke Test (17.0 min, `$0.14`, `HF_OUTPUT_REPO_ID=""`):**
  - **1,000-sample Validation:** `top1_accuracy = 76.70%`, `val_kl_loss = 0.1086`, `l1_prob_error = 0.2275`, `ece = 0.1355`, `p50 = 17.16 ms`, `p95 = 19.80 ms`, `peak_vram_gb = 6.551 GB`.
  - **Official JevBench (RTX 5090):** `easy = 100.0%` (`ECE 0.0461`, `17.96 ms` p50), `original = 70.83%` (`ECE 0.1582`, `17.95 ms` p50), `hard = 41.44%` (`ECE 0.1391`, `20.75 ms` p50).
- **Remaining Steps:**
  - [ ] Wait for `DONE.json` on instance `63738673` (~6.3–6.5 hrs) and verify HF upload to `p-hoep/jevma-4-E2B-it-L25`.
  - [ ] Run Cell 7 (`rsync` reports/JevBench JSONs to `./runs/vast_l25_5090/`) and Cell 8 (destroy instance `63738673`).
  - [ ] Commit Cell 5 bootstrap fixes in `notebooks/Train_Jevma_L25_5090_VastAI_Local.ipynb` and update final metrics in `PLAN.md` & `docs/TRAINING_LOG.md`.
  - [ ] *(Optional)* Decide whether to run Phase 3 metamorphic consistency alignment and/or export Mac MLX 4-bit L25 variant.
