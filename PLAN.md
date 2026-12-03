# Jevma-4-E2B-it (`p-hoep/jevma-4-E2B-it`): End-to-End Implementation, Training & Hugging Face Publishing Plan

This document outlines the complete roadmap for modifying [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) into **Jevma-4-E2B-it**—a single-pass, calibrated **Jev (System 1) probabilistic decision model**—training it on **Google Colab** or **Vast.ai**, benchmarking it on **JevBench**, and publishing it cleanly to **Hugging Face** (`p-hoep/jevma-4-E2B-it`) and **GitHub**.

> **IMPORTANT — Task Tracking & Agent Handoff Rule:**
> 1. **Check off every completed item** (`- [ ]` → `- [x]`) in the **Master Execution Checklist (Section 10)** as soon as it is finished.
> 2. **Add context notes under every task** explaining what was completed, which files/checkpoints/metrics were produced, any edge cases or workarounds encountered, and what the next session/model needs to know to continue cleanly.

---

## 1. Reference Review (from `links.txt` & `Qjev.md`)

| Reference | Role in This Project |
| :--- | :--- |
| **[Gemma Tuning Hub](https://gemma.ai/tuning/#whats-next)** | Official Google Gemma fine-tuning best practices: SFT, LoRA/QLoRA hyperparameters, chat-turn formatting, prompt masking, `transformers`/`TRL`/`Unsloth` workflows, and post-tuning evaluation & export. |
| **[AnkitNayak-dev/QJev-1.5B (HF)](https://huggingface.co/AnkitNayak-dev/QJev-1.5B)** & **[GitHub](https://github.com/AnkitNayak-dev/QJev-1.5B)** | Architectural and training blueprint: couples a 2-layer `float32` MLP `DecisionHead` to the final hidden state of a transformer backbone for single-pass (~30–40 ms) calibrated probability distributions over 2–10 choices; 3-phase training pipeline; JevBench reporting; FastAPI microservice (`serve.py`), HF Inference Endpoint `handler.py`, and multi-variant HF model family packaging. |
| **`SargeDev/jev-distill-corpus-v3`** | ~741k-row distillation dataset containing `noul` (binary `[P(false), P(true)]`) and `choice` (2–10 option probability distributions) distilled from teacher Jev decision models. |
| **[fstandhartinger/jevbench](https://github.com/fstandhartinger/jevbench)** | Official JevBench metamorphic evaluation harness (`jevbench-mini`: 240 cases, 50 scored relations, 1,468 trials) measuring strict (`tol=0.05`) and relaxed (`tol=0.10`) calibration & coherence across 7 formal dimensions. |

---

## 2. Phase 0: Pre-Flight Decisions & Repository Setup

### 2.1 Locked Configuration & Base Model
The following core project targets are locked in:

- **Base Model:** [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it)
  - **License:** Apache 2.0
  - **Architecture:** `Gemma4ForConditionalGeneration` (`model_type: gemma4`, loaded via `AutoModelForMultimodalLM`)
  - **Text Backbone Specs (`config.text_config`):** `hidden_size = 1536`, `num_hidden_layers = 35`
  - **Single-Pass Strategy:** Invoke the language model decoder directly for text inputs (skipping vision/audio encoders and the vocabulary `lm_head` projection) and feed the last non-padding token's 1536-dim hidden state into the `float32` `DecisionHead`.
- **Target Hugging Face Repository:** [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it)
- **Compute Strategy:** Colab-first (`notebooks/train_colab.ipynb`) with a parallel Vast.ai notebook (`notebooks/train_vastai.ipynb`) for unattended full-corpus Phase 2 runs.

> **Design rule:** `DecisionHead` reads `hidden_size` dynamically from `config.text_config.hidden_size` (falling back to `config.hidden_size`) and persists it in `decision_head_config.json`.

### 2.2 Accounts, Credentials & Tracking
1. **Hugging Face Account & Token:** Create a fine-grained HF Write token (`HF_TOKEN`). If using `google/gemma-2-2b-it`, accept the license agreement on the model page first.
2. **Experiment Tracking (Recommended):** Set up a free Weights & Biases (`wandb`) project (e.g., `jevmma-2b`) to log KL loss, Expected Calibration Error (ECE), learning rate, and validation accuracy across all 3 training phases.
3. **Target Repository Structure (`Jevmma-2b`):**
   ```text
   Jevmma-2b/
   ├── PLAN.md                      # This roadmap
   ├── README.md                    # GitHub repo overview & quickstart
   ├── LICENSE                      # Apache 2.0 (plus base model license notice)
   ├── requirements.txt             # Core training & inference dependencies
   ├── configs/
   │   ├── phase1_head.yaml         # Frozen-backbone MLP warmup config
   │   ├── phase2_qlora.yaml        # Joint QLoRA + head training config
   │   └── phase3_consistency.yaml  # Metamorphic consistency alignment config
   ├── src/jevmma/
   │   ├── __init__.py
   │   ├── modeling.py              # DecisionHead + JevmmaModel wrapper
   │   ├── prompting.py             # Canonical System 1 prompt formatter
   │   ├── dataset.py               # jev-distill-corpus-v3 loader & collator
   │   └── losses.py                # Masked KL-div + Phase 3 symmetric consistency loss
   ├── scripts/
   │   ├── prepare_data.py          # Dataset validation, filtering & train/val/OOD splits
   │   ├── train_phase1.py          # Stage 1: Head warmup
   │   ├── train_phase2.py          # Stage 2: QLoRA joint training
   │   ├── train_phase3.py          # Stage 3: Consistency alignment
   │   ├── merge_and_export.py      # Merge LoRA -> bf16, save LoRA & 4-bit variants
   │   ├── eval_calibration.py      # Validation accuracy, ECE, latency & VRAM profiling
   │   └── publish_hf.py            # Automated HF Hub upload & verification
   ├── serve.py                     # FastAPI server (/v1/decide, /v1/systemone, /v1/chat/completions)
   ├── handler.py                   # Hugging Face Inference Endpoints custom handler
   ├── notebooks/
   │   └── train_jevmma_colab.ipynb # End-to-end Colab runner
   ├── docs/
   │   ├── MODEL_CARD_TEMPLATE.md   # Hugging Face README.md (with YAML frontmatter)
   │   ├── ARCHITECTURE.md          # Detailed model & head specification
   │   └── TRAINING_LOG.md          # Hyperparameters, hardware, costs & run logs
   ├── reports/jevbench/            # Archived machine-readable JevBench JSON outputs
   └── tests/                       # Unit tests for masking, head parity, prompting, API
   ```

---

## 3. Phase 1: Compute Environment Setup (Colab vs. Vast.ai)

### 3.1 Platform Comparison & Recommendation

| Factor | Google Colab (Pro / Pro+) | Vast.ai (On-Demand / Interruptible) |
| :--- | :--- | :--- |
| **Best GPU Tier** | L4 (24 GB) or A100 (40 GB) | RTX 4090 (24 GB, ~$0.30–$0.45/hr) or A100 80 GB (~$0.90–$1.40/hr) |
| **Session Limits** | Idle disconnects & ~12–24h max runtime | Persistent until stopped; full SSH + `tmux` |
| **Storage** | Ephemeral local disk; mount Google Drive for checkpoints | Persistent container disk (provision 60–100 GB) |
| **Best Used For** | Prototyping, Phase 1 warmup, Phase 3 alignment, quick JevBench runs | Full Phase 2 QLoRA run across 655k–741k samples |

- **Recommended workflow:** Develop & verify on **Colab (L4/A100)** with a 10k-sample smoke test, then run full **Phase 2** on **Vast.ai (1× A100 80GB or RTX 4090 24GB)** inside `tmux`, syncing checkpoints to a private Hugging Face repo every N steps so no progress is ever lost.

### 3.2 Environment & Dependencies
1. Use Python 3.10–3.12 and PyTorch 2.4+ with CUDA 12.1+.
2. Core packages:
   - `torch`, `transformers` (latest version supporting chosen Gemma family), `accelerate`, `peft`, `bitsandbytes`, `safetensors`, `datasets`, `huggingface_hub`
   - `fastapi`, `uvicorn`, `pydantic` (for `serve.py` and JevBench evaluation)
   - `wandb`, `scikit-learn`, `numpy`, `pyyaml`, `tqdm`
3. **Gemma-specific attention note:** For `gemma-2-2b-it`, use `attn_implementation="eager"` or verify FlashAttention-2 / SDPA compatibility with logit soft-capping during training so gradients remain numerically stable.

---

## 4. Phase 2: Architecture Modification (Gemma 2B → Jevmma-2B)

### 4.1 Single-Pass Decision Architecture
Instead of generating tokens autoregressively, Jevmma-2B runs a **single forward pass** through the Gemma transformer backbone (skipping the large vocabulary `lm_head` projection during inference) and passes the **final non-padding token's hidden state** into a lightweight calibrated MLP head:

```text
[Canonical System 1 Prompt: Context + Formatted Candidate Choices (2..10)]
                                    │
                                    ▼
             ┌─────────────────────────────────────────────┐
             │  Gemma 2B Transformer Backbone (bfloat16)   │
             │  (QLoRA adapted in Phase 2, merged at end)  │
             └──────────────────────┬──────────────────────┘
                                    │ Final non-pad token hidden state (dim = H)
                                    ▼
             ┌─────────────────────────────────────────────┐
             │           LayerNorm(H)  [float32]           │
             └──────────────────────┬──────────────────────┘
                                    │
                                    ▼
             ┌─────────────────────────────────────────────┐
             │     Linear(H -> 512) + GELU + Dropout(0.1)  │
             └──────────────────────┬──────────────────────┘
                                    │
                                    ▼
             ┌─────────────────────────────────────────────┐
             │  Linear(512 -> 10) + Dynamic Logit Masking  │
             └──────────────────────┬──────────────────────┘
                                    │ Masked slots (idx >= num_choices) set to -1e4
                                    ▼
             [Softmax -> Calibrated Probability Distribution]
```

### 4.2 Critical Implementation Details
1. **Last-Token Pooling:** With batched training (right-padding or left-padding), index the exact last non-padding token per sequence using `attention_mask` (never blindly take `[:, -1, :]` if right-padding is used). Standardize on **left-padding** or explicit index gathering (`seq_lens = attention_mask.sum(dim=1) - 1`).
2. **Precision Strategy:** Keep backbone weights in `bfloat16` (or 4-bit NF4 during QLoRA) and keep `DecisionHead` strictly in `float32` during training and calibration (cast hidden state `.float()` before entering `DecisionHead`) to preserve fine-grained probability calibration.
3. **Canonical Prompt Template (`prompting.py`):**
   - Use a single deterministic prompt formatter shared across training, `jevmma.py`, `serve.py`, and `handler.py`.
   - Format both `noul` (binary True/False) and `choice` (2–10 numbered/lettered options) consistently, respecting Gemma's chat turn tokens (`<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`).
4. **Weight Serialization Contract:**
   - Backbone saved via standard `save_pretrained()` (`model*.safetensors`, `config.json`, tokenizer files).
   - Decision head saved separately as `decision_head.safetensors` alongside `decision_head_config.json` (`hidden_size`, `intermediate_size: 512`, `max_choices: 10`, `dropout: 0.1`, `prompt_format_version`).

---

## 5. Phase 3: Dataset Preparation (`SargeDev/jev-distill-corpus-v3`)

1. **Inspect & Audit Dataset:**
   - Download `SargeDev/jev-distill-corpus-v3` (~741k rows) and inspect all columns, task types (`noul` vs `choice`), choice-count distribution (2 to 10), token length distribution under the Gemma tokenizer, and any NaN/malformed probability vectors.
2. **Clean & Normalize Targets:**
   - Filter out any samples with `< 2` or `> 10` choices, empty context, or invalid probability distributions.
   - Re-normalize target probability vectors to sum to `1.0` (`float32`), clamp tiny numerical noise (`eps = 1e-7`), and pad target vectors to length `10` with zeros while storing `num_choices`.
3. **Splits (No Leakage):**
   - Create deterministic splits (fixed seed) grouped by underlying scenario/context so paraphrases or permutations do not leak across splits:
     - **Train (~95%)**
     - **In-Distribution Validation (~2.5%)**
     - **Out-of-Distribution / Held-out Domain Split (~2.5%)**
4. **Token Length Budgeting:**
   - Measure 95th and 99th percentile token lengths (typically `max_length=512` or `1024`). Use dynamic padding per batch in the data collator to maximize GPU throughput.

---

## 6. Phase 4: Three-Stage Training Pipeline

### Stage 1: MLP Decision Head Warmup (Frozen Backbone)
- **Goal:** Teach the randomly initialized `DecisionHead` to read Gemma's pretrained final hidden states without corrupting backbone representations.
- **Trainable params:** `DecisionHead` only (~1.2M params); Gemma backbone completely frozen (`requires_grad=False`, `bfloat16`).
- **Loss:** Masked KL-Divergence between predicted `log_softmax(masked_logits)` and teacher `target_probs` (equivalent to soft cross-entropy up to an entropy constant).
- **Suggested Hyperparameters:**
  - Effective batch size: 32–64
  - Optimizer: AdamW (`lr=1e-3`, `weight_decay=0.01`, cosine schedule, 5% warmup)
  - Duration: ~30k–50k steps (or until validation KL/ECE plateaus)
- **Exit Criteria:** Validation KL loss and ECE stabilize; model beats random baseline significantly on both `noul` and `choice` splits.

### Stage 2: QLoRA Joint Optimization (Full Corpus)
- **Goal:** Adapt Gemma's internal representations for probabilistic decision reasoning and out-of-distribution generalization.
- **Setup:**
  - Load Gemma backbone in 4-bit NF4 (`bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.bfloat16`) with gradient checkpointing enabled.
  - Attach LoRA adapters (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) targeting `q_proj, k_proj, v_proj, o_proj` (and optionally `gate_proj, up_proj, down_proj` if VRAM permits).
  - Load Stage 1 `decision_head.safetensors` and train jointly.
- **Suggested Hyperparameters:**
  - Differential learning rates: `2e-4` for LoRA parameters, `5e-4` for `DecisionHead`
  - Effective batch size: 32–64 (via gradient accumulation)
  - Scheduler: Cosine decay with 3% warmup, gradient clipping `1.0`
  - Duration: 1 full epoch over the cleaned ~655k–741k corpus
  - Checkpointing: Save every 5,000 steps + push best checkpoint to private HF repo.
- **Exit Criteria:** Strong drop in validation KL loss & ECE and major OOD accuracy gain over Stage 1.

### Stage 3: Cross-Format Metamorphic Consistency Alignment
- **Goal:** Directly optimize the 7 formal JevBench metamorphic dimensions (permutation invariance, option key renaming, boolean probe equivalence, subset conditioning, partition conservation).
- **Method:**
  - Construct paired/grouped metamorphic training batches from the dataset:
    1. **Choice Permutation Pairs:** Same scenario with options shuffled -> symmetric KL loss between aligned output distributions.
    2. **Subset Conditioning (CHO.conditioning):** Remove an irrelevant/low-probability option -> remaining options' renormalized probabilities must match the full distribution's conditional probabilities.
    3. **Boolean Probes (REP.type):** Convert a multi-option choice into binary `noul` probes -> marginal probabilities align.
    4. **Key Renaming (REP.invariance):** Swap `A/B/C` vs `1/2/3` labels -> identical output distribution.
  - Combined loss: `L_total = L_distill_KL + lambda_cons * L_symmetric_consistency` (e.g., `lambda_cons` in `0.2–0.5`).
- **Suggested Hyperparameters:**
  - Lower learning rate (`5e-5` LoRA, `1e-4` head)
  - Duration: ~1,250–2,500 steps
- **Exit Criteria:** Measurable improvement on JevBench strict (`tol=0.05`) score across `CHO.conditioning`, `MEA.partition`, `REP.type`, and `REP.equivariance` without degrading base accuracy.

### (Optional) Stage 4: Abliteration Variant
- If you also want an unaligned/uncensored variant (e.g., `Jevmma-2B-Abliterated` for emergency/security triage like QJev), apply directional refusal-vector orthogonalization (Arditi et al., 2024) across middle-to-late Gemma layers (`self_attn.o_proj` and `mlp.down_proj`) while leaving `decision_head.safetensors` untouched, then verify on safety-boundary vs. control scenarios.

---

## 7. Phase 5: Merging, Exporting & Model Family Packaging

1. **Merge LoRA into Full Precision (`bfloat16`):**
   - Load the original `bfloat16` base Gemma model (not 4-bit), load the Phase 3 PEFT adapter, run `model = model.merge_and_unload()`, and save to `artifacts/Jevmma-2B/`.
   - Copy `decision_head.safetensors`, `decision_head_config.json`, tokenizer files, `jevmma.py`, and `handler.py`.
2. **Parity Verification Test:**
   - Run 100 validation prompts through both the unmerged QLoRA model and the merged `bfloat16` model; assert max probability delta is within expected quantization tolerance and top-1 agreement is >99%.
3. **Create Model Family Variants (optional but recommended):**
   - `<hf-user>/Jevmma-2B` — Flagship fused `bfloat16` + `decision_head.safetensors`
   - `<hf-user>/Jevmma-2B-LoRA` — Lightweight PEFT adapter + `decision_head.safetensors`
   - `<hf-user>/Jevmma-2B-4bit` — Pre-quantized NF4 backbone + `decision_head.safetensors`

---

## 8. Phase 6: Evaluation & JevBench Benchmarking

1. **Implement Serving Layer (`serve.py`):**
   - Expose three endpoints:
     - `POST /v1/decide` — Native decision API returning `best_choice`, `confidence`, `probabilities`, and `latency_ms`.
     - `POST /v1/systemone` — Official JevBench / BenchmarkHeaven protocol endpoint.
     - `POST /v1/chat/completions` — OpenAI-compatible wrapper for agent drop-in use.
2. **Run Official JevBench (`fstandhartinger/jevbench`):**
   - Start `serve.py` locally (or on Vast.ai/Colab GPU).
   - Run `jevbench-mini` (240 cases, 50 relations, 1,468 trials) at both **strict (`tol=0.05`)** and **relaxed (`tol=0.10`)** tolerances.
   - Record all 7 metamorphic dimension scores (`BAT.isolation`, `REP.type`, `REP.invariance`, `LOG.bounds`, `CHO.conditioning`, `REP.equivariance`, `MEA.partition`) for **Phase 2 (pre-consistency)** vs. **Phase 3 (post-consistency)**.
3. **Profile Performance:**
   - Measure median (p50) and p95 single-pass latency (ms), throughput (decisions/sec), disk footprint (GB), and peak GPU VRAM (GB) on documented hardware (e.g., RTX 4090 / L4 / A100).
4. **Archive Artifacts:**
   - Save machine-readable JSON summaries to `reports/jevbench/` so all numbers in the Model Card are 100% reproducible.

---

## 9. Phase 7: Documentation & Proper Hugging Face Publishing

### 9.1 Required Files in the Hugging Face Model Repo
Ensure the published HF repository contains:
- `README.md` — Complete Model Card with valid YAML metadata frontmatter
- `config.json`, `generation_config.json`, `model*.safetensors`, `model.safetensors.index.json` (if sharded)
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`
- `decision_head.safetensors` & `decision_head_config.json`
- `jevmma.py` — Minimal standalone Python loader (`Jevmma.from_pretrained(...)`)
- `handler.py` — `EndpointHandler` for Hugging Face Inference Endpoints
- `LICENSE` (and `NOTICE` if applicable)

### 9.2 Hugging Face Model Card YAML Frontmatter Checklist
Include complete metadata at the top of the HF `README.md` so Hugging Face properly indexes the model tree, dataset links, tags, and evaluation metrics:
```yaml
---
language:
  - en
license: apache-2.0 # or gemma if using gemma-2-2b-it
base_model:
  - google/gemma-4-E2B-it # update to chosen base model
datasets:
  - SargeDev/jev-distill-corpus-v3
library_name: transformers
pipeline_tag: text-classification
tags:
  - gemma
  - decision-making
  - decision-model
  - ai-agents
  - action-selection
  - probabilistic-reasoning
  - low-latency
  - qlora
  - jevbench
  - jev
model-index:
  - name: Jevmma-2B
    results:
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench-Mini
          type: jevbench-mini
        metrics:
          - name: Strict Calibration Score (tol=0.05)
            type: accuracy
            value: 0.00 # fill after Phase 6 evaluation
          - name: Relaxed Calibration Score (tol=0.10)
            type: accuracy
            value: 0.00 # fill after Phase 6 evaluation
---
```

### 9.3 Model Card Content Checklist
1. **Overview & Key Characteristics:** Single-pass latency, calibrated probabilities, dynamic 2–10 choices, precision (`bf16` backbone + `fp32` head).
2. **Important Inference Notice:** Clearly state that standard `pipeline("text-classification")` will not automatically load `decision_head.safetensors`, and provide both the 1-line `Jevmma.from_pretrained(...)` SDK snippet and a zero-dependency PyTorch snippet.
3. **Architecture Diagram:** Clear ASCII/Mermaid diagram showing the Gemma 2B backbone + 2-layer MLP `DecisionHead`.
4. **Training Summary:** Reference all 3 phases, `SargeDev/jev-distill-corpus-v3`, hardware used, and link to `docs/TRAINING_LOG.md`.
5. **Reproducible Benchmarks:** Comparison table (including `QJev-1.5B`, `decision-2b`, `pjev-2b`, etc.), 7-dimension metamorphic consistency breakdown (Phase 2 vs. Phase 3), and hardware measurement conditions.
6. **Serving & Deployment:** `serve.py` cURL examples, HF Inference Endpoints (`handler.py`), and GGUF/vLLM clarification note.
7. **Limitations, Bias & Licensing:** Proper attribution to Google Gemma, `SargeDev/jev-distill-corpus-v3`, `AnkitNayak-dev/QJev-1.5B`, and `fstandhartinger/jevbench`, plus BibTeX citation.

### 9.4 Publish & Smoke-Test Verification
1. Upload via `scripts/publish_hf.py` using `huggingface_hub.HfApi().upload_folder(...)` (never push large weights via raw git without Xet/LFS).
2. Open a fresh Python environment (or clean Colab runtime), run `Jevmma.from_pretrained("<hf-user>/Jevmma-2B")`, execute a sample `decide()` call, and verify:
   - Model downloads cleanly with no missing files
   - Probabilities sum to `1.0`
   - Dynamic masking works for 2, 4, and 10 choices
   - HF Model Card renders cleanly (YAML tags, `base_model` tree link, dataset link, and benchmark table).

---

## 10. Master Execution Checklist & Progress Log

> **Rule:** Check off each item (`- [x]`) upon completion and fill in `Notes:` with concrete context (files touched, metrics, hardware, issues resolved) so any model or human picking up the project has complete continuity.

### Phase 0: Pre-Flight & Scaffolding
- [x] **0.1 Review reference links (`links.txt`, `Qjev.md`) & lock base model / HF target**
  - _Notes:_ Locked `google/gemma-4-E2B-it` (Apache 2.0, `text_config.hidden_size=1536`, 35 layers) as base model and `p-hoep/jevma-4-E2B-it` as target HF repo. Colab selected as primary training target with Vast.ai notebook also prepared.
- [x] **0.2 Scaffold core package (`src/jevmma/`), configs, scripts, serving, docs & tests**
  - _Notes:_ Created `src/jevmma/{modeling,prompting,dataset,losses}.py`, `configs/phase{1_head,2_qlora,3_consistency}.yaml`, `scripts/{train_phase1,train_phase2,train_phase3,merge_and_export,eval_calibration,publish_hf}.py`, `jevmma.py`, `handler.py`, `serve.py`, `README.md`, `LICENSE`, `docs/{MODEL_CARD_TEMPLATE,ARCHITECTURE,TRAINING_LOG}.md`, and `tests/test_jevmma.py`. Verified all Python files compile via `py_compile`.
- [x] **0.3 Prepare Google Colab and Vast.ai notebooks**
  - _Notes:_ Created `notebooks/train_colab.ipynb` (Drive mount + `SMOKE_TEST` toggle + HF publish) and `notebooks/train_vastai.ipynb` (`/workspace` + `tmux` guidance). Verified both parse as valid `nbformat 4` JSON.
- [x] **0.4 Push repository to GitHub & configure HF / W&B secrets**
  - _Notes:_ Pushed to `https://github.com/P-Hoep/Jevmma-2b` (`main`). Wired W&B tracking (`src/jevmma/tracking.py`) into `train_phase1.py`, `train_phase2.py`, `train_phase3.py`, and both notebooks reading the `WANDB` secret (mapped to `WANDB_API_KEY`) alongside `HF_TOKEN`. User has `WANDB` secret configured; push these W&B updates before running Colab.

### Phase 1–3: Environment, Dataset & Smoke Test
- [x] **1.1 Run unit tests (`pytest -q`) in target GPU environment**
  - _Notes:_ Repo made public at `P-Hoep/Jevmma-2b`. Fixed root `jevmma.py` import shadowing by moving standalone HF SDK to `hf_bundle/jevmma.py`. Colab Cell 2 installs and tests ran cleanly.
- [x] **1.2 Verify `google/gemma-4-E2B-it` hidden-state extraction & `SargeDev/jev-distill-corpus-v3` schema**
  - _Notes:_ Verified `google/gemma-4-E2B-it` loads cleanly on Colab (`10.2G` safetensors, 1951 tensors) and `SargeDev/jev-distill-corpus-v3` normalizes cleanly. W&B synced to `https://wandb.ai/spirit-train/jevma-4-E2B-it`.
- [x] **1.3 Run end-to-end Colab `SMOKE_TEST = True` (Phases 1 → 2 → 3 → Merge)**
  - _Notes:_ Completed end-to-end on Colab L4 (22 GiB). Phase 1 (50 steps) hit `val_kl_loss=0.3824`, `top1_accuracy=43.4%`, `ece=0.1288`. Fixed Phase 2 `Gemma4ClippableLinear` error via `resolve_lora_target_modules()`, fixed Phase 3 OOM by enabling gradient checkpointing + `batch_size=2, grad_accum_steps=8`, and fixed Colab's pre-installed `torchao==0.10.0` merge conflict via `pip uninstall -y torchao`. Head-to-head smoke-test benchmark (50 val samples, `scripts/benchmark_vs_base.py`): **Jevma-4-E2B-it** hit **54.0% top-1 accuracy** (vs **6.0%** base Gemma 4 E2B), **100% native structured output** (vs **10%** parseable), **ECE 0.1269**, **68.05 ms p50 / 76.51 ms p95** (vs **77.66 ms p50 / 1092.94 ms p95** base — **14.3x faster p95**). Ready for full training run.

### Phase 4: Full 3-Stage Training
- [x] **4.1 Stage 1 — Frozen-backbone MLP `DecisionHead` warmup (`train_phase1.py`)**
  - _Notes:_ Completed on Colab L4 in 1h12m (4,000 steps, 100k samples, W&B run `1vwdxb2e`). Best val KL loss broke below 0.30 (**`0.2997`** at Step 3000, `l1_prob_error=0.5013`, `ece=0.0797`, `top1_accuracy=60.85%`; Step 4000 hit `top1_accuracy=64.65%`, `val_kl=0.3012`). Best head saved to `/content/drive/MyDrive/jevma-4-E2B-it/checkpoints/phase1_head/best`.
- [x] **4.2 Stage 2 — QLoRA joint optimization (`train_phase2.py`)**
  - _Notes:_ Completed full 150k-sample epoch on Colab L4 in 9h15m (4,430 optim steps, W&B run `nkhs052h`). Val KL dropped cleanly `0.2117 -> 0.1553 -> 0.1318 -> 0.1160`, L1 prob error `0.400 -> 0.250`, top-1 accuracy `75.95%` (Step 3000) / `75.40%` (Step 4000), final train KL `0.0392`. Both `best/` and `final/` saved to Google Drive.
- [x] **4.3 Stage 3 — Metamorphic cross-format consistency alignment (`train_phase3.py`)**
  - _Notes:_ Tested Phase 3 (`bwqgpj77`, 1,500 steps, fixed cosine LR decay to 0): improved over v1 (`67.9% -> 71.9%`, `val_kl 0.218 -> 0.202`), but still underperformed merged Phase 2 (`75.0%` top-1, `0.1323` val KL, `0.2613` L1, `0.1089` ECE) due to introducing unseen `numeric`/`index` key styles with small `batch_size=2`. Selected **merged Phase 2 (`phase2_qlora/final`)** as the superior release candidate.

### Phase 5–6: Merge, Calibration & JevBench Evaluation
- [x] **5.1 Merge LoRA into `bfloat16` & verify parity (`merge_and_export.py`)**
  - _Notes:_ Merged `phase2_qlora/final` into `bfloat16` `google/gemma-4-E2B-it` cleanly (`artifacts/jevma-4-E2B-it-p2check`). Verified strong parity with QLoRA Phase 2 (`val_kl=0.1323` vs `0.1160`, `top1_accuracy=75.0%` vs `75.4%`, `l1_prob_error=0.2613`, `ece=0.1089`).
- [x] **6.1 Run calibration, latency (p50/p95) & peak VRAM profiling (`eval_calibration.py`)**
  - _Notes:_ Evaluated merged Phase 2 (`jevma-4-E2B-it-p2check`) on 1,000 val samples (150k split) on Colab L4: `top1_accuracy=75.0%`, `val_kl_loss=0.1323`, `l1_prob_error=0.2613`, `ece=0.1089`, `latency_p50_ms=70.28 ms`, `latency_p95_ms=88.78 ms`, `peak_vram_gb=9.942 GB` (pre-pruning).
- [x] **6.2 Run official JevBench (`fstandhartinger/jevbench`) against `serve.py`**
  - _Notes:_ Completed all 693 public trials across `pruned-bf16`, `pruned-8bit`, and `pruned-4bit` (`0` failures, `100.0%` strict schema validity). Results: `pruned-bf16` (`easy 100.0%`, `original 81.94% / ECE 0.0988 / 77.8% paraphrase`, `hard 41.44%`, `73 ms` p50); `pruned-8bit` (`easy 97.92%`, `original 81.94% / ECE 0.0709`, `hard 41.44%`, `323 ms` p50); `pruned-4bit` (`easy 100.0%`, `original 77.78% / ECE 0.1371 / 77.8% paraphrase`, `hard 36.04%`, `118 ms` p50). Full JSON reports saved on Drive under `reports/jevbench/`.

### Phase 7: Documentation, Pruning/Quantization & Hugging Face Publishing
- [x] **7.1 Finalize `docs/TRAINING_LOG.md` & HF Model Card (`artifacts/jevma-4-E2B-it/README.md`)**
  - _Notes:_ Populated `docs/MODEL_CARD_TEMPLATE.md` and `docs/TRAINING_LOG.md` with all verified Colab L4 metrics (`75.0%` val top-1, `0.1323` val KL, `0.2613` L1, `0.1089` ECE, `70.28 ms` p50, head-to-head `70.0%` vs `6.0%` base Gemma 4 E2B, `13.6x` faster p95, `0.000000` pruning parity diff, and exact disk sizes).
- [x] **7.2 Prune vision/audio towers & `lm_head`, quantize CUDA variants (`bf16`, `8-bit`, `4-bit`) & publish (`scripts/prune_and_quantize.py`)**
  - _Notes:_ Published all 3 pruned text-only (`540` tensors, `0.000000` parity diff) repos live to Hugging Face Hub with full JevBench & quantization Model Cards: `p-hoep/jevma-4-E2B-it` (`8.65 GB`), `p-hoep/jevma-4-E2B-it-8bit` (`6.91 GB`), and `p-hoep/jevma-4-E2B-it-4bit` (`6.06 GB`). Verified clean Hub download of `p-hoep/jevma-4-E2B-it-4bit` (`540/540` weights + `3.18 MB` `decision_head.safetensors`), passing 2/4/10-choice dynamic masking (`sum=1.0000`, `117 ms` warm latency).
- [x] **7.3 Export & publish Apple Silicon Mac MLX variants (`scripts/export_mlx_mac.py`)**
  - _Notes:_ Exported & published natively on Apple Silicon (`mlx-lm 0.31.3`, Python 3.12): `p-hoep/jevma-4-E2B-it-MLX-4bit` (**`2.46 GB`**, 4.501 bpw) and `p-hoep/jevma-4-E2B-it-MLX-8bit` (**`4.61 GB`**, 8.500 bpw), each bundling `jevmma_mlx.py` + unquantized `float32` `decision_head.safetensors`.
- [x] **7.4 Clean-runtime download & inference verification (CUDA + Mac MLX)**
  - _Notes:_ Both CUDA (`p-hoep/jevma-4-E2B-it-4bit`, 2/4/10 choices, `sum=1.0000`, `117 ms` L4) and Apple Silicon Mac MLX (`p-hoep/jevma-4-E2B-it-MLX-4bit`, `2.46 GB`, full 231-task official JevBench: **`easy 100.0%`**, **`original 81.94% / 77.8% paraphrase`**, **`hard 39.64% / Brier 0.7175`**, `100.0%` strict schema validity) verified end-to-end! Entire v1 model family (5 repos: `bf16`, `8bit`, `4bit`, `MLX-4bit`, `MLX-8bit`) is live on Hugging Face Hub.
- [ ] **7.5 (Optional) Submit `p-hoep/jevma-4-E2B-it` to the Official JevBench Leaderboard (`fstandhartinger/jevbench`)**
  - _Notes:_ _Pending — decide whether to submit v1 (150k slice) now or wait for v2 (full 741k corpus). When submitting via GitHub Issue on `https://github.com/fstandhartinger/jevbench`, include: (1) public Apache 2.0 HF repo `p-hoep/jevma-4-E2B-it` + code repo `P-Hoep/Jevmma-2b`, (2) 1-command native `/v1/systemone` server (`python serve.py --model p-hoep/jevma-4-E2B-it --port 8000`, verified 0 failures / 100% strict schema validity), (3) explicit training-data disclosure (150k slice of `SargeDev/jev-distill-corpus-v3`, zero training on JevBench public splits), and (4) reproduced public split scores (`easy 100.0%`, `original 81.94% / ECE 0.0988`, `hard 41.44%`, `73 ms` p50 on L4)._
- [ ] **7.6 (Optional) Add `> 10` choice fallback in `serve.py` & submit to Decision Index (`multimodalart/jev-decision-index`)**
  - _Notes:_ _Pending — Decision Index 0.4.1 evaluates 110,201 requests including >10-class tasks (`BANKING77` 77-way, `CLINC150` 151-way, `API-Bank` ~50-way) where unsupported requests score 0. Before submitting via `https://huggingface.co/spaces/multimodalart/jev-decision-index/discussions` (per `methodology.html`), add a batched binary `noul` / chunked-tournament fallback in `serve.py` when `len(choices) > 10` to achieve 100% coverage. Benchmark target among Gemma 4 E2B peers: `Gevva E2B` (24.3), `Diorite G4 E2B` (30.1), `Strands Decider v2 E2B` (41.6)._

### Phase 8 (Optional Future Extension): Vision-Jev Computer-Use Variant (`p-hoep/jevma-4-E2B-it-vision`)
> Only start after the text-only `p-hoep/jevma-4-E2B-it` release is trained, benchmarked on JevBench, and published. Leverages `google/gemma-4-E2B-it`'s native vision encoder (keeping the unpruned multimodal backbone + the already-trained `float32` `DecisionHead`).

- [ ] **8.1 Curate & distill 15k–100k multimodal computer-use decision samples**
  - _Notes:_ _Optional — source `(screenshot, goal, 2–10 candidate actions)` from `OS-Copilot/OS-Atlas-data`, `osunlp/Multimodal-Mind2Web`, `AndroidControl`, `agentsea/wave-ui`, and `ScreenSpot`. Format via Set-of-Mark (`[A]`–`[J]` UI overlays) and binary (`noul`) success/safety gates. Distill calibrated soft probability targets using a multimodal teacher (e.g., Gemini Flash) and mix in 20–30% text replay from `SargeDev/jev-distill-corpus-v3` to preserve text JevBench accuracy._
- [ ] **8.2 Fine-tune unpruned `Gemma4ForConditionalGeneration` + `DecisionHead` with `pixel_values`**
  - _Notes:_ _Optional — initialize from the trained text `jevma-4-E2B-it` LoRA + `decision_head.safetensors`, route `pixel_values` + `input_ids` through the full multimodal model (extracting the last non-pad text hidden state), and run Phase 3 metamorphic consistency across option permutations + minor image crops/augmentations._
- [ ] **8.3 Benchmark & publish `p-hoep/jevma-4-E2B-it-vision` (CUDA + Mac MLX)**
  - _Notes:_ _Optional — evaluate GUI action selection accuracy, calibration ECE, single-pass screenshot latency (~30–50 ms target), and text JevBench retention before publishing to Hugging Face._

### Phase 9 (Optional Future Optimizations): Latency & v2 Quality Scaling
- [ ] **9.1 Benchmark `torch.compile` + SDPA (`serve.py --compile` / `compile_model=True`)**
  - _Notes:_ Added `compile_model=True` (`mode="reduce-overhead"`) and `attn_implementation="sdpa"` to `src/jevmma/modeling.py`, `hf_bundle/jevmma.py`, and `serve.py --compile`. Pending: benchmark warm p50/p95 latency speedup on L4 / RTX 4090 / A100 and update Model Card.
- [x] **9.2 Production quantization suite beyond `bitsandbytes` (`docs/QUANTIZATION_PLAN.md`)**
  - _Notes:_ Created `docs/QUANTIZATION_PLAN.md` covering 4 quantization tracks for `L25`. **Track A (Apple Silicon MLX, full-corpus L25) COMPLETED & PUBLISHED** (`scripts/publish_l25_mlx_mac.sh`, `scripts/publish_l25_mlx_ultra_lowbit_mac.sh`, `scripts/benchmark_mlx_jevbench_mac.py` on Apple M2 / MLX 0.32.5, 0 failures across 231 official JevBench tasks): **`L25-MLX-4bit` (`1.76 GB`)** achieved **`easy 100.0%`** (`ECE 0.0423`, `236 ms`), **`original 80.56%`** (`ECE 0.0723`, **`88.9%` paraphrase**, `302 ms`), **`hard 44.14%`** (**ties full-precision RTX 5090 `bf16`**, **`0.6905` Brier**, `1858 ms`); `L25-MLX-6bit` (`2.53 GB`): `100% / 80.56% / 41.44%`; `L25-MLX-8bit` (`3.30 GB`): `100% / 80.56% (ECE 0.0444) / 41.44%`; `L25-MLX-3bit` (`1.38 GB`): `97.92% / 72.22% / 36.04%`; `2bit` & `mixed_2_6` degraded (`3/8` smoke) and flagged experimental. **Track D (Browser WebGPU ONNX, full-corpus L25) COMPLETED & PUBLISHED** (`notebooks/export_l25_webgpu_q4_fp32act_colab.ipynb` + `scripts/export_onnx_browser.py` with `float32` activations, `--symmetric` 4-bit for `onnxruntime-web` WebGPU compatibility, and unquantized `float32` `DecisionHead`): **`p-hoep/jevma-4-E2B-it-L25-ONNX-Q4` (`1.96 GB`)** scored **`easy 100.0%`** (`ECE 0.0413`), **`original 79.17%`** (`ECE 0.0463`, **`86.1%` paraphrase**), **`hard 42.34%`** (0 failures across 231 tasks) and is live in both **Cloudflare Pages** (`https://jevma-playground.pages.dev`) and **Hugging Face Static Spaces** (`https://huggingface.co/spaces/p-hoep/jevma-playground`). All 15 HF model pages homogenized via `scripts/sync_all_hf_readmes.py` with the Jevma logo. Tracks B–C (FP8 / AWQ) remain optional.
- [ ] **9.3 v2 Full 741k-corpus training & `alpha`-only Phase 3 consistency alignment**
  - _Notes:_ _Optional — run `configs/phase2_qlora_full741k.yaml` on Vast.ai (1× RTX 4090/A100, ~$4–$6) across all 741k samples, then run Phase 3 consistency keeping `alpha` key style with larger effective batch size to push JevBench `original` toward 88–92%+ and `hard` past 50%._
- [x] **9.4 Early-exit / layer-truncated variant (e.g., 25 of 35 layers)**
  - _Notes:_ Completed overnight on Colab L4 (`scripts/train_early_exit.py --keep-layers 25 --max-samples 100000`, ending cleanly on `full_attention` layer 24 with `num_kv_shared_layers=10` and sliced PLE tables). Official JevBench results: **`easy 100.0%`** (`Brier 0.0116`, `ECE 0.0421`, **`52.23 ms`** p50 — **29% faster** than L35's `73.31 ms`!), **`original 73.61%`** (`Brier 0.3040`, `ECE 0.1265`, `69.4%` paraphrase, **`53.10 ms`** p50), **`hard 36.94%`** (`Brier 0.7268` — beating L35's `0.7299`, **`62.27 ms`** p50 — **30% faster**!). Published to `p-hoep/jevma-4-E2B-it-L25`.
- [x] **9.5 Full-Corpus RTX 5090 Continuation of `L25` on Vast.ai (`docs/VASTAI_L25_5090_PLAN.md`)**
  - _Notes:_ **COMPLETED** on Vast.ai RTX 5090 instance `63738673` (383.9 min / 6.4 hrs, **$3.16** total cost, `525,152` remaining train samples, `best_val_kl=0.0360`) and uploaded to **`p-hoep/jevma-4-E2B-it-L25`**. Verified 1k val calibration: **`top1_accuracy=80.9%`** (up from `75.0%` on L35), **`val_kl_loss=0.0383`** (3.4× lower than L35's `0.1323`), **`l1_prob_error=0.1168`** (cut in half), `ece=0.1458`, **`p50=17.54 ms / p95=19.95 ms`**, `peak_vram_gb=6.551 GB`. Verified official JevBench on RTX 5090: **`easy 100.0%`** (`ECE 0.0221`, **`18.12 ms`**), **`original 80.56%`** (`ECE 0.0428` — >2× better calibrated than L35's `0.0988`, **`18.12 ms`**), **`hard 44.14%`** (**new all-time best**, beating L35's `41.44%` and L25-100k's `36.94%`, `ECE 0.1559`, **`21.01 ms`**).
- [ ] **9.6 (Optional) Long-Context Hard-Reasoning Continuation of `L25` (`max_length=2048` + Option Shuffling)**
  - _Notes:_ _Optional — continue training from `p-hoep/jevma-4-E2B-it-L25` on Vast.ai RTX 5090 (~1–2 hrs, ~$0.50–$1.00) with lower LR (`lora_lr=5e-5`, `head_lr=1e-4`), `max_length=2048`, random option-order permutation, and a 50/50 mix: 50% long-context hard reasoning (`512–2,048` tokens from `tasksource/tasksource-jev-typed-decisions`, `samatv256/jev-decisions-v1`, `LocalLLaMA/typed-decisions`, `QuALITY`/`MuSR`/`ContractNLI`/`LogiQA` with `0.05` label smoothing on one-hot MCQs) + 50% soft-probability replay from `SargeDev/jev-distill-corpus-v3` to preserve `0.043` ECE. Expected lift: JevBench `hard` `44.1% -> ~48–52%`, `original` `80.6% -> ~83–86%`. Evaluate with `HF_OUTPUT_REPO_ID=""` first and only publish if it beats current `L25`._
