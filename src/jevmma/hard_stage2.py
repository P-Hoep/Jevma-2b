"""Stage-2 Hard & Long-Context Fine-Tuning for Jevma-4-E2B-it-L25-v2 (L4 24 GB optimized).

Combines public long-context policy, multi-hop, logic, and numeric MCQ datasets
(ContractNLI, QuALITY, ReClor, LogiQA, MMLU-Pro) with label smoothing + 35%
soft-probability replay from SargeDev/jev-distill-corpus-v3 at max_length=2048.
"""

from __future__ import annotations

import gc
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .ablations import _EquivCollator, _ensure_jevbench_server, masked_brier_loss
from .dataset import DEFAULT_DATASET_ID, deterministic_split, normalize_record
from .losses import masked_kl_distillation_loss
from .modeling import (
    EquivariantOptionHead,
    extract_full_hidden_states,
    gather_option_and_decision_states,
    load_backbone,
    resolve_lora_target_modules,
)
from .prompting import encode_with_option_spans


@dataclass
class HardStage2Config:
    source_model: str = "p-hoep/jevma-4-E2B-it-L25-v2"
    push_to_hub_repo: str | None = "p-hoep/jevma-4-E2B-it-L25-v2-hard"
    save_dir: str = "/content/jevma_l25_v2_hard_stage2"
    jevbench_dir: str = "/content/jevbench"
    reports_dir: str = "/content/hard_stage2_reports"
    bench_port: int = 8097

    seed: int = 42
    max_length_train: int = 2048   # Long-context training for long_policy & multi_hop
    max_length_eval: int = 2048
    label_smoothing: float = 0.10  # Keeps ECE sharp on hard one-hot MCQ datasets
    replay_ratio: float = 0.35     # 35% jev-distill-corpus-v3 soft-prob replay

    # L4 24 GB safe defaults (effective batch = 2 * 16 = 32 at 2048 tokens)
    batch_size: int = 2
    grad_accum: int = 16
    num_workers: int = 4
    max_steps: int = 1500          # 48,000 mixed examples (~2.5-3.5 hrs on Colab L4)
    checkpoint_every: int = 500
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_lr: float = 5e-5          # Gentle LR to preserve easy=100% & orig=84.7%
    head_lr: float = 1e-4
    brier_weight: float = 0.25
    resume_from: str | None = None


def _smooth_one_hot(correct_idx: int, num_choices: int, eps: float = 0.10) -> list[float]:
    base = eps / max(num_choices - 1, 1)
    probs = [base] * num_choices
    probs[correct_idx] = 1.0 - eps
    return probs


# ── Public Hard / Long-Context Dataset Loaders ────────────────────────────────


def _load_contract_nli(eps: float) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    choices = [
        "Entailment: The contract explicitly supports or implies this statement.",
        "Contradiction: The contract explicitly contradicts or prohibits this statement.",
        "Not Mentioned: The contract does not address or specify this statement.",
    ]
    # ContractNLI label mapping: 0=Contradiction, 1=Entailment, 2=NotMentioned (or string labels)
    for subset in ("contractnli_b", "contractnli_a"):
        try:
            ds = load_dataset("kiddothe2b/contract-nli", subset, split="train")
        except Exception:
            continue
        for row in ds:
            ctx = str(row.get("premise") or row.get("document") or row.get("text") or "").strip()
            hyp = str(row.get("hypothesis") or "").strip()
            lbl = row.get("label")
            if not ctx or not hyp or lbl is None:
                continue
            if isinstance(lbl, str):
                l_low = lbl.lower()
                if "entail" in l_low:
                    idx = 0
                elif "contra" in l_low:
                    idx = 1
                else:
                    idx = 2
            else:
                # Standard HF kiddothe2b/contract-nli: 0=Contradiction, 1=Entailment, 2=NotMentioned
                idx = {0: 1, 1: 0, 2: 2}.get(int(lbl), -1)
                if idx < 0:
                    continue
            records.append(
                {
                    "context": ctx,
                    "question": f"Based strictly on the contract above, evaluate the following claim:\n{hyp}",
                    "choices": choices,
                    "probs": _smooth_one_hot(idx, 3, eps),
                    "source": "contract_nli",
                }
            )
        if records:
            break
    return records


def _load_quality(eps: float) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for ds_id in ("tasksource/QuALITY", "emozilla/quality"):
        try:
            ds = load_dataset(ds_id, split="train")
        except Exception:
            continue
        for row in ds:
            ctx = str(row.get("article") or row.get("context") or "").strip()
            q = str(row.get("question") or "").strip()
            opts = row.get("options") or row.get("choices")
            ans = row.get("gold_label") if row.get("gold_label") is not None else row.get("answer")
            if not ctx or not q or not isinstance(opts, list) or len(opts) < 2 or ans is None:
                continue
            idx = int(ans)
            # Some mirrors are 1-indexed (1..4)
            if idx >= len(opts) and 1 <= idx <= len(opts):
                idx -= 1
            if not (0 <= idx < len(opts)):
                continue
            records.append(
                {
                    "context": ctx,
                    "question": q,
                    "choices": [str(o).strip() for o in opts],
                    "probs": _smooth_one_hot(idx, len(opts), eps),
                    "source": "quality",
                }
            )
        if records:
            break
    return records


def _load_reclor(eps: float) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        ds = load_dataset("cais/reclor", split="train")
    except Exception:
        return records
    for row in ds:
        ctx = str(row.get("context") or "").strip()
        q = str(row.get("question") or "").strip()
        opts = row.get("answers") or row.get("options")
        ans = row.get("label")
        if not ctx or not isinstance(opts, list) or len(opts) < 2 or ans is None:
            continue
        idx = int(ans)
        if 0 <= idx < len(opts):
            records.append(
                {
                    "context": ctx,
                    "question": q,
                    "choices": [str(o).strip() for o in opts],
                    "probs": _smooth_one_hot(idx, len(opts), eps),
                    "source": "reclor",
                }
            )
    return records


def _load_logiqa(eps: float) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for ds_id in ("lucasmccabe/logiqa", "EleutherAI/logiqa"):
        try:
            ds = load_dataset(ds_id, split="train")
        except Exception:
            continue
        for row in ds:
            ctx = str(row.get("context") or "").strip()
            q = str(row.get("query") or row.get("question") or "").strip()
            opts = row.get("options") or row.get("choices")
            ans = row.get("correct_option") if row.get("correct_option") is not None else row.get("label")
            if not ctx or not isinstance(opts, list) or len(opts) < 2 or ans is None:
                continue
            idx = int(ans)
            if 0 <= idx < len(opts):
                records.append(
                    {
                        "context": ctx,
                        "question": q,
                        "choices": [str(o).strip() for o in opts],
                        "probs": _smooth_one_hot(idx, len(opts), eps),
                        "source": "logiqa",
                    }
                )
        if records:
            break
    return records


def _load_mmlu_pro(eps: float) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    target_cats = {"law", "math", "economics", "business", "computer science", "philosophy"}
    try:
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    except Exception:
        return records
    for row in ds:
        cat = str(row.get("category") or "").lower()
        if cat not in target_cats:
            continue
        q = str(row.get("question") or "").strip()
        opts = row.get("options")
        idx = row.get("answer_index")
        if not q or not isinstance(opts, list) or len(opts) < 2 or idx is None:
            continue
        idx = int(idx)
        if 0 <= idx < len(opts):
            records.append(
                {
                    "context": f"Domain: {cat.title()}",
                    "question": q,
                    "choices": [str(o).strip() for o in opts],
                    "probs": _smooth_one_hot(idx, len(opts), eps),
                    "source": "mmlu_pro",
                }
            )
    return records


def load_hard_stage2_mix(cfg: HardStage2Config) -> list[dict[str, Any]]:
    """Build balanced mix of public hard/long-context datasets + jev-distill-corpus-v3 replay."""
    rng = random.Random(cfg.seed)
    eps = cfg.label_smoothing

    hard_sources: dict[str, list[dict[str, Any]]] = {
        "contract_nli": _load_contract_nli(eps),
        "quality": _load_quality(eps),
        "reclor": _load_reclor(eps),
        "logiqa": _load_logiqa(eps),
        "mmlu_pro": _load_mmlu_pro(eps),
    }

    hard_pool: list[dict[str, Any]] = []
    print("=== Loaded Public Hard / Long-Context Datasets ===")
    for name, recs in hard_sources.items():
        print(f"  {name:<15}: {len(recs):>6,} rows")
        # Cap any single huge dataset at 12,000 so long_policy (ContractNLI) & multi_hop (QuALITY) stay well-represented
        if len(recs) > 12_000:
            rng.shuffle(recs)
            recs = recs[:12_000]
        hard_pool.extend(recs)

    if not hard_pool:
        raise RuntimeError("No public hard datasets could be loaded. Check network / HF access.")

    # Upweight long-context datasets (ContractNLI & QuALITY) 2x so 2048-token attention gets strong signal
    long_bonus = [r for r in hard_pool if r["source"] in ("contract_nli", "quality")]
    hard_pool.extend(long_bonus)
    rng.shuffle(hard_pool)

    # Load 35% soft-probability replay from SargeDev/jev-distill-corpus-v3
    replay_target = int(len(hard_pool) * cfg.replay_ratio / max(1.0 - cfg.replay_ratio, 0.05))
    replay_pool: list[dict[str, Any]] = []
    print(f"Loading {replay_target:,} soft-probability replay rows from {DEFAULT_DATASET_ID}...")
    raw_ds = load_dataset(DEFAULT_DATASET_ID, split="train")
    for row in raw_ds:
        norm = normalize_record(row)
        if norm is None:
            continue
        if deterministic_split(norm["context"]) == "train":
            norm["source"] = "jev_replay"
            replay_pool.append(norm)
            if len(replay_pool) >= replay_target:
                break

    combined = hard_pool + replay_pool
    rng.shuffle(combined)
    print(
        f"Combined Stage-2 dataset: {len(combined):,} rows "
        f"({len(hard_pool):,} hard/long + {len(replay_pool):,} jev-distill replay)"
    )
    return combined


class _HardStage2Dataset(Dataset):
    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: Any,
        max_length: int,
        pause_ids: Sequence[int],
    ):
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pause_ids = list(pause_ids)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        choices = list(r["choices"])
        probs = list(r["probs"])
        k = len(choices)
        if k >= 2:
            perm = list(range(k))
            random.shuffle(perm)
            choices = [choices[i] for i in perm]
            probs = [probs[i] for i in perm]
        ids, opt_ends, dec_idx = encode_with_option_spans(
            self.tokenizer,
            context=r["context"],
            choices=choices,
            question=r.get("question"),
            max_length=self.max_length,
            pause_token_ids=self.pause_ids,
        )
        return {"input_ids": ids, "opt_ends": opt_ends, "dec_idx": dec_idx, "probs": probs, "num_choices": k}


def run_hard_stage2(cfg: HardStage2Config | None = None) -> dict[str, Any]:
    """Run Stage-2 long-context & hard reasoning fine-tuning on Colab L4 and benchmark on JevBench."""
    cfg = cfg or HardStage2Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = Path(cfg.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoint"
    reports_dir = Path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    records = load_hard_stage2_mix(cfg)

    print(f"\nLoading {cfg.source_model} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.source_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    backbone = load_backbone(cfg.source_model, torch_dtype=dtype, device_map={"": device}, attn_implementation="sdpa")
    head = EquivariantOptionHead.from_pretrained(cfg.source_model, device=device)
    pause_ids = list(head.config.pause_token_ids or [])
    print(f"Loaded EquivariantOptionHead | pause_token_ids={pause_ids} | max_length_train={cfg.max_length_train}")

    hf_api = HfApi() if cfg.push_to_hub_repo else None
    if hf_api is not None and cfg.push_to_hub_repo:
        hf_api.create_repo(repo_id=cfg.push_to_hub_repo, exist_ok=True)
        print(f"HF Hub target ready: https://huggingface.co/{cfg.push_to_hub_repo}")

    start_step = 0
    if cfg.resume_from:
        res_path = Path(cfg.resume_from)
        if not res_path.is_dir():
            res_path = Path(snapshot_download(repo_id=cfg.resume_from))
        if (res_path / "checkpoint").is_dir():
            res_path = res_path / "checkpoint"
        head_file = res_path / "equivariant_head.safetensors"
        if head_file.is_file():
            head.load_state_dict(load_file(str(head_file)), strict=True)
        backbone = PeftModel.from_pretrained(backbone, str(res_path), is_trainable=True)
        state_file = res_path / "training_state.json"
        if state_file.is_file():
            start_step = int(json.loads(state_file.read_text(encoding="utf-8")).get("step", 0))
        print(f"Resumed from {res_path} at step {start_step}/{cfg.max_steps}")
    else:
        target_mods = resolve_lora_target_modules(
            backbone, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        backbone = get_peft_model(
            backbone,
            LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=target_mods,
                bias="none",
            ),
        )

    if hasattr(backbone, "activation_checkpointing_enable"):
        backbone.activation_checkpointing_enable()
    else:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.train()
    head.train()

    loader = DataLoader(
        _HardStage2Dataset(records, tokenizer, max_length=cfg.max_length_train, pause_ids=pause_ids),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_EquivCollator(tokenizer.pad_token_id),
    )

    trainable_backbone = [p for p in backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": trainable_backbone, "lr": cfg.lora_lr},
            {"params": head.parameters(), "lr": cfg.head_lr},
        ],
        weight_decay=0.01,
    )
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(30, cfg.max_steps // 10), num_training_steps=cfg.max_steps
    )
    for _ in range(start_step):
        sched.step()

    def _save_ckpt(cur_step: int) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        backbone.save_pretrained(ckpt_dir)
        head.save_pretrained(ckpt_dir)
        (ckpt_dir / "training_state.json").write_text(json.dumps({"step": cur_step, "max_steps": cfg.max_steps}, indent=2) + "\n")
        print(f"\n[Hard Stage 2] Saved checkpoint step {cur_step} -> {ckpt_dir}")
        if hf_api is not None and cfg.push_to_hub_repo:
            hf_api.upload_folder(
                folder_path=str(ckpt_dir),
                path_in_repo="checkpoint",
                repo_id=cfg.push_to_hub_repo,
                commit_message=f"Hard Stage-2 checkpoint step {cur_step}/{cfg.max_steps}",
            )

    step = start_step
    pbar = tqdm(total=cfg.max_steps, initial=start_step, desc="Hard Stage-2 (L4 2048-tok)")
    opt.zero_grad()
    while step < cfg.max_steps:
        for bi, batch in enumerate(loader):
            hidden = extract_full_hidden_states(
                backbone,
                batch["input_ids"].to(device, non_blocking=True),
                batch["attention_mask"].to(device, non_blocking=True),
            )
            opt_h, dec_h = gather_option_and_decision_states(
                hidden,
                batch["opt_ends"].to(device, non_blocking=True),
                batch["dec_idx"].to(device, non_blocking=True),
            )
            logits = head(opt_h, dec_h, batch["opt_mask"].to(device, non_blocking=True))
            t_probs = batch["target_probs"].to(device, non_blocking=True)
            n_ch = batch["num_choices"].to(device, non_blocking=True)
            loss = (
                masked_kl_distillation_loss(logits, t_probs, n_ch)
                + cfg.brier_weight * masked_brier_loss(logits, t_probs, n_ch)
            ) / cfg.grad_accum
            loss.backward()
            if (bi + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(list(head.parameters()) + trainable_backbone, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                pbar.update(1)
                pbar.set_postfix(loss=f"{loss.item() * cfg.grad_accum:.4f}", lr=f"{sched.get_last_lr()[0]:.2e}")
                if cfg.checkpoint_every > 0 and step % cfg.checkpoint_every == 0 and step < cfg.max_steps:
                    _save_ckpt(step)
                if step >= cfg.max_steps:
                    break
    pbar.close()

    # Merge LoRA & save final model
    backbone.eval()
    merged = backbone.merge_and_unload().eval()
    head.eval()

    merged.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    head.save_pretrained(out_dir)
    sdk_path = Path(__file__).resolve().parent.parent.parent / "hf_bundle" / "jevmma.py"
    if sdk_path.is_file():
        shutil.copy2(sdk_path, out_dir / "jevmma.py")
    print(f"\nSaved merged Hard Stage-2 model to {out_dir}")

    # Evaluate on Official JevBench (easy, original, hard) + print per-family hard breakdown
    from . import ablations

    _ensure_jevbench_server(cfg.bench_port)

    @torch.inference_mode()
    def _predict(context: str, choices: Sequence[str], question: str | None = None) -> list[float]:
        ids, opt_ends, dec_idx = encode_with_option_spans(
            tokenizer,
            context=context,
            choices=choices,
            question=question,
            max_length=cfg.max_length_eval,
            pause_token_ids=pause_ids,
        )
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        hidden = extract_full_hidden_states(merged, input_ids, torch.ones_like(input_ids))
        opt_h, dec_h = gather_option_and_decision_states(
            hidden,
            torch.tensor([opt_ends], dtype=torch.long, device=device),
            torch.tensor([dec_idx], dtype=torch.long, device=device),
        )
        logits = head(opt_h, dec_h, torch.ones((1, len(choices)), dtype=torch.bool, device=device))
        return F.softmax(logits, dim=-1)[0].cpu().tolist()

    ablations._ACTIVE_PREDICT_FN = _predict
    env = {**os.environ, "TYPESAFE_API_KEY": "local-colab"}
    jevbench_dir = Path(cfg.jevbench_dir)
    summaries: dict[str, dict] = {}
    for split in ("easy", "original", "hard"):
        dpath = jevbench_dir / "datasets" / "public" / f"{split}.jsonl"
        run_dir = reports_dir / split
        shutil.rmtree(run_dir, ignore_errors=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable, "-m", "jevbench.cli", "run",
                "--tasks", str(dpath), "--adapter", "typesafe",
                "--endpoint", f"http://127.0.0.1:{cfg.bench_port}",
                "--key-env", "TYPESAFE_API_KEY",
                "--model", "l25_v2_hard_stage2",
                "--price-in-per-m", "0", "--price-out-per-m", "0",
                "--results", str(run_dir / "results.jsonl"),
                "--raw-dir", str(run_dir / "raw"),
                "--ledger", str(run_dir / "ledger.jsonl"),
                "--manifest", str(run_dir / "manifest.json"),
            ],
            cwd=str(jevbench_dir), env=env, check=True, stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                sys.executable, "-m", "jevbench.cli", "summarize",
                "--tasks", str(dpath),
                "--results", str(run_dir / "results.jsonl"),
                "--public-export", str(run_dir / "summary.json"),
            ],
            cwd=str(jevbench_dir), check=True, stdout=subprocess.DEVNULL,
        )
        summaries[split] = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    print("\n================ HARD STAGE-2 OFFICIAL JEVBENCH ================")
    for sp in ("easy", "original", "hard"):
        s = summaries[sp]
        print(
            f"  {sp:<8}: acc={s['accuracy']*100:.2f}% | ece={s['ece']['ece']:.4f} | "
            f"brier={s['brier_mean']:.4f} | p50={s['latency']['p50_s']*1000:.1f} ms"
        )
    print("\n--- Per-Family Breakdown on hard ---")
    for fam, d in sorted(summaries["hard"].get("per_family", {}).items(), key=lambda x: x[1]["accuracy"]):
        print(f"  {fam:<22}: {d['accuracy']*100:>5.1f}% ({d['n_correct']}/{d['n_planned']})")

    (out_dir / "jevbench_results.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")

    if hf_api is not None and cfg.push_to_hub_repo:
        e, o, h = summaries["easy"], summaries["original"], summaries["hard"]
        para = o.get("paraphrase_consistency", {}).get("agreement")
        para_str = f"{para*100:.1f}%" if para is not None else "—"
        card = f"""---
language:
  - en
license: apache-2.0
base_model:
  - {cfg.source_model}
datasets:
  - SargeDev/jev-distill-corpus-v3
  - kiddothe2b/contract-nli
  - tasksource/QuALITY
  - cais/reclor
  - lucasmccabe/logiqa
  - TIGER-Lab/MMLU-Pro
tags:
  - jevma
  - gemma4
  - system1
  - calibration
  - equivariant
  - long-context
---

# {cfg.push_to_hub_repo.split('/')[-1]}

Stage-2 long-context (`2048`-token) & hard-reasoning fine-tune of [`{cfg.source_model}`](https://huggingface.co/{cfg.source_model}) trained on ContractNLI, QuALITY, ReClor, LogiQA, MMLU-Pro + 35% `jev-distill-corpus-v3` replay.

## Official JevBench Results (`fstandhartinger/jevbench`)

| Split | Accuracy | ECE (↓) | Brier (↓) | Paraphrase | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`easy`** | **{e['accuracy']*100:.2f}%** | {e['ece']['ece']:.4f} | {e['brier_mean']:.4f} | — | {e['latency']['p50_s']*1000:.1f} ms |
| **`original`** | **{o['accuracy']*100:.2f}%** | {o['ece']['ece']:.4f} | {o['brier_mean']:.4f} | {para_str} | {o['latency']['p50_s']*1000:.1f} ms |
| **`hard`** | **{h['accuracy']*100:.2f}%** | {h['ece']['ece']:.4f} | {h['brier_mean']:.4f} | — | {h['latency']['p50_s']*1000:.1f} ms |
"""
        (out_dir / "README.md").write_text(card, encoding="utf-8")
        print(f"\nUploading merged Hard Stage-2 model to {cfg.push_to_hub_repo} ...")
        hf_api.upload_folder(
            folder_path=str(out_dir),
            repo_id=cfg.push_to_hub_repo,
            ignore_patterns=["checkpoint/**"],
            commit_message=f"Upload L25-v2 Hard Stage-2 (orig={o['accuracy']*100:.2f}%, hard={h['accuracy']*100:.2f}%)",
        )
        print(f"Published to https://huggingface.co/{cfg.push_to_hub_repo}")

    del merged, backbone
    gc.collect()
    torch.cuda.empty_cache()
    return summaries
