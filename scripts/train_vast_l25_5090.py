#!/usr/bin/env python3
"""Detached Vast.ai RTX 5090 runner: continue training p-hoep/jevma-4-E2B-it-L25 on remaining ~641k rows."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import requests
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, login
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from jevmma.dataset import (
    DecisionDataCollator,
    JevDecisionDataset,
    deterministic_split,
    normalize_record,
)
from jevmma.losses import compute_calibration_metrics, masked_kl_distillation_loss
from jevmma.modeling import (
    DecisionHead,
    extract_last_token_hidden_state,
    resolve_lora_target_modules,
)
from jevmma.tracking import finish_wandb, init_wandb, log_metrics


def load_remaining_splits(
    dataset_id: str,
    start_sample: int,
    max_samples: int | None = None,
) -> dict[str, list[dict]]:
    """Load rows [start_sample : end] for training, plus global val split for consistent evaluation."""
    ds = load_dataset(dataset_id, split="train")
    total_rows = len(ds)
    end_sample = total_rows if max_samples is None else min(start_sample + max_samples, total_rows)
    print(f"Dataset {dataset_id}: total={total_rows:,} | training slice=[{start_sample:,}:{end_sample:,}]")

    train_records: list[dict] = []
    val_records: list[dict] = []

    # Collect validation rows consistently from first 150k so metrics are apples-to-apples with v1
    for row in ds.select(range(min(150000, total_rows))):
        norm = normalize_record(row)
        if norm is None:
            continue
        if deterministic_split(norm["context"]) == "val":
            val_records.append(norm)
            if len(val_records) >= 2000:
                break

    # Collect unseen training rows from [start_sample : end_sample]
    for row in ds.select(range(start_sample, end_sample)):
        norm = normalize_record(row)
        if norm is None:
            continue
        if deterministic_split(norm["context"]) == "train":
            train_records.append(norm)

    print(f"Prepared {len(train_records):,} unseen train records and {len(val_records):,} val records.")
    return {"train": train_records, "val": val_records}


@torch.no_grad()
def evaluate(backbone, head, loader, device) -> dict[str, float]:
    backbone.eval()
    head.eval()
    total_loss = 0.0
    all_logits, all_targets, all_n = [], [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        target_probs = batch["target_probs"].to(device)
        num_choices = batch["num_choices"].to(device)

        pooled = extract_last_token_hidden_state(backbone, input_ids, attention_mask)
        logits = head(pooled, num_choices=num_choices)
        loss = masked_kl_distillation_loss(logits, target_probs, num_choices)
        total_loss += loss.item() * input_ids.size(0)
        all_logits.append(logits.cpu())
        all_targets.append(target_probs.cpu())
        all_n.append(num_choices.cpu())

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    n_cat = torch.cat(all_n, dim=0)
    metrics = compute_calibration_metrics(logits_cat, targets_cat, n_cat)
    metrics["val_kl_loss"] = total_loss / max(len(logits_cat), 1)
    backbone.train()
    head.train()
    return metrics


def run_jevbench_suite(model_dir: Path, reports_dir: Path, repo_root: Path, jevbench_dir: Path) -> dict:
    """Boot local serve.py and evaluate official JevBench (easy, original, hard)."""
    if not jevbench_dir.is_dir():
        print(f"Skipping JevBench: {jevbench_dir} not found.")
        return {}

    port = 8031
    env = {**os.environ, "TYPESAFE_API_KEY": "local-vast"}
    server = subprocess.Popen(
        [sys.executable, str(repo_root / "serve.py"), "--model", str(model_dir), "--port", str(port)],
        cwd=str(repo_root),
    )
    for _ in range(90):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                break
        except Exception:
            time.sleep(2)
    else:
        server.terminate()
        raise RuntimeError("serve.py failed to become healthy for JevBench")

    summaries = {}
    try:
        for dname in ("easy", "original", "hard"):
            dpath = jevbench_dir / "datasets" / "public" / f"{dname}.jsonl"
            run_dir = reports_dir / f"L25_full_{dname}"
            shutil.rmtree(run_dir, ignore_errors=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n--- Running JevBench [L25-full / {dname}] ---")
            subprocess.run(
                [
                    sys.executable, "-m", "jevbench.cli", "run",
                    "--tasks", str(dpath), "--adapter", "typesafe",
                    "--endpoint", f"http://127.0.0.1:{port}",
                    "--key-env", "TYPESAFE_API_KEY",
                    "--model", "p-hoep/jevma-4-E2B-it-L25",
                    "--price-in-per-m", "0", "--price-out-per-m", "0",
                    "--results", str(run_dir / "results.jsonl"),
                    "--raw-dir", str(run_dir / "raw"),
                    "--ledger", str(run_dir / "ledger.jsonl"),
                    "--manifest", str(run_dir / "manifest.json"),
                ],
                cwd=str(jevbench_dir),
                env=env,
                check=True,
            )
            subprocess.run(
                [
                    sys.executable, "-m", "jevbench.cli", "summarize",
                    "--tasks", str(dpath),
                    "--results", str(run_dir / "results.jsonl"),
                    "--public-export", str(run_dir / "summary.json"),
                ],
                cwd=str(jevbench_dir),
                check=True,
            )
            summaries[dname] = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    finally:
        server.terminate()
        server.wait(timeout=15)

    return summaries


def build_updated_l25_readme(jb: dict, cal: dict, train_count: int) -> str:
    def row(split: str) -> str:
        s = jb.get(split)
        if not s:
            return f"| **`jevma-4-E2B-it-L25` (25L, Full) / `{split}`** | — | — | — | — | — |"
        para = s.get("paraphrase_consistency", {}).get("agreement")
        para_str = f"{para*100:.1f}%" if para is not None else "—"
        return (
            f"| **`jevma-4-E2B-it-L25` (25L, Full) / `{split}`** | "
            f"**{s['accuracy']*100:.2f}%** | {s['brier_mean']:.4f} | {s['ece']['ece']:.4f} | "
            f"{para_str} | **{s['latency']['p50_s']*1000:.2f} ms** |"
        )

    easy_acc = jb.get("easy", {}).get("accuracy", 0.0)
    orig_acc = jb.get("original", {}).get("accuracy", 0.0)
    orig_ece = jb.get("original", {}).get("ece", {}).get("ece", 0.0)
    hard_acc = jb.get("hard", {}).get("accuracy", 0.0)

    return f"""---
language:
  - en
license: apache-2.0
base_model:
  - p-hoep/jevma-4-E2B-it
datasets:
  - SargeDev/jev-distill-corpus-v3
library_name: transformers
pipeline_tag: text-classification
tags:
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
  - name: jevma-4-E2B-it-L25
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
            value: {easy_acc:.4f}
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (original, 72 tasks)
          type: jevbench-public-original
        metrics:
          - name: Accuracy
            type: accuracy
            value: {orig_acc:.4f}
          - name: Expected Calibration Error (ECE)
            type: ece
            value: {orig_ece:.4f}
      - task:
          type: text-classification
          name: Probabilistic Decision Making
        dataset:
          name: JevBench Public (hard, 111 tasks)
          type: jevbench-public-hard
        metrics:
          - name: Accuracy
            type: accuracy
            value: {hard_acc:.4f}
---

# Jevma-4-E2B-it-L25 (25-Layer Early-Exit, Full 741k Corpus)

Layer-truncated (**25 of 35 layers**, ending cleanly on `full_attention` layer 24 with proportionally sliced Per-Layer Embeddings) variant of [`p-hoep/jevma-4-E2B-it`](https://huggingface.co/p-hoep/jevma-4-E2B-it), trained across the full **741k-row** `SargeDev/jev-distill-corpus-v3` (100k initial recovery + {train_count:,} remaining unseen rows via native `bfloat16` LoRA on 1× NVIDIA RTX 5090).

## Official JevBench Results (RTX 5090)

| Variant / Split | Accuracy | Brier (↓) | ECE (↓) | Paraphrase | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
{row("easy")}
{row("original")}
{row("hard")}

## Held-Out Validation (1,000 samples)
- **Top-1 Accuracy:** {cal.get('top1_accuracy', 0)*100:.2f}%
- **Val KL Loss:** {cal.get('val_kl_loss', 0):.4f}
- **L1 Prob Error:** {cal.get('l1_prob_error', 0):.4f}
- **ECE:** {cal.get('ece', 0):.4f}
- **p50 / p95 Latency (RTX 5090):** {cal.get('latency_p50_ms', 0):.2f} ms / {cal.get('latency_p95_ms', 0):.2f} ms

## Quickstart
```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("p-hoep/jevma-4-E2B-it-L25")
print(model.decide(
    context="Production database primary replica CPU hit 100% and connection pool is exhausted.",
    choices=["Trigger automated failover", "Restart primary daemon", "Silence alerts"],
))
```
"""


def run_pipeline(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = Path(args.work_dir)
    ckpt_dir = work_dir / "checkpoints"
    release_dir = work_dir / "artifacts" / "jevma-4-E2B-it-L25"
    reports_dir = work_dir / "reports"
    repo_root = Path(__file__).resolve().parents[1]
    for d in (work_dir, ckpt_dir, release_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        login(token=hf_token)

    wb_run = init_wandb(
        project=args.wandb_project,
        run_name="vast-5090-L25-full741k",
        config=vars(args),
        enabled=not args.no_wandb,
    )

    print(f"Loading {args.source_model} in native bfloat16 on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...")
    tokenizer = AutoTokenizer.from_pretrained(args.source_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    backbone = AutoModel.from_pretrained(
        args.source_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    backbone.gradient_checkpointing_enable()
    backbone.enable_input_require_grads()

    target_modules = resolve_lora_target_modules(backbone, ["q_proj", "k_proj", "v_proj", "o_proj"])
    print(f"Attaching native bf16 LoRA (r={args.lora_r}) across {len(target_modules)} L25 modules...")
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )
    backbone = get_peft_model(backbone, lora_cfg)
    backbone.print_trainable_parameters()

    head = DecisionHead.from_pretrained(args.source_model, device=device)

    splits = load_remaining_splits(args.dataset_id, start_sample=args.start_sample, max_samples=args.max_samples)
    collator = DecisionDataCollator(pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        JevDecisionDataset(splits["train"], tokenizer, max_length=args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        JevDecisionDataset(splits["val"], tokenizer, max_length=args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collator,
    )

    # Initial baseline eval before continuing training
    init_metrics = evaluate(backbone, head, val_loader, device)
    print(f"[Step 0 baseline] val_metrics={init_metrics}")
    log_metrics(wb_run, {f"val/{k}": v for k, v in init_metrics.items()}, step=0)

    grad_accum = args.grad_accum_steps
    total_optim_steps = max(math.ceil(len(train_loader) / grad_accum), 1)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": args.lora_lr},
            {"params": head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_optim_steps * 0.03),
        num_training_steps=total_optim_steps,
    )

    best_val_kl = init_metrics["val_kl_loss"]
    optim_step = 0
    optimizer.zero_grad()
    backbone.train()
    head.train()

    pbar = tqdm(train_loader, desc="RTX 5090 L25 Full-Corpus bf16 LoRA")
    for step_idx, batch in enumerate(pbar, start=1):
        pooled = extract_last_token_hidden_state(
            backbone, batch["input_ids"].to(device, non_blocking=True), batch["attention_mask"].to(device, non_blocking=True)
        )
        logits = head(pooled, num_choices=batch["num_choices"].to(device, non_blocking=True))
        loss = masked_kl_distillation_loss(
            logits, batch["target_probs"].to(device, non_blocking=True), batch["num_choices"].to(device, non_blocking=True)
        ) / grad_accum
        loss.backward()

        if step_idx % grad_accum == 0 or step_idx == len(train_loader):
            torch.nn.utils.clip_grad_norm_(
                list(head.parameters()) + [p for p in backbone.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            optim_step += 1
            step_kl = loss.item() * grad_accum
            pbar.set_postfix(kl=f"{step_kl:.4f}", step=f"{optim_step}/{total_optim_steps}")

            if optim_step % 20 == 0:
                lrs = scheduler.get_last_lr()
                log_metrics(
                    wb_run,
                    {"train/kl_loss": step_kl, "train/lora_lr": lrs[0], "train/head_lr": lrs[1]},
                    step=optim_step,
                )

            if optim_step % args.eval_every == 0 or step_idx == len(train_loader):
                metrics = evaluate(backbone, head, val_loader, device)
                print(f"\n[Optim Step {optim_step}/{total_optim_steps}] val_metrics={metrics}")
                log_metrics(wb_run, {f"val/{k}": v for k, v in metrics.items()}, step=optim_step)
                if metrics["val_kl_loss"] < best_val_kl:
                    best_val_kl = metrics["val_kl_loss"]
                    best_dir = ckpt_dir / "best"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    backbone.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)
                    head.save_pretrained(best_dir)

    final_dir = ckpt_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    head.save_pretrained(final_dir)

    # Exact bf16 merge (zero quantization drift!)
    print("\nMerging native bf16 LoRA into L25 release artifact...")
    merge_src = ckpt_dir / "best" if (ckpt_dir / "best" / "adapter_config.json").is_file() else final_dir
    del backbone, head, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    base_bf16 = AutoModel.from_pretrained(args.source_model, dtype=torch.bfloat16, device_map="auto")
    merged = PeftModel.from_pretrained(base_bf16, str(merge_src)).merge_and_unload()
    merged.save_pretrained(release_dir, safe_serialization=True)
    tokenizer.save_pretrained(release_dir)
    DecisionHead.from_pretrained(merge_src, device="cpu").save_pretrained(release_dir)

    if (repo_root / "hf_bundle" / "jevmma.py").is_file():
        shutil.copy2(repo_root / "hf_bundle" / "jevmma.py", release_dir / "jevmma.py")
    for fname in ("handler.py", "LICENSE"):
        if (repo_root / fname).is_file():
            shutil.copy2(repo_root / fname, release_dir / fname)

    del base_bf16, merged
    gc.collect()
    torch.cuda.empty_cache()

    # Calibration + RTX 5090 latency benchmark
    cal_path = reports_dir / "calibration_L25_full.json"
    subprocess.run(
        [
            sys.executable, str(repo_root / "scripts" / "eval_calibration.py"),
            "--model", str(release_dir),
            "--max-samples", "150000",
            "--eval-count", "1000",
            "--output-json", str(cal_path),
        ],
        check=True,
    )
    cal_metrics = json.loads(cal_path.read_text(encoding="utf-8"))

    # Official JevBench (easy / original / hard)
    jb_summaries = run_jevbench_suite(release_dir, reports_dir / "jevbench", repo_root, Path(args.jevbench_dir))

    # Write finalized Model Card
    readme_text = build_updated_l25_readme(jb_summaries, cal_metrics, len(splits["train"]))
    (release_dir / "README.md").write_text(readme_text, encoding="utf-8")

    # Auto-upload to Hugging Face Hub if HF_TOKEN is present
    if hf_token and args.hf_output_repo:
        print(f"\nUploading updated L25 release to https://huggingface.co/{args.hf_output_repo} ...")
        api = HfApi()
        api.create_repo(repo_id=args.hf_output_repo, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(release_dir),
            repo_id=args.hf_output_repo,
            repo_type="model",
            commit_message=f"Update L25 after full 741k-corpus bf16 LoRA training (best val KL={best_val_kl:.4f})",
        )
        print(f"Published: https://huggingface.co/{args.hf_output_repo}")

    finish_wandb(wb_run)
    done_payload = {
        "status": "ok",
        "source_model": args.source_model,
        "hf_output_repo": args.hf_output_repo,
        "train_samples": len(splits["train"]),
        "best_val_kl": best_val_kl,
        "calibration": cal_metrics,
        "jevbench_accuracy": {k: v.get("accuracy") for k, v in jb_summaries.items()},
        "jevbench_ece": {k: v.get("ece", {}).get("ece") for k, v in jb_summaries.items()},
        "jevbench_p50_ms": {k: round(v.get("latency", {}).get("p50_s", 0) * 1000, 2) for k, v in jb_summaries.items()},
    }
    (work_dir / "DONE.json").write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
    print("\nALL DONE!", json.dumps(done_payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", type=str, default="p-hoep/jevma-4-E2B-it-L25")
    parser.add_argument("--hf-output-repo", type=str, default="p-hoep/jevma-4-E2B-it-L25")
    parser.add_argument("--dataset-id", type=str, default="SargeDev/jev-distill-corpus-v3")
    parser.add_argument("--start-sample", type=int, default=100000)
    parser.add_argument("--max-samples", type=int, default=None, help="None = all remaining rows to end of corpus")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-lr", type=float, default=1.5e-4)
    parser.add_argument("--head-lr", type=float, default=3.0e-4)
    parser.add_argument("--eval-every", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", type=str, default="/workspace/jevmma_l25_run")
    parser.add_argument("--jevbench-dir", type=str, default="/workspace/jevbench")
    parser.add_argument("--wandb-project", type=str, default="jevma-4-E2B-it")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        run_pipeline(args)
    except Exception as exc:
        err = {"error": str(exc), "traceback": traceback.format_exc()}
        (work_dir / "FAILED.json").write_text(json.dumps(err, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
