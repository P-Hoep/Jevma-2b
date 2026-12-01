#!/usr/bin/env python3
"""Phase 2: QLoRA joint optimization of google/gemma-4-E2B-it backbone + float32 DecisionHead."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from jevmma.dataset import DecisionDataCollator, JevDecisionDataset, load_jev_splits
from jevmma.losses import compute_calibration_metrics, masked_kl_distillation_loss
from jevmma.modeling import (
    DecisionHead,
    DecisionHeadConfig,
    extract_last_token_hidden_state,
    load_backbone,
    resolve_hidden_size,
    resolve_lora_target_modules,
)
from jevmma.tracking import finish_wandb, init_wandb, log_metrics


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


def save_checkpoint(backbone, head, tokenizer, save_dir: Path, hf_backup_repo: str | None = None) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    head.save_pretrained(save_dir)
    if hf_backup_repo:
        api = HfApi()
        api.create_repo(repo_id=hf_backup_repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(save_dir), repo_id=hf_backup_repo, path_in_repo=save_dir.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase2_qlora.yaml")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--init-head-dir", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.max_samples is not None:
        cfg["max_samples"] = args.max_samples
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.init_head_dir is not None:
        cfg["init_head_dir"] = args.init_head_dir

    wb_run = init_wandb(
        project=cfg.get("wandb_project"),
        run_name="phase2-qlora-joint",
        config=cfg,
        enabled=not args.no_wandb,
    )

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    backbone = load_backbone(
        cfg["base_model"],
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=True)

    target_modules = resolve_lora_target_modules(backbone, cfg["lora_target_modules"])
    print(f"Resolved {len(target_modules)} text language_model LoRA target modules.")
    lora_cfg = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=target_modules,
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )
    backbone = get_peft_model(backbone, lora_cfg)
    backbone.print_trainable_parameters()

    init_head_dir = Path(cfg["init_head_dir"])
    if (init_head_dir / "decision_head.safetensors").is_file():
        head = DecisionHead.from_pretrained(init_head_dir, device=device)
        print(f"Loaded Phase 1 DecisionHead from {init_head_dir}")
    else:
        hidden_size = resolve_hidden_size(backbone.config)
        head = DecisionHead(DecisionHeadConfig(hidden_size=hidden_size)).to(device=device, dtype=torch.float32)
        print("Initialized fresh DecisionHead (no Phase 1 checkpoint found).")

    splits = load_jev_splits(cfg["dataset_id"], max_samples=cfg.get("max_samples"))
    collator = DecisionDataCollator(pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        JevDecisionDataset(splits["train"], tokenizer, max_length=cfg["max_length"]),
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        JevDecisionDataset(splits["val"][:2000], tokenizer, max_length=cfg["max_length"]),
        batch_size=cfg["batch_size"],
        shuffle=False,
        collate_fn=collator,
    )

    grad_accum = int(cfg["grad_accum_steps"])
    total_optim_steps = math.ceil(len(train_loader) / grad_accum) * int(cfg["epochs"])

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": cfg["lora_lr"]},
            {"params": head.parameters(), "lr": cfg["head_lr"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_optim_steps * cfg["warmup_ratio"]),
        num_training_steps=max(total_optim_steps, 1),
    )

    best_val_kl = math.inf
    optim_step = 0
    optimizer.zero_grad()

    for epoch in range(int(cfg["epochs"])):
        backbone.train()
        head.train()
        pbar = tqdm(train_loader, desc=f"Phase 2 QLoRA (Epoch {epoch + 1}/{cfg['epochs']})")
        for step_idx, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_probs = batch["target_probs"].to(device)
            num_choices = batch["num_choices"].to(device)

            pooled = extract_last_token_hidden_state(backbone, input_ids, attention_mask)
            logits = head(pooled, num_choices=num_choices)
            loss = masked_kl_distillation_loss(logits, target_probs, num_choices) / grad_accum
            loss.backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    list(head.parameters()) + [p for p in backbone.parameters() if p.requires_grad],
                    1.0,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                optim_step += 1
                step_kl = loss.item() * grad_accum
                pbar.set_postfix(kl=f"{step_kl:.4f}", step=optim_step)
                if optim_step % 10 == 0:
                    lrs = scheduler.get_last_lr()
                    log_metrics(
                        wb_run,
                        {
                            "train/kl_loss": step_kl,
                            "train/lora_lr": lrs[0],
                            "train/head_lr": lrs[1] if len(lrs) > 1 else lrs[0],
                            "train/epoch": epoch + step_idx / max(len(train_loader), 1),
                        },
                        step=optim_step,
                    )

                if optim_step % cfg["eval_every"] == 0:
                    metrics = evaluate(backbone, head, val_loader, device)
                    print(f"\n[Optim Step {optim_step}] val_metrics={metrics}")
                    log_metrics(wb_run, {f"val/{k}": v for k, v in metrics.items()}, step=optim_step)
                    if metrics["val_kl_loss"] < best_val_kl:
                        best_val_kl = metrics["val_kl_loss"]
                        save_checkpoint(backbone, head, tokenizer, out_dir / "best", cfg.get("hf_backup_repo"))

                if optim_step % cfg["save_every"] == 0:
                    save_checkpoint(
                        backbone, head, tokenizer, out_dir / f"step_{optim_step}", cfg.get("hf_backup_repo")
                    )

    save_checkpoint(backbone, head, tokenizer, out_dir / "final", cfg.get("hf_backup_repo"))
    finish_wandb(wb_run)
    print(f"Phase 2 complete. Best val KL: {best_val_kl:.4f} saved to {out_dir / 'best'}")


if __name__ == "__main__":
    main()
