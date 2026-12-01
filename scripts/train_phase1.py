#!/usr/bin/env python3
"""Phase 1: Freeze google/gemma-4-E2B-it backbone and train the float32 MLP DecisionHead."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import yaml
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
)
from jevmma.tracking import finish_wandb, init_wandb, log_metrics


@torch.no_grad()
def evaluate(backbone, head, loader, device) -> dict[str, float]:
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
    head.train()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase1_head.yaml")
    parser.add_argument("--max-samples", type=int, default=None, help="Override max_samples for smoke tests")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps for smoke tests")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.max_samples is not None:
        cfg["max_samples"] = args.max_samples
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir

    wb_run = init_wandb(
        project=cfg.get("wandb_project"),
        run_name="phase1-head-warmup",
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

    bnb_cfg = None
    if cfg.get("load_in_4bit", False):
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
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    hidden_size = resolve_hidden_size(backbone.config)
    head = DecisionHead(DecisionHeadConfig(hidden_size=hidden_size)).to(device=device, dtype=torch.float32)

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

    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    max_steps = int(cfg["max_steps"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(max_steps * cfg["warmup_ratio"]),
        num_training_steps=max_steps,
    )

    best_val_kl = math.inf
    global_step = 0
    grad_accum = int(cfg["grad_accum_steps"])
    optimizer.zero_grad()

    pbar = tqdm(total=max_steps, desc="Phase 1 (Head Warmup)")
    while global_step < max_steps:
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_probs = batch["target_probs"].to(device)
            num_choices = batch["num_choices"].to(device)

            with torch.no_grad():
                pooled = extract_last_token_hidden_state(backbone, input_ids, attention_mask)

            logits = head(pooled, num_choices=num_choices)
            loss = masked_kl_distillation_loss(logits, target_probs, num_choices) / grad_accum
            loss.backward()

            if (global_step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            global_step += 1
            step_kl = loss.item() * grad_accum
            pbar.update(1)
            pbar.set_postfix(kl=f"{step_kl:.4f}")
            if global_step % 10 == 0:
                log_metrics(
                    wb_run,
                    {"train/kl_loss": step_kl, "train/lr": scheduler.get_last_lr()[0]},
                    step=global_step,
                )

            if global_step % cfg["eval_every"] == 0 or global_step == max_steps:
                metrics = evaluate(backbone, head, val_loader, device)
                print(f"\n[Step {global_step}] val_metrics={metrics}")
                log_metrics(wb_run, {f"val/{k}": v for k, v in metrics.items()}, step=global_step)
                if metrics["val_kl_loss"] < best_val_kl:
                    best_val_kl = metrics["val_kl_loss"]
                    head.save_pretrained(out_dir / "best")

            if global_step % cfg["save_every"] == 0:
                head.save_pretrained(out_dir / f"step_{global_step}")

            if global_step >= max_steps:
                break

    pbar.close()
    head.save_pretrained(out_dir / "final")
    finish_wandb(wb_run)
    print(f"Phase 1 complete. Best val KL: {best_val_kl:.4f} saved to {out_dir / 'best'}")


if __name__ == "__main__":
    main()
