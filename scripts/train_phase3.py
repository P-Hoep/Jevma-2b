#!/usr/bin/env python3
"""Phase 3: Cross-format metamorphic consistency alignment (symmetric KL loss)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from peft import PeftModel, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from jevmma.dataset import MetamorphicPairCollator, MetamorphicPairDataset, load_jev_splits
from jevmma.losses import masked_kl_distillation_loss, symmetric_kl_consistency_loss
from jevmma.modeling import DecisionHead, extract_last_token_hidden_state, load_backbone
from jevmma.tracking import finish_wandb, init_wandb, log_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase3_consistency.yaml")
    parser.add_argument("--phase2-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.phase2_dir is not None:
        cfg["phase2_dir"] = args.phase2_dir
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps

    wb_run = init_wandb(
        project=cfg.get("wandb_project"),
        run_name="phase3-metamorphic-consistency",
        config=cfg,
        enabled=not args.no_wandb,
    )

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    phase2_dir = Path(cfg["phase2_dir"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(phase2_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = load_backbone(
        cfg["base_model"],
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    backbone = PeftModel.from_pretrained(base, str(phase2_dir), is_trainable=True)
    head = DecisionHead.from_pretrained(phase2_dir, device=device)

    splits = load_jev_splits(cfg["dataset_id"], max_samples=cfg.get("max_samples"))
    collator = MetamorphicPairCollator(pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        MetamorphicPairDataset(splits["train"], tokenizer, max_length=cfg["max_length"], seed=cfg["seed"]),
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=collator,
    )

    max_steps = int(cfg["max_steps"])
    grad_accum = int(cfg["grad_accum_steps"])
    lam = float(cfg["lambda_consistency"])
    total_optim_steps = max(max_steps // grad_accum, 1)

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": cfg["lora_lr"]},
            {"params": head.parameters(), "lr": cfg["head_lr"]},
        ],
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_optim_steps * cfg["warmup_ratio"]),
        num_training_steps=total_optim_steps,
    )

    backbone.train()
    head.train()
    optimizer.zero_grad()
    global_step = 0

    pbar = tqdm(total=max_steps, desc="Phase 3 (Metamorphic Consistency)")
    while global_step < max_steps:
        for batch in train_loader:
            ids_a = batch["input_ids_a"].to(device)
            mask_a = batch["attention_mask_a"].to(device)
            ids_b = batch["input_ids_b"].to(device)
            mask_b = batch["attention_mask_b"].to(device)
            inv_perm = batch["inv_perm"].to(device)
            target_probs = batch["target_probs"].to(device)
            num_choices = batch["num_choices"].to(device)

            pooled_a = extract_last_token_hidden_state(backbone, ids_a, mask_a)
            logits_a = head(pooled_a, num_choices=num_choices)

            pooled_b = extract_last_token_hidden_state(backbone, ids_b, mask_b)
            logits_b_raw = head(pooled_b, num_choices=num_choices)
            # Re-align permuted logits_b back into original option ordering
            logits_b_aligned = torch.gather(logits_b_raw, dim=1, index=inv_perm)

            loss_distill = 0.5 * (
                masked_kl_distillation_loss(logits_a, target_probs, num_choices)
                + masked_kl_distillation_loss(logits_b_aligned, target_probs, num_choices)
            )
            loss_cons = symmetric_kl_consistency_loss(logits_a, logits_b_aligned, num_choices)
            loss = (loss_distill + lam * loss_cons) / grad_accum
            loss.backward()

            if (global_step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    list(head.parameters()) + [p for p in backbone.parameters() if p.requires_grad],
                    1.0,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            global_step += 1
            pbar.update(1)
            pbar.set_postfix(distill=f"{loss_distill.item():.4f}", cons=f"{loss_cons.item():.4f}")
            if global_step % 10 == 0:
                log_metrics(
                    wb_run,
                    {
                        "train/distill_kl": loss_distill.item(),
                        "train/consistency_kl": loss_cons.item(),
                        "train/total_loss": loss.item() * grad_accum,
                        "train/lora_lr": scheduler.get_last_lr()[0],
                    },
                    step=global_step,
                )

            if global_step % cfg["save_every"] == 0:
                step_dir = out_dir / f"step_{global_step}"
                step_dir.mkdir(parents=True, exist_ok=True)
                backbone.save_pretrained(step_dir)
                tokenizer.save_pretrained(step_dir)
                head.save_pretrained(step_dir)

            if global_step >= max_steps:
                break

    pbar.close()
    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    head.save_pretrained(final_dir)
    finish_wandb(wb_run)
    print(f"Phase 3 complete. Saved aligned adapter + head to {final_dir}")


if __name__ == "__main__":
    main()
