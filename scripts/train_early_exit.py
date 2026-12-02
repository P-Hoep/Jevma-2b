#!/usr/bin/env python3
"""Early-Exit / Layer-Truncated Jevma-4-E2B-it (e.g. 24 of 35 layers): truncate, recover with QLoRA, and merge."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from jevmma.dataset import DecisionDataCollator, JevDecisionDataset, load_jev_splits
from jevmma.losses import compute_calibration_metrics, masked_kl_distillation_loss
from jevmma.modeling import (
    DecisionHead,
    extract_last_token_hidden_state,
    resolve_lora_target_modules,
)
from jevmma.tracking import finish_wandb, init_wandb, log_metrics


def truncate_gemma4_text_model(model: nn.Module, keep_layers: int) -> nn.Module:
    """Truncate a pruned Gemma4TextModel to its first `keep_layers` decoder layers."""
    cfg = model.config
    orig_layers = int(cfg.num_hidden_layers)
    if not (1 <= keep_layers < orig_layers):
        raise ValueError(f"keep_layers ({keep_layers}) must be in [1, {orig_layers - 1}]")

    print(f"Truncating Gemma4TextModel: {orig_layers} -> {keep_layers} layers...")
    model.layers = nn.ModuleList(list(model.layers)[:keep_layers])
    cfg.num_hidden_layers = keep_layers

    # Truncate per-layer config lists & per_layer_config dict keys to [0, keep_layers)
    if hasattr(cfg, "layer_types") and isinstance(cfg.layer_types, list):
        cfg.layer_types = cfg.layer_types[:keep_layers]
        if cfg.layer_types and cfg.layer_types[-1] != "full_attention":
            cfg.layer_types[-1] = "full_attention"

    if hasattr(cfg, "per_layer_config") and isinstance(cfg.per_layer_config, dict):
        cfg.per_layer_config = {
            k: v for k, v in cfg.per_layer_config.items() if int(k) < keep_layers
        }

    # Preserve exact first_kv_shared boundary so layer weight shapes stay identical
    orig_kv_shared = getattr(cfg, "num_kv_shared_layers", None)
    if orig_kv_shared is not None:
        first_kv_shared = orig_layers - int(orig_kv_shared)
        cfg.num_kv_shared_layers = max(keep_layers - first_kv_shared, 0)
        print(f"  Updated num_kv_shared_layers: {orig_kv_shared} -> {cfg.num_kv_shared_layers} (first_kv_shared={first_kv_shared})")

    # Slice Per-Layer Embedding (PLE) tables to match keep_layers cleanly
    ple_dim = getattr(cfg, "hidden_size_per_layer_input", None)
    if ple_dim is not None:
        new_ple_total = keep_layers * int(ple_dim)
        if hasattr(model, "embed_tokens_per_layer") and model.embed_tokens_per_layer is not None:
            old_w = model.embed_tokens_per_layer.weight.data
            if old_w.shape[1] == orig_layers * int(ple_dim):
                new_emb = nn.Embedding(old_w.shape[0], new_ple_total, dtype=old_w.dtype, device=old_w.device)
                new_emb.weight.data.copy_(old_w[:, :new_ple_total])
                model.embed_tokens_per_layer = new_emb
                print(f"  Sliced embed_tokens_per_layer: {tuple(old_w.shape)} -> {tuple(new_emb.weight.shape)}")
        if hasattr(model, "per_layer_model_projection") and model.per_layer_model_projection is not None:
            old_proj = model.per_layer_model_projection
            if old_proj.weight.shape[0] == orig_layers * int(ple_dim):
                new_proj = nn.Linear(
                    old_proj.in_features,
                    new_ple_total,
                    bias=old_proj.bias is not None,
                    dtype=old_proj.weight.dtype,
                    device=old_proj.weight.device,
                )
                new_proj.weight.data.copy_(old_proj.weight.data[:new_ple_total, :])
                if old_proj.bias is not None:
                    new_proj.bias.data.copy_(old_proj.bias.data[:new_ple_total])
                model.per_layer_model_projection = new_proj
                print(f"  Sliced per_layer_model_projection: {tuple(old_proj.weight.shape)} -> {tuple(new_proj.weight.shape)}")

    return model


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", type=str, default="p-hoep/jevma-4-E2B-it")
    parser.add_argument("--keep-layers", type=int, default=25)
    parser.add_argument("--dataset-id", type=str, default="SargeDev/jev-distill-corpus-v3")
    parser.add_argument("--max-samples", type=int, default=100000)
    parser.add_argument("--head-warmup-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lora-lr", type=float, default=2e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=750)
    parser.add_argument("--work-dir", type=str, default="checkpoints/early_exit_L24")
    parser.add_argument("--output-dir", type=str, default="artifacts/jevma-4-E2B-it-L24")
    parser.add_argument("--wandb-project", type=str, default="jevma-4-E2B-it")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = Path(args.work_dir)
    base_trunc_dir = work_dir / f"base_L{args.keep_layers}"
    qlora_dir = work_dir / f"qlora_L{args.keep_layers}"
    out_dir = Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    wb_run = init_wandb(
        project=args.wandb_project,
        run_name=f"early-exit-L{args.keep_layers}-recovery",
        config=vars(args),
        enabled=not args.no_wandb,
    )

    # ------------------------------------------------------------------
    # Step 1: Truncate pruned bf16 model to keep_layers & verify forward
    # ------------------------------------------------------------------
    print(f"Loading pruned source model {args.source_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.source_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not (base_trunc_dir / "config.json").is_file():
        src_backbone = AutoModel.from_pretrained(args.source_model, dtype=torch.bfloat16, device_map="cpu")
        src_backbone = truncate_gemma4_text_model(src_backbone, keep_layers=args.keep_layers)
        base_trunc_dir.mkdir(parents=True, exist_ok=True)
        src_backbone.save_pretrained(base_trunc_dir, safe_serialization=True)
        tokenizer.save_pretrained(base_trunc_dir)
        del src_backbone
        gc.collect()
        print(f"Saved truncated L{args.keep_layers} base backbone to {base_trunc_dir}")

    # Sanitize serialized config.json so per_layer_config only contains indices < keep_layers
    cfg_json_path = base_trunc_dir / "config.json"
    cfg_data = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    if isinstance(cfg_data.get("per_layer_config"), dict):
        cfg_data["per_layer_config"] = {
            k: v for k, v in cfg_data["per_layer_config"].items() if int(k) < args.keep_layers
        }
        cfg_json_path.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")

    # Load dataset once
    splits = load_jev_splits(args.dataset_id, max_samples=args.max_samples)
    collator = DecisionDataCollator(pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        JevDecisionDataset(splits["train"], tokenizer, max_length=512),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        JevDecisionDataset(splits["val"][:1500], tokenizer, max_length=512),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    # ------------------------------------------------------------------
    # Step 2: Load truncated backbone in 4-bit NF4 + QLoRA + existing head
    # ------------------------------------------------------------------
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    backbone = AutoModel.from_pretrained(
        str(base_trunc_dir),
        dtype=torch.bfloat16,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=True)

    target_modules = resolve_lora_target_modules(backbone, ["q_proj", "k_proj", "v_proj", "o_proj"])
    print(f"Resolved {len(target_modules)} LoRA target modules across {args.keep_layers} layers.")
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )
    backbone = get_peft_model(backbone, lora_cfg)
    backbone.print_trainable_parameters()

    head = DecisionHead.from_pretrained(args.source_model, device=device)

    # Quick forward-pass sanity check before training
    sample_batch = next(iter(val_loader))
    with torch.no_grad():
        test_h = extract_last_token_hidden_state(
            backbone, sample_batch["input_ids"].to(device), sample_batch["attention_mask"].to(device)
        )
        test_logits = head(test_h, num_choices=sample_batch["num_choices"].to(device))
        assert test_logits.shape[1] == 10
    print(f"Forward sanity check passed! Pooled shape={tuple(test_h.shape)}")

    # ------------------------------------------------------------------
    # Step 3: Short head-only alignment (keeps LoRA frozen for warmup)
    # ------------------------------------------------------------------
    if args.head_warmup_steps > 0:
        for p in backbone.parameters():
            p.requires_grad_(False)
        head_opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
        head.train()
        backbone.eval()
        pbar_w = tqdm(total=args.head_warmup_steps, desc=f"L{args.keep_layers} Head Alignment")
        step = 0
        while step < args.head_warmup_steps:
            for batch in train_loader:
                with torch.no_grad():
                    pooled = extract_last_token_hidden_state(
                        backbone, batch["input_ids"].to(device), batch["attention_mask"].to(device)
                    )
                logits = head(pooled, num_choices=batch["num_choices"].to(device))
                loss = masked_kl_distillation_loss(
                    logits, batch["target_probs"].to(device), batch["num_choices"].to(device)
                )
                head_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                head_opt.step()
                step += 1
                pbar_w.update(1)
                pbar_w.set_postfix(kl=f"{loss.item():.4f}")
                if step >= args.head_warmup_steps:
                    break
        pbar_w.close()
        # Re-enable LoRA grads for joint recovery
        for name, p in backbone.named_parameters():
            if "lora_" in name:
                p.requires_grad_(True)

    # ------------------------------------------------------------------
    # Step 4: Full 1-epoch QLoRA joint recovery
    # ------------------------------------------------------------------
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

    best_val_kl = math.inf
    optim_step = 0
    optimizer.zero_grad()
    backbone.train()
    head.train()

    pbar = tqdm(train_loader, desc=f"L{args.keep_layers} QLoRA Recovery")
    for step_idx, batch in enumerate(pbar, start=1):
        pooled = extract_last_token_hidden_state(
            backbone, batch["input_ids"].to(device), batch["attention_mask"].to(device)
        )
        logits = head(pooled, num_choices=batch["num_choices"].to(device))
        loss = masked_kl_distillation_loss(
            logits, batch["target_probs"].to(device), batch["num_choices"].to(device)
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
            pbar.set_postfix(kl=f"{step_kl:.4f}", step=optim_step)
            if optim_step % 10 == 0:
                log_metrics(wb_run, {"train/kl_loss": step_kl, "train/lr": scheduler.get_last_lr()[0]}, step=optim_step)

            if optim_step % args.eval_every == 0 or step_idx == len(train_loader):
                metrics = evaluate(backbone, head, val_loader, device)
                print(f"\n[L{args.keep_layers} Optim Step {optim_step}] val_metrics={metrics}")
                log_metrics(wb_run, {f"val/{k}": v for k, v in metrics.items()}, step=optim_step)
                if metrics["val_kl_loss"] < best_val_kl:
                    best_val_kl = metrics["val_kl_loss"]
                    best_dir = qlora_dir / "best"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    backbone.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)
                    head.save_pretrained(best_dir)

    final_adapter = qlora_dir / "final"
    final_adapter.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(final_adapter)
    tokenizer.save_pretrained(final_adapter)
    head.save_pretrained(final_adapter)

    del backbone, head, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Step 5: Merge LoRA into truncated bf16 backbone & package release
    # ------------------------------------------------------------------
    print(f"\nMerging L{args.keep_layers} LoRA weights into truncated bfloat16 backbone...")
    merge_src = qlora_dir / "best" if (qlora_dir / "best" / "adapter_config.json").is_file() else final_adapter
    base_bf16 = AutoModel.from_pretrained(str(base_trunc_dir), dtype=torch.bfloat16, device_map="auto")
    merged = PeftModel.from_pretrained(base_bf16, str(merge_src)).merge_and_unload()

    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    DecisionHead.from_pretrained(merge_src, device="cpu").save_pretrained(out_dir)

    repo_root = Path(".")
    if (repo_root / "hf_bundle" / "jevmma.py").is_file():
        shutil.copy2(repo_root / "hf_bundle" / "jevmma.py", out_dir / "jevmma.py")
    for fname in ("handler.py", "LICENSE"):
        if (repo_root / fname).is_file():
            shutil.copy2(repo_root / fname, out_dir / fname)

    size_gb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / (1024**3)
    finish_wandb(wb_run)
    print(f"\nEarly-Exit L{args.keep_layers} complete! Best val KL={best_val_kl:.4f} | Disk={size_gb:.2f} GB | Saved to {out_dir}")


if __name__ == "__main__":
    main()
