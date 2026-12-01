#!/usr/bin/env python3
"""Evaluate validation KL, top-1 accuracy, ECE, single-pass latency (p50/p95), and peak VRAM."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from jevmma.dataset import DecisionDataCollator, JevDecisionDataset, load_jev_splits
from jevmma.losses import compute_calibration_metrics, masked_kl_distillation_loss
from jevmma.modeling import JevmmaModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="artifacts/jevma-4-E2B-it")
    parser.add_argument("--dataset-id", type=str, default="SargeDev/jev-distill-corpus-v3")
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--eval-count", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-json", type=str, default="reports/calibration_summary.json")
    args = parser.parse_args()

    model = JevmmaModel.from_pretrained(args.model)
    device = next(model.decision_head.parameters()).device

    splits = load_jev_splits(args.dataset_id, max_samples=args.max_samples)
    eval_records = splits["val"][: args.eval_count]
    collator = DecisionDataCollator(pad_token_id=model.tokenizer.pad_token_id)
    loader = DataLoader(
        JevDecisionDataset(eval_records, model.tokenizer, max_length=512),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    total_kl = 0.0
    all_logits, all_targets, all_n = [], [], []
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_probs = batch["target_probs"].to(device)
            num_choices = batch["num_choices"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask, num_choices=num_choices)
            kl = masked_kl_distillation_loss(logits, target_probs, num_choices)
            total_kl += kl.item() * input_ids.size(0)
            all_logits.append(logits.cpu())
            all_targets.append(target_probs.cpu())
            all_n.append(num_choices.cpu())

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    n_cat = torch.cat(all_n, dim=0)
    metrics = compute_calibration_metrics(logits_cat, targets_cat, n_cat)
    metrics["val_kl_loss"] = total_kl / max(len(logits_cat), 1)

    # Single-pass latency benchmark (50 warmup + timed trials)
    sample = eval_records[0]
    for _ in range(5):
        model.decide(sample["context"], sample["choices"], sample.get("question"))

    latencies = []
    for rec in eval_records[:50]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.decide(rec["context"], rec["choices"], rec.get("question"))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    metrics["latency_p50_ms"] = float(np.percentile(latencies, 50))
    metrics["latency_p95_ms"] = float(np.percentile(latencies, 95))
    metrics["peak_vram_gb"] = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
    )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
