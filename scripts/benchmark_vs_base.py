#!/usr/bin/env python3
"""Head-to-head benchmark: Base google/gemma-4-E2B-it (autoregressive) vs Jevma-4-E2B-it (single-pass)."""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from jevmma.dataset import load_jev_splits
from jevmma.losses import compute_calibration_metrics
from jevmma.modeling import JevmmaModel, load_backbone
from jevmma.prompting import KEY_STYLES, format_decision_prompt


def parse_choice_letter(text: str, num_choices: int) -> int | None:
    valid = KEY_STYLES["alpha"][:num_choices]
    # Look for [A] or standalone A/B/C near the start of the response
    m = re.search(r"\[([A-J])\]|\b([A-J])\b", text.upper())
    if not m:
        return None
    letter = m.group(1) or m.group(2)
    return valid.index(letter) if letter in valid else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--jevma-model", type=str, default="artifacts/jevma-4-E2B-it")
    parser.add_argument("--dataset-id", type=str, default="SargeDev/jev-distill-corpus-v3")
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output-json", type=str, default="reports/base_vs_jevma.json")
    args = parser.parse_args()

    splits = load_jev_splits(args.dataset_id, max_samples=5000)
    eval_records = splits["val"][: args.num_samples]
    print(f"Benchmarking on {len(eval_records)} held-out validation samples...\n")

    # ------------------------------------------------------------------
    # 1. Benchmark Jevma-4-E2B-it (Single-Pass DecisionHead)
    # ------------------------------------------------------------------
    jevma = JevmmaModel.from_pretrained(args.jevma_model)
    for rec in eval_records[:5]:
        jevma.decide(rec["context"], rec["choices"], rec.get("question"))

    jevma_latencies, jevma_correct = [], 0
    jevma_logits_list, target_list, n_list = [], [], []
    examples = []

    for idx, rec in enumerate(eval_records):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = jevma.decide(rec["context"], rec["choices"], rec.get("question"))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        jevma_latencies.append((time.perf_counter() - t0) * 1000.0)

        target_idx = int(np.argmax(rec["probs"]))
        if res["best_index"] == target_idx:
            jevma_correct += 1

        # Store padded probs/logits for ECE calculation
        probs_pad = [0.0] * 10
        logits_pad = [-1e4] * 10
        for i, p in enumerate(res["raw_probabilities"]):
            logits_pad[i] = float(np.log(max(p, 1e-7)))
        for i, p in enumerate(rec["probs"]):
            probs_pad[i] = float(p)
        jevma_logits_list.append(logits_pad)
        target_list.append(probs_pad)
        n_list.append(len(rec["choices"]))

        if idx < 3:
            examples.append(
                {
                    "context": rec["context"][:120],
                    "choices": rec["choices"],
                    "teacher_best": rec["choices"][target_idx],
                    "jevma_best": res["best_choice"],
                    "jevma_conf": res["confidence"],
                }
            )

    cal = compute_calibration_metrics(
        torch.tensor(jevma_logits_list, dtype=torch.float32),
        torch.tensor(target_list, dtype=torch.float32),
        torch.tensor(n_list, dtype=torch.long),
    )

    # Free VRAM before loading base model
    del jevma
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Benchmark Base google/gemma-4-E2B-it (Autoregressive generate)
    # ------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base = load_backbone(args.base_model, torch_dtype=torch.bfloat16, device_map="auto")
    base.eval()
    device = next(base.parameters()).device

    def build_base_prompt(rec: dict) -> str:
        base_prompt = format_decision_prompt(
            context=rec["context"],
            choices=rec["choices"],
            question=(rec.get("question") or "") + " Reply ONLY with the single best option letter like [A].",
            key_style="alpha",
            use_gemma_turns=True,
        )
        return base_prompt

    # Warmup
    with torch.inference_mode():
        for rec in eval_records[:3]:
            enc = tokenizer(build_base_prompt(rec), return_tensors="pt", truncation=True, max_length=512).to(device)
            base.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)

    base_latencies, base_correct, base_parsed = [], 0, 0
    with torch.inference_mode():
        for idx, rec in enumerate(eval_records):
            enc = tokenizer(build_base_prompt(rec), return_tensors="pt", truncation=True, max_length=512).to(device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = base.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            base_latencies.append((time.perf_counter() - t0) * 1000.0)

            gen_tokens = out[0, enc["input_ids"].shape[1] :]
            reply = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            pred_idx = parse_choice_letter(reply, len(rec["choices"]))
            target_idx = int(np.argmax(rec["probs"]))
            if pred_idx is not None:
                base_parsed += 1
                if pred_idx == target_idx:
                    base_correct += 1

            if idx < 3:
                examples[idx]["base_reply"] = reply
                examples[idx]["base_best"] = rec["choices"][pred_idx] if pred_idx is not None else "<unparsed>"

    n = len(eval_records)
    jevma_p50 = float(np.percentile(jevma_latencies, 50))
    jevma_p95 = float(np.percentile(jevma_latencies, 95))
    base_p50 = float(np.percentile(base_latencies, 50))
    base_p95 = float(np.percentile(base_latencies, 95))
    speedup = base_p50 / max(jevma_p50, 1e-6)

    summary = {
        "num_samples": n,
        "jevma": {
            "top1_accuracy": round(jevma_correct / n, 4),
            "ece": round(cal["ece"], 4),
            "l1_prob_error": round(cal["l1_prob_error"], 4),
            "latency_p50_ms": round(jevma_p50, 2),
            "latency_p95_ms": round(jevma_p95, 2),
            "decisions_per_sec": round(1000.0 / max(jevma_p50, 1e-6), 2),
        },
        "base_gemma4_autoregressive": {
            "top1_accuracy": round(base_correct / n, 4),
            "parseable_rate": round(base_parsed / n, 4),
            "latency_p50_ms": round(base_p50, 2),
            "latency_p95_ms": round(base_p95, 2),
            "decisions_per_sec": round(1000.0 / max(base_p50, 1e-6), 2),
        },
        "speedup_p50_x": round(speedup, 2),
        "sample_comparisons": examples,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=" * 72)
    print(f"HEAD-TO-HEAD BENCHMARK ({n} held-out validation samples)")
    print("=" * 72)
    print(f"{'Metric':<28} | {'Base Gemma 4 E2B':<20} | {'Jevma-4-E2B-it':<20}")
    print("-" * 72)
    print(f"{'Top-1 Accuracy':<28} | {summary['base_gemma4_autoregressive']['top1_accuracy']*100:>18.2f}% | {summary['jevma']['top1_accuracy']*100:>18.2f}%")
    print(f"{'Median Latency (p50)':<28} | {base_p50:>16.2f} ms | {jevma_p50:>16.2f} ms")
    print(f"{'p95 Latency':<28} | {base_p95:>16.2f} ms | {jevma_p95:>16.2f} ms")
    print(f"{'Throughput (decisions/s)':<28} | {summary['base_gemma4_autoregressive']['decisions_per_sec']:>19.2f} | {summary['jevma']['decisions_per_sec']:>19.2f}")
    print(f"{'Parseable / Valid Output':<28} | {summary['base_gemma4_autoregressive']['parseable_rate']*100:>18.2f}% | {'100.00% (native)':>19}")
    print(f"{'Calibration ECE':<28} | {'N/A (no probs)':>19} | {summary['jevma']['ece']:>19.4f}")
    print("-" * 72)
    print(f"Single-Pass Speedup (p50): {speedup:.2f}x faster than autoregressive Gemma 4 E2B!")
    print("=" * 72)


if __name__ == "__main__":
    main()
