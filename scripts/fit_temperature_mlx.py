#!/usr/bin/env python3
"""Fit post-hoc temperature calibration (calibration.json) for an Apple Silicon MLX Jevma model with progress bars."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "hf_bundle"))

from jevmma_mlx import JevmmaMLX  # noqa: E402


def normalize_record(raw: dict[str, Any], max_choices: int = 10) -> dict[str, Any] | None:
    """Pure-Python normalizer matching jevmma.dataset.normalize_record (no torch needed)."""
    context = raw.get("state") or raw.get("context") or raw.get("prompt") or ""
    question = raw.get("question") or ""
    options = raw.get("options") or raw.get("choices")

    probs = raw.get("choice")
    if probs is None:
        probs = raw.get("probs") or raw.get("probabilities") or raw.get("target")
    if probs is None and raw.get("noul") is not None:
        probs = raw["noul"]
        if options is None:
            options = ["false", "true"]

    if options is None or probs is None:
        return None
    if not isinstance(options, (list, tuple)) or not isinstance(probs, (list, tuple)):
        return None
    if len(options) != len(probs) or not (2 <= len(options) <= max_choices):
        return None

    try:
        float_probs = [float(p) for p in probs]
    except (TypeError, ValueError):
        return None
    if any(p < 0.0 or p != p for p in float_probs):
        return None
    total = sum(float_probs)
    if total <= 0.0:
        return None
    return {
        "context": str(context).strip(),
        "question": str(question).strip(),
        "choices": [str(c).strip() for c in options],
        "target_probs": [p / total for p in float_probs],
    }


def is_heldout_context(context: str) -> bool:
    """Matches jevmma.dataset.deterministic_split: True for 'val' or 'ood' (5% held out from training)."""
    digest = hashlib.sha256(context.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(2**32)
    return bucket < 0.05


def fetch_calibration_records(dataset_id: str, count: int, offset: int = 700000) -> list[dict]:
    """Fetch clean held-out records from HF Datasets Server API (zero extra dependencies)."""
    records: list[dict] = []
    batch_size = 100
    cur_offset = offset
    pbar = tqdm(total=count, desc="Fetching held-out calibration rows", unit="row")
    while len(records) < count:
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode(
                {
                    "dataset": dataset_id,
                    "config": "default",
                    "split": "train",
                    "offset": cur_offset,
                    "length": batch_size,
                }
            )
        )
        req = urllib.request.Request(url, headers={"User-Agent": "jevmma-calibration/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for item in rows:
            norm = normalize_record(item.get("row", {}))
            if norm is not None and is_heldout_context(norm["context"]):
                records.append(norm)
                pbar.update(1)
                if len(records) >= count:
                    break
        cur_offset += batch_size
    pbar.close()
    if not records:
        raise RuntimeError(f"Could not fetch any valid calibration records from {dataset_id}")
    return records


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / temp
    scaled = scaled - np.max(scaled)
    exps = np.exp(scaled)
    return exps / np.sum(exps)


def eval_temperature(
    logits_list: list[np.ndarray],
    targets_list: list[np.ndarray],
    temp: float,
) -> dict[str, float]:
    kls, briers, confs, corrects = [], [], [], []
    eps = 1e-8
    for logits, target in zip(logits_list, targets_list):
        p = softmax_np(logits, temp=temp)
        p_clip = np.clip(p, eps, 1.0)
        t_clip = np.clip(target, eps, 1.0)
        kl = float(np.sum(t_clip * (np.log(t_clip) - np.log(p_clip))))
        brier = float(np.sum((p - target) ** 2))
        kls.append(kl)
        briers.append(brier)
        confs.append(float(np.max(p)))
        corrects.append(float(int(np.argmax(p)) == int(np.argmax(target))))

    confs_arr = np.array(confs)
    corr_arr = np.array(corrects)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confs_arr > b0) & (confs_arr <= b1) if b0 > 0 else (confs_arr >= b0) & (confs_arr <= b1)
        if np.any(mask):
            ece += (np.sum(mask) / len(confs_arr)) * abs(float(np.mean(corr_arr[mask])) - float(np.mean(confs_arr[mask])))

    return {
        "kl": float(np.mean(kls)),
        "brier": float(np.mean(briers)),
        "ece": float(ece),
        "acc": float(np.mean(corr_arr)),
    }


def search_best_temp(
    logits_list: list[np.ndarray],
    targets_list: list[np.ndarray],
    label: str,
    objective: str = "kl",
) -> tuple[float, dict[str, float]]:
    grid = np.round(np.arange(0.40, 3.01, 0.01), 2)
    best_t = 1.0
    best_metrics = eval_temperature(logits_list, targets_list, 1.0)
    for t in tqdm(grid, desc=f"Optimizing T ({label})", unit="step", leave=False):
        m = eval_temperature(logits_list, targets_list, float(t))
        if m[objective] < best_metrics[objective]:
            best_t = float(t)
            best_metrics = m
    return best_t, best_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="artifacts/jevma-4-E2B-it-L25-MLX-4bit")
    parser.add_argument("--dataset-id", type=str, default="SargeDev/jev-distill-corpus-v3")
    parser.add_argument("--samples", type=int, default=400, help="Number of held-out validation rows to fit temperature on")
    parser.add_argument("--offset", type=int, default=700000, help="Dataset row offset (tail of corpus, separate from JevBench)")
    parser.add_argument("--objective", choices=["kl", "brier", "ece"], default="kl")
    parser.add_argument("--write", action="store_true", help="Write calibration.json into the model directory")
    parser.add_argument("--run-jevbench", action="store_true", help="After writing calibration.json, run Official JevBench on this model")
    args = parser.parse_args()

    model_path = Path(args.model)
    cal_file = model_path / "calibration.json"

    # 1. Fetch clean held-out calibration rows
    records = fetch_calibration_records(args.dataset_id, count=args.samples, offset=args.offset)

    # 2. Load MLX model on Metal GPU (temporarily ignore any existing calibration.json)
    mx.set_default_device(mx.gpu)
    print(f"\nLoading {args.model} on Apple Silicon Metal ({mx.default_device()})...")
    model = JevmmaMLX.from_pretrained(args.model)
    model.calibration = {}

    logits_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    logits_bin, targets_bin = [], []
    logits_multi, targets_multi = [], []

    correct_so_far = 0
    pbar = tqdm(records, desc="Collecting raw MLX logits", unit="sample")
    for idx, rec in enumerate(pbar, start=1):
        raw_logits = np.array(
            model.predict_logits(context=rec["context"], choices=rec["choices"], question=rec.get("question")),
            dtype=np.float64,
        )
        target = np.array(rec["target_probs"], dtype=np.float64)
        logits_all.append(raw_logits)
        targets_all.append(target)

        if len(rec["choices"]) == 2:
            logits_bin.append(raw_logits)
            targets_bin.append(target)
        else:
            logits_multi.append(raw_logits)
            targets_multi.append(target)

        if int(np.argmax(raw_logits)) == int(np.argmax(target)):
            correct_so_far += 1
        pbar.set_postfix(acc=f"{correct_so_far/idx*100:.1f}%")

    # 3. Evaluate baseline (T = 1.0) vs fitted temperature(s)
    base_all = eval_temperature(logits_all, targets_all, 1.0)
    best_t_all, opt_all = search_best_temp(logits_all, targets_all, "global", objective=args.objective)

    cal_payload: dict[str, float | str | int] = {
        "temperature": best_t_all,
        "objective": args.objective,
        "calibration_samples": len(records),
    }

    print("\n================ TEMPERATURE CALIBRATION RESULTS ================")
    print(f"Samples: {len(records)} (binary={len(logits_bin)}, multi={len(logits_multi)}) | Objective: {args.objective}")
    print(f"Baseline (T=1.00)     | KL={base_all['kl']:.4f} | Brier={base_all['brier']:.4f} | ECE={base_all['ece']:.4f} | Acc={base_all['acc']*100:.2f}%")
    print(f"Global   (T={best_t_all:.2f})     | KL={opt_all['kl']:.4f} | Brier={opt_all['brier']:.4f} | ECE={opt_all['ece']:.4f} | Acc={opt_all['acc']*100:.2f}%")

    if len(logits_bin) >= 25 and len(logits_multi) >= 25:
        base_bin = eval_temperature(logits_bin, targets_bin, 1.0)
        best_t_bin, opt_bin = search_best_temp(logits_bin, targets_bin, "binary", objective=args.objective)
        base_mul = eval_temperature(logits_multi, targets_multi, 1.0)
        best_t_mul, opt_mul = search_best_temp(logits_multi, targets_multi, "multi", objective=args.objective)
        cal_payload["temperature_binary"] = best_t_bin
        cal_payload["temperature_multi"] = best_t_mul
        print(f"  Binary (T=1.00->{best_t_bin:.2f}) | KL={base_bin['kl']:.4f}->{opt_bin['kl']:.4f} | ECE={base_bin['ece']:.4f}->{opt_bin['ece']:.4f}")
        print(f"  Multi  (T=1.00->{best_t_mul:.2f}) | KL={base_mul['kl']:.4f}->{opt_mul['kl']:.4f} | ECE={base_mul['ece']:.4f}->{opt_mul['ece']:.4f}")
    print("=================================================================\n")
    print("Fitted calibration.json:")
    print(json.dumps(cal_payload, indent=2))

    if args.write or args.run_jevbench:
        if not model_path.is_dir():
            raise ValueError(f"--write requires a local model directory, got: {args.model}")
        cal_file.write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {cal_file}")

    if args.run_jevbench:
        print("\nRunning Official JevBench with calibration.json active...")
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "benchmark_mlx_jevbench_mac.py"),
                "--models",
                str(model_path),
                "--reports-dir",
                "reports/jevbench/l25_mlx_calibrated",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
