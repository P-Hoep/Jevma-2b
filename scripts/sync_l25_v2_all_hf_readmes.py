#!/usr/bin/env python3
"""Merge RTX 5090 CUDA/ONNX + Apple Silicon MLX JevBench JSONs and sync unified README.md cards to all L25-v2 HF repos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent

# Reuse canonical variant metadata & card builder
import sys

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from benchmark_and_sync_l25_v2_colab import VARIANT_SPECS, build_variant_card  # noqa: E402

ORDER = ["bf16", "mlx_4bit", "onnx_q4", "mlx_6bit", "mlx_8bit", "8bit", "4bit", "hard_stage2"]


def build_unified_family_table(all_results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Variant | Hardware | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Para | `hard` Acc | `hard` Brier (↓) | `orig` p50 / p95 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in ORDER:
        if key not in all_results:
            continue
        rec = all_results[key]
        spec = VARIANT_SPECS[key]
        s = rec["splits"]
        e, o, h = s["easy"], s["original"], s["hard"]
        para = o.get("paraphrase_consistency", {}).get("agreement")
        para_str = f"{para*100:.1f}%" if para is not None else "—"
        size_str = f"{rec['disk_gb']:.2f}" if rec.get("disk_gb") else "—"
        hw = rec.get("hardware") or ("Apple Silicon Metal" if spec.get("is_mlx") else "RTX 5090")
        p50 = o["latency"]["p50_s"] * 1000
        p95 = o["latency"]["p95_s"] * 1000
        lines.append(
            f"| [`{spec['repo_id'].split('/')[-1]}`](https://huggingface.co/{spec['repo_id']}) "
            f"| {hw} | {size_str} "
            f"| **{e['accuracy']*100:.2f}%** | {e['ece']['ece']:.4f} "
            f"| **{o['accuracy']*100:.2f}%** | {o['ece']['ece']:.4f} | {para_str} "
            f"| **{h['accuracy']*100:.2f}%** | {h['brier_mean']:.4f} "
            f"| {p50:.1f} / {p95:.1f} ms |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cuda-summary",
        type=str,
        default=str(REPO_ROOT / "runs" / "vast_l25_v2_bench_5090" / "reports" / "l25_v2_jevbench_summary.json"),
    )
    parser.add_argument(
        "--mlx-summary",
        type=str,
        default=str(REPO_ROOT / "reports" / "jevbench_l25_v2_mlx" / "l25_v2_jevbench_summary.json"),
    )
    parser.add_argument("--upload", action="store_true", help="Upload unified README.md cards to all L25-v2 HF repos")
    args = parser.parse_args()

    merged: dict[str, dict[str, Any]] = {}
    for path_str, default_hw in [(args.cuda_summary, "RTX 5090"), (args.mlx_summary, "Apple Silicon Metal")]:
        p = Path(path_str)
        if not p.is_file():
            print(f"[Info] Summary not found (skipping): {p}")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for k, v in data.items():
            if not v.get("hardware"):
                v["hardware"] = default_hw
            # Note ONNX CPU fallback clearly if p50 > 200ms on RTX 5090 box
            if k == "onnx_q4" and v["splits"]["original"]["latency"]["p50_s"] > 0.2 and "CPU" not in v["hardware"]:
                v["hardware"] = f"{v['hardware']} (ORT CPU)"
            merged[k] = v

    if not merged:
        raise FileNotFoundError("No JevBench summary JSONs found to merge.")

    table_md = build_unified_family_table(merged)
    print("\n================ UNIFIED L25-v2 FAMILY TABLE ================\n")
    print(table_md)

    out_json = REPO_ROOT / "reports" / "l25_v2_unified_jevbench.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved merged summary to {out_json}")

    if args.upload:
        api = HfApi()
        sdk_py = REPO_ROOT / "hf_bundle" / "jevmma.py"
        sdk_mlx = REPO_ROOT / "hf_bundle" / "jevmma_mlx.py"
        for key in ORDER:
            if key not in merged:
                continue
            spec = VARIANT_SPECS[key]
            repo_id = spec["repo_id"]
            # Build variant card and swap in the full unified table across CUDA + MLX + ONNX
            card = build_variant_card(key, merged)
            marker = "## Full `L25-v2` Family Comparison"
            if marker in card:
                pre, rest = card.split(marker, 1)
                _, post = rest.split("## Quickstart", 1)
                card = f"{pre}{marker}\n\n{table_md}\n\n## Quickstart{post}"
            tmp_card = REPO_ROOT / "reports" / f"_README_{key}.md"
            tmp_card.write_text(card, encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(tmp_card),
                path_in_repo="README.md",
                repo_id=repo_id,
                commit_message=f"Sync unified L25-v2 JevBench table (RTX 5090 + Apple Silicon MLX + ONNX-Q4)",
            )
            tmp_card.unlink(missing_ok=True)
            if spec.get("is_mlx") and sdk_mlx.is_file():
                api.upload_file(path_or_fileobj=str(sdk_mlx), path_in_repo="jevmma_mlx.py", repo_id=repo_id, commit_message="Sync jevmma_mlx.py SDK")
            elif not spec.get("is_onnx") and sdk_py.is_file():
                api.upload_file(path_or_fileobj=str(sdk_py), path_in_repo="jevmma.py", repo_id=repo_id, commit_message="Sync jevmma.py SDK")
            print(f"[OK] Synced unified card -> https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
