#!/usr/bin/env python3
"""Export CUDA (8-bit, 4-bit) quants of L25 and run official JevBench across all CUDA & ONNX variants."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

from jevmma.modeling import DecisionHead


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**3)


def export_cuda_quants(source_model: str, out_root: Path, repo_root: Path) -> None:
    """Create bitsandbytes 8-bit and 4-bit CUDA builds of L25 (keeping float32 DecisionHead)."""
    tokenizer = AutoTokenizer.from_pretrained(source_model)
    head = DecisionHead.from_pretrained(source_model, device="cpu")

    specs = [
        (
            "cuda_8bit",
            BitsAndBytesConfig(load_in_8bit=True),
        ),
        (
            "cuda_4bit",
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            ),
        ),
    ]

    for name, bnb_cfg in specs:
        target_dir = out_root / name
        print(f"\n=== Exporting {name} -> {target_dir} ===")
        shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.mkdir(parents=True, exist_ok=True)

        model = AutoModel.from_pretrained(
            source_model,
            quantization_config=bnb_cfg,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        model.save_pretrained(target_dir, safe_serialization=True)
        tokenizer.save_pretrained(target_dir)
        head.save_pretrained(target_dir)

        for src_rel, dst_name in (
            ("hf_bundle/jevmma.py", "jevmma.py"),
            ("handler.py", "handler.py"),
            ("LICENSE", "LICENSE"),
        ):
            src = repo_root / src_rel
            if src.is_file():
                shutil.copy2(src, target_dir / dst_name)

        print(f"Saved {name} ({dir_size_gb(target_dir):.2f} GB)")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def ensure_jevbench(jevbench_dir: Path) -> None:
    if not jevbench_dir.exists():
        print(f"Cloning official JevBench into {jevbench_dir} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/fstandhartinger/jevbench.git", str(jevbench_dir)],
            check=True,
        )
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(jevbench_dir)], check=True)


def run_jevbench_for_variant(
    variant_name: str,
    model_arg: str,
    is_onnx: bool,
    reports_root: Path,
    repo_root: Path,
    jevbench_dir: Path,
    splits: list[str],
    port: int,
) -> dict:
    """Launch serve.py for a single variant and run official JevBench across requested splits."""
    cmd = [sys.executable, str(repo_root / "serve.py"), "--model", model_arg, "--port", str(port)]
    if is_onnx:
        cmd.append("--onnx")

    log_dir = reports_root / variant_name
    log_dir.mkdir(parents=True, exist_ok=True)
    server_log = open(log_dir / "server.log", "w", encoding="utf-8")

    print(f"\n============================================================")
    print(f"Launching serve.py for [{variant_name}] ({model_arg}) on port {port} ...")
    print(f"============================================================")
    server = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)

    env = os.environ.copy()
    env["TYPESAFE_API_KEY"] = "local-dummy-key"

    summaries: dict[str, dict] = {}
    try:
        ready = False
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError(
                    f"serve.py exited prematurely for {variant_name} (rc={server.returncode}). "
                    f"Check {log_dir / 'server.log'}"
                )
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("loaded"):
                        ready = True
                        break
            except Exception:
                time.sleep(2)
        if not ready:
            raise TimeoutError(f"serve.py failed to load {variant_name} within 360s")

        for split in splits:
            dpath = jevbench_dir / "datasets" / "public" / f"{split}.jsonl"
            run_dir = log_dir / split
            shutil.rmtree(run_dir, ignore_errors=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n--- JevBench [{variant_name} / {split}] ---")
            subprocess.run(
                [
                    sys.executable, "-m", "jevbench.cli", "run",
                    "--tasks", str(dpath),
                    "--adapter", "typesafe",
                    "--endpoint", f"http://127.0.0.1:{port}",
                    "--key-env", "TYPESAFE_API_KEY",
                    "--model", variant_name,
                    "--price-in-per-m", "0",
                    "--price-out-per-m", "0",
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
            summaries[split] = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        server_log.close()

    return summaries


def format_markdown_table(all_results: dict) -> str:
    lines = [
        "| Variant | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` ECE | `original` p50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in all_results.items():
        disk = info.get("disk_gb")
        disk_str = f"{disk:.2f}" if isinstance(disk, (int, float)) and disk > 0 else "—"
        jb = info.get("jevbench", {})
        e = jb.get("easy", {})
        o = jb.get("original", {})
        h = jb.get("hard", {})

        def pct(d: dict, k: str = "accuracy") -> str:
            v = d.get(k)
            return f"{v*100:.2f}%" if isinstance(v, (int, float)) else "—"

        def ece(d: dict) -> str:
            v = d.get("ece", {}).get("ece")
            return f"{v:.4f}" if isinstance(v, (int, float)) else "—"

        para = o.get("paraphrase_consistency", {}).get("agreement")
        para_str = f"{para*100:.1f}%" if isinstance(para, (int, float)) else "—"
        p50 = o.get("latency", {}).get("p50_s")
        p50_str = f"{p50*1000:.1f} ms" if isinstance(p50, (int, float)) else "—"

        lines.append(
            f"| **`{name}`** | {disk_str} | {pct(e)} | {ece(e)} | {pct(o)} | {ece(o)} | {para_str} | {pct(h)} | {ece(h)} | {p50_str} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", type=str, default="p-hoep/jevma-4-E2B-it-L25")
    parser.add_argument("--out-root", type=str, default="/content/drive/MyDrive/jevma-4-E2B-it/quants_L25_full")
    parser.add_argument("--jevbench-dir", type=str, default="/tmp/jevbench")
    parser.add_argument("--skip-cuda-export", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", help="Skip variants already present in summary JSON")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["cuda_bf16", "cuda_8bit", "cuda_4bit", "onnx_q4_webgpu", "onnx_q8", "onnx_fp16"],
    )
    parser.add_argument("--splits", nargs="+", default=["easy", "original", "hard"])
    parser.add_argument("--base-port", type=int, default=8100)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    reports_root = out_root / "jevbench_reports"
    reports_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "jevbench_all_quants_summary.json"

    if not args.skip_cuda_export:
        export_cuda_quants(args.source_model, out_root, repo_root)

    ensure_jevbench(Path(args.jevbench_dir))

    all_results: dict = {}
    if summary_path.exists():
        try:
            all_results = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            all_results = {}

    variant_map = {
        "cuda_bf16": (args.source_model, False, None),
        "cuda_8bit": (str(out_root / "cuda_8bit"), False, out_root / "cuda_8bit"),
        "cuda_4bit": (str(out_root / "cuda_4bit"), False, out_root / "cuda_4bit"),
        "onnx_q4_webgpu": (str(out_root / "onnx_q4_webgpu"), True, out_root / "onnx_q4_webgpu"),
        "onnx_q8": (str(out_root / "onnx_q8"), True, out_root / "onnx_q8"),
        "onnx_fp16": (str(out_root / "onnx_fp16"), True, out_root / "onnx_fp16"),
    }

    for idx, vname in enumerate(args.variants):
        if vname not in variant_map:
            print(f"Skipping unknown variant: {vname}")
            continue
        if args.skip_existing and vname in all_results and all(s in all_results[vname].get("jevbench", {}) for s in args.splits):
            print(f"Skipping {vname} (already benchmarked in {summary_path})")
            continue

        model_arg, is_onnx, local_dir = variant_map[vname]
        if local_dir is not None and not local_dir.exists():
            print(f"WARNING: {local_dir} not found; skipping {vname}.")
            continue

        jb = run_jevbench_for_variant(
            variant_name=vname,
            model_arg=model_arg,
            is_onnx=is_onnx,
            reports_root=reports_root,
            repo_root=repo_root,
            jevbench_dir=Path(args.jevbench_dir),
            splits=args.splits,
            port=args.base_port + idx,
        )
        all_results[vname] = {
            "model": model_arg,
            "is_onnx": is_onnx,
            "disk_gb": round(dir_size_gb(local_dir), 3) if local_dir is not None else 6.19,
            "jevbench": jb,
        }
        summary_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")

    md_table = format_markdown_table(all_results)
    md_path = out_root / "jevbench_all_quants_table.md"
    md_path.write_text(md_table + "\n", encoding="utf-8")

    print("\n\n================ OFFICIAL JEVBENCH SUMMARY (ALL L25 QUANTS) ================\n")
    print(md_table)
    print(f"\nSaved JSON:     {summary_path}")
    print(f"Saved Markdown: {md_path}")


if __name__ == "__main__":
    main()
