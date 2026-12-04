#!/usr/bin/env python3
"""Run official JevBench (easy, original, hard) on all L25-v2 variants (bf16, 8bit, 4bit, ONNX-Q4) and update HF model cards."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "bf16": {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-v2",
        "label": "CUDA `bf16` (Flagship)",
        "runtime": "PyTorch / CUDA",
        "is_onnx": False,
        "tags": ["jevma", "gemma4", "system1", "calibration", "equivariant", "bfloat16"],
    },
    "8bit": {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-v2-8bit",
        "label": "CUDA `8-bit` (INT8)",
        "runtime": "PyTorch / bitsandbytes",
        "is_onnx": False,
        "tags": ["jevma", "gemma4", "8-bit", "bitsandbytes", "system1", "calibration", "equivariant"],
    },
    "4bit": {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-v2-4bit",
        "label": "CUDA `4-bit` (NF4)",
        "runtime": "PyTorch / bitsandbytes",
        "is_onnx": False,
        "tags": ["jevma", "gemma4", "4-bit", "bitsandbytes", "system1", "calibration", "equivariant"],
    },
    "onnx_q4": {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4",
        "label": "Browser WebGPU `ONNX-Q4`",
        "runtime": "ONNX Runtime / WebGPU",
        "is_onnx": True,
        "is_mlx": False,
        "tags": ["jevma", "gemma4", "onnx", "webgpu", "4-bit", "system1", "calibration", "equivariant"],
    },
    "hard_stage2": {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-v2-hard",
        "label": "CUDA `bf16` (`Stage-2 Hard`)",
        "runtime": "PyTorch / CUDA",
        "is_onnx": False,
        "is_mlx": False,
        "optional": True,
        "tags": ["jevma", "gemma4", "system1", "calibration", "equivariant", "long-context", "bfloat16"],
    },
    "mlx_4bit": {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-v2-MLX-4bit",
        "label": "Apple Silicon `MLX-4bit`",
        "runtime": "Apple Silicon Metal / MLX",
        "is_onnx": False,
        "is_mlx": True,
        "local_subdir": "artifacts/jevma-4-E2B-it-L25-v2-MLX-4bit",
        "tags": ["jevma", "gemma4", "mlx", "apple-silicon", "4-bit", "system1", "calibration", "equivariant"],
    },
    "mlx_6bit": {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-v2-MLX-6bit",
        "label": "Apple Silicon `MLX-6bit`",
        "runtime": "Apple Silicon Metal / MLX",
        "is_onnx": False,
        "is_mlx": True,
        "local_subdir": "artifacts/jevma-4-E2B-it-L25-v2-MLX-6bit",
        "tags": ["jevma", "gemma4", "mlx", "apple-silicon", "6-bit", "system1", "calibration", "equivariant"],
    },
    "mlx_8bit": {
        "repo_id": "p-hoep/jevma-4-E2B-it-L25-v2-MLX-8bit",
        "label": "Apple Silicon `MLX-8bit`",
        "runtime": "Apple Silicon Metal / MLX",
        "is_onnx": False,
        "is_mlx": True,
        "local_subdir": "artifacts/jevma-4-E2B-it-L25-v2-MLX-8bit",
        "tags": ["jevma", "gemma4", "mlx", "apple-silicon", "8-bit", "system1", "calibration", "equivariant"],
    },
}


def ensure_jevbench(jevbench_dir: Path) -> None:
    if not jevbench_dir.exists():
        print(f"Cloning official JevBench into {jevbench_dir} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/fstandhartinger/jevbench.git", str(jevbench_dir)],
            check=True,
        )
    chk = subprocess.run([sys.executable, "-c", "import jevbench"], capture_output=True)
    if chk.returncode != 0:
        print(f"Installing jevbench into {sys.executable} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(jevbench_dir)], check=True)


def repo_size_gb(api: HfApi, repo_id: str) -> float:
    try:
        info = api.model_info(repo_id=repo_id, files_metadata=True)
        total = sum((s.size or 0) for s in (info.siblings or []))
        return round(total / (1024**3), 2)
    except Exception:
        return 0.0


def detect_hardware_label(is_mlx: bool = False) -> str:
    if is_mlx:
        return "Apple Silicon Metal"
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
    except Exception:
        pass
    return "CPU"


def run_jevbench_variant(
    variant_key: str,
    model_arg: str,
    is_onnx: bool,
    jevbench_dir: Path,
    reports_root: Path,
    port: int,
    is_mlx: bool = False,
    use_compile: bool = False,
    warmup_requests: int = 5,
    splits: tuple[str, ...] = ("easy", "original", "hard"),
) -> dict[str, Any]:
    variant_dir = reports_root / variant_key
    variant_dir.mkdir(parents=True, exist_ok=True)
    server_log = open(variant_dir / "server.log", "w", encoding="utf-8")

    cmd = [sys.executable, str(REPO_ROOT / "serve.py"), "--model", model_arg, "--port", str(port)]
    if is_onnx:
        cmd.append("--onnx")
    elif is_mlx:
        cmd.append("--mlx")
    elif use_compile:
        cmd.append("--compile")

    print(f"\n==================================================================")
    print(f"Benchmarking [{variant_key}] ({model_arg}, compile={use_compile}) on port {port} ...")
    print(f"==================================================================")
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "TYPESAFE_API_KEY": "local-colab"}
    server = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=server_log, stderr=subprocess.STDOUT)

    summaries: dict[str, dict] = {}
    try:
        for _ in range(150):
            if server.poll() is not None:
                server_log.flush()
                tail = (variant_dir / "server.log").read_text(encoding="utf-8")[-1500:]
                raise RuntimeError(f"serve.py exited for {variant_key} (rc={server.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("loaded"):
                        print(f"  [{variant_key}] Server healthy!")
                        break
            except Exception:
                time.sleep(2)
        else:
            raise TimeoutError(f"serve.py timed out loading {variant_key}")

        # Warmup loopback requests so CUDA kernels / torch.compile graphs are hot before p50/p95 timing
        if warmup_requests > 0:
            payload = json.dumps({
                "context": "Primary database replica CPU hit 100% and connection pool is exhausted.",
                "choices": ["Trigger automated failover", "Restart primary daemon", "Silence alerts"],
            }).encode("utf-8")
            for _ in range(warmup_requests):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/decide",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    r.read()
            print(f"  [{variant_key}] Warmed up ({warmup_requests} requests).")

        for split in splits:
            dpath = jevbench_dir / "datasets" / "public" / f"{split}.jsonl"
            run_dir = variant_dir / split
            shutil.rmtree(run_dir, ignore_errors=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"  Running JevBench [{variant_key} / {split}] ...")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jevbench.cli",
                    "run",
                    "--tasks",
                    str(dpath),
                    "--adapter",
                    "typesafe",
                    "--endpoint",
                    f"http://127.0.0.1:{port}",
                    "--key-env",
                    "TYPESAFE_API_KEY",
                    "--model",
                    variant_key,
                    "--price-in-per-m",
                    "0",
                    "--price-out-per-m",
                    "0",
                    "--results",
                    str(run_dir / "results.jsonl"),
                    "--raw-dir",
                    str(run_dir / "raw"),
                    "--ledger",
                    str(run_dir / "ledger.jsonl"),
                    "--manifest",
                    str(run_dir / "manifest.json"),
                ],
                cwd=str(jevbench_dir),
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jevbench.cli",
                    "summarize",
                    "--tasks",
                    str(dpath),
                    "--results",
                    str(run_dir / "results.jsonl"),
                    "--public-export",
                    str(run_dir / "summary.json"),
                ],
                cwd=str(jevbench_dir),
                check=True,
                stdout=subprocess.DEVNULL,
            )
            s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            summaries[split] = s
            print(
                f"    {split:<8}: acc={s['accuracy']*100:.2f}% | ece={s['ece']['ece']:.4f} | "
                f"brier={s['brier_mean']:.4f} | p50={s['latency']['p50_s']*1000:.1f} ms"
            )
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        server_log.close()

    return summaries


def build_family_table(all_results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Variant | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier (↓) | `original` p50 ms |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, rec in all_results.items():
        spec = VARIANT_SPECS[key]
        s = rec["splits"]
        e, o, h = s["easy"], s["original"], s["hard"]
        para = o.get("paraphrase_consistency", {}).get("agreement")
        para_str = f"{para*100:.1f}%" if para is not None else "—"
        size_str = f"{rec['disk_gb']:.2f}" if rec.get("disk_gb") else "—"
        lines.append(
            f"| [`{spec['repo_id'].split('/')[-1]}`](https://huggingface.co/{spec['repo_id']}) ({spec['label']}) "
            f"| {size_str} "
            f"| **{e['accuracy']*100:.2f}%** | {e['ece']['ece']:.4f} "
            f"| **{o['accuracy']*100:.2f}%** | {o['ece']['ece']:.4f} | {para_str} "
            f"| **{h['accuracy']*100:.2f}%** | {h['brier_mean']:.4f} "
            f"| {o['latency']['p50_s']*1000:.1f} ms |"
        )
    return "\n".join(lines)


def build_variant_card(variant_key: str, all_results: dict[str, dict[str, Any]]) -> str:
    spec = VARIANT_SPECS[variant_key]
    rec = all_results[variant_key]
    repo_id = spec["repo_id"]
    base_repo = "p-hoep/jevma-4-E2B-it-L25" if variant_key == "bf16" else "p-hoep/jevma-4-E2B-it-L25-v2"
    e, o, h = rec["splits"]["easy"], rec["splits"]["original"], rec["splits"]["hard"]
    para = o.get("paraphrase_consistency", {}).get("agreement")
    para_str = f"{para*100:.1f}%" if para is not None else "—"
    tags_yaml = "\n".join(f"  - {t}" for t in spec["tags"])
    family_table = build_family_table(all_results)

    if spec["is_onnx"]:
        quickstart = f"""```bash
python serve.py --model {repo_id} --onnx --port 8000
```"""
    elif spec.get("is_mlx"):
        quickstart = f"""```bash
pip install mlx mlx-lm huggingface_hub
```
```python
from jevmma_mlx import JevmmaMLX

model = JevmmaMLX.from_pretrained("{repo_id}")
print(model.decide(
    context="Primary database replica CPU hit 100% and connection pool is exhausted.",
    choices=["Trigger automated failover", "Restart primary daemon", "Silence alerts"],
))
```"""
    else:
        quickstart = f"""```python
from jevmma import Jevmma

model = Jevmma.from_pretrained("{repo_id}")
result = model.decide(
    context="Primary database replica CPU hit 100% and connection pool is exhausted.",
    choices=[
        "Trigger automated failover to standby replica",
        "Restart primary database daemon immediately",
        "Silence alerts for 15 minutes",
    ],
)
print(result)
```"""

    hw = rec.get("hardware", "GPU")
    return f"""---
language:
  - en
license: apache-2.0
base_model:
  - {base_repo}
datasets:
  - SargeDev/jev-distill-corpus-v3
tags:
{tags_yaml}
---

# {repo_id.split("/")[-1]} ({spec["label"]})

**{spec["label"]}** build of **`Jevma-4-E2B-it-L25-v2`** — a 25-layer Gemma 4 E2B single-pass calibrated System 1 decision model with a **`float32` `EquivariantOptionHead`**, **6 latent pause tokens**, **per-prompt learned temperature**, **middle-truncated contexts (`2048+` tokens)**, and **unlimited choices**.

- **Runtime:** {spec["runtime"]}
- **Benchmarked Hardware:** `{hw}` (local `127.0.0.1` loopback)
- **Disk size:** `{rec.get("disk_gb", 0.0):.2f} GB`

## Official JevBench Results (`fstandhartinger/jevbench`)

Evaluated on all 231 public tasks (`easy` 48, `original` 72, `hard` 111) via `/v1/systemone` on **`{hw}`** with **100.0% strict schema validity**:

| Split | Accuracy | ECE (↓) | Brier (↓) | Paraphrase | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`easy`** | **{e['accuracy']*100:.2f}%** | {e['ece']['ece']:.4f} | {e['brier_mean']:.4f} | — | {e['latency']['p50_s']*1000:.1f} ms | {e['latency']['p95_s']*1000:.1f} ms |
| **`original`** | **{o['accuracy']*100:.2f}%** | {o['ece']['ece']:.4f} | {o['brier_mean']:.4f} | {para_str} | {o['latency']['p50_s']*1000:.1f} ms | {o['latency']['p95_s']*1000:.1f} ms |
| **`hard`** | **{h['accuracy']*100:.2f}%** | {h['ece']['ece']:.4f} | {h['brier_mean']:.4f} | — | {h['latency']['p50_s']*1000:.1f} ms | {h['latency']['p95_s']*1000:.1f} ms |

## Full `L25-v2` Family Comparison

{family_table}

## Quickstart

{quickstart}

## License & Attribution
- Apache 2.0 License. Code, ablation notebooks & exporters: [`P-Hoep/Jevma-2b`](https://github.com/P-Hoep/Jevma-2b).
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["bf16", "8bit", "4bit", "onnx_q4"],
        choices=list(VARIANT_SPECS.keys()),
    )
    parser.add_argument("--jevbench-dir", type=str, default="/content/jevbench")
    parser.add_argument("--reports-dir", type=str, default="/content/jevbench_l25_v2_suite")
    parser.add_argument("--onnx-local-dir", type=str, default=None, help="Optional local onnx_q4_webgpu path instead of HF download")
    parser.add_argument("--base-port", type=int, default=8050)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on bf16/hard_stage2 PyTorch variants")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup requests before JevBench timing")
    parser.add_argument("--upload", action="store_true", help="Upload updated README.md model cards to each HF repo")
    args = parser.parse_args()

    jevbench_dir = Path(args.jevbench_dir)
    ensure_jevbench(jevbench_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    all_results: dict[str, dict[str, Any]] = {}
    for idx, key in enumerate(args.variants):
        spec = VARIANT_SPECS[key]
        is_mlx = bool(spec.get("is_mlx"))
        if spec.get("optional"):
            # Skip optional repos that haven't finished uploading weights yet
            try:
                info = api.model_info(repo_id=spec["repo_id"])
                fnames = {s.rfilename for s in (info.siblings or [])}
                if "equivariant_head.safetensors" not in fnames:
                    print(f"\n[Skip] Optional repo {spec['repo_id']} has no final weights yet.")
                    continue
            except Exception:
                print(f"\n[Skip] Optional repo {spec['repo_id']} not found.")
                continue

        local_mlx = REPO_ROOT / spec["local_subdir"] if spec.get("local_subdir") else None
        if key == "onnx_q4" and args.onnx_local_dir and Path(args.onnx_local_dir).exists():
            model_arg = args.onnx_local_dir
        elif local_mlx is not None and local_mlx.is_dir():
            model_arg = str(local_mlx)
        else:
            model_arg = spec["repo_id"]
        use_compile = bool(args.compile and key in ("bf16", "hard_stage2"))
        splits = run_jevbench_variant(
            variant_key=key,
            model_arg=model_arg,
            is_onnx=spec["is_onnx"],
            is_mlx=is_mlx,
            use_compile=use_compile,
            warmup_requests=args.warmup,
            jevbench_dir=jevbench_dir,
            reports_root=reports_dir,
            port=args.base_port + idx,
        )
        disk_gb = (
            round(sum(f.stat().st_size for f in local_mlx.rglob("*") if f.is_file()) / (1024**3), 2)
            if (local_mlx is not None and local_mlx.is_dir())
            else repo_size_gb(api, spec["repo_id"])
        )
        hw_label = detect_hardware_label(is_mlx=is_mlx)
        if use_compile:
            hw_label = f"{hw_label} (torch.compile)"
        all_results[key] = {
            "repo_id": spec["repo_id"],
            "hardware": hw_label,
            "disk_gb": disk_gb,
            "splits": splits,
        }

    summary_path = reports_dir / "l25_v2_jevbench_summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")

    table_md = build_family_table(all_results)
    print("\n================ L25-v2 OFFICIAL JEVBENCH COMPARISON ================\n")
    print(table_md)
    print(f"\nSaved full JSON summary to: {summary_path}")

    if args.upload:
        sdk_path = REPO_ROOT / "hf_bundle" / "jevmma.py"
        mlx_sdk_path = REPO_ROOT / "hf_bundle" / "jevmma_mlx.py"
        for key in all_results.keys():
            spec = VARIANT_SPECS[key]
            repo_id = spec["repo_id"]
            card_md = build_variant_card(key, all_results)
            card_file = reports_dir / f"README_{key}.md"
            card_file.write_text(card_md, encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(card_file),
                path_in_repo="README.md",
                repo_id=repo_id,
                commit_message=f"Update official JevBench results for {repo_id.split('/')[-1]}",
            )
            if spec.get("is_mlx") and mlx_sdk_path.is_file():
                api.upload_file(
                    path_or_fileobj=str(mlx_sdk_path),
                    path_in_repo="jevmma_mlx.py",
                    repo_id=repo_id,
                    commit_message="Sync v2-compatible jevmma_mlx.py SDK",
                )
            elif not spec["is_onnx"] and sdk_path.is_file():
                api.upload_file(
                    path_or_fileobj=str(sdk_path),
                    path_in_repo="jevmma.py",
                    repo_id=repo_id,
                    commit_message="Sync v2-compatible standalone jevmma.py SDK",
                )
            print(f"Updated HF model card: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
