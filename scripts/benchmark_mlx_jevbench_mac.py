#!/usr/bin/env python3
"""Run Official JevBench (easy, original, hard) on local Apple Silicon MLX models and generate a Markdown + JSON report."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**3)


def ensure_jevbench(jevbench_dir: Path) -> None:
    if not jevbench_dir.exists():
        print(f"Cloning official JevBench into {jevbench_dir} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/fstandhartinger/jevbench.git", str(jevbench_dir)],
            check=True,
        )
    # Check if jevbench is importable in current Python (.venv-mlx)
    chk = subprocess.run([sys.executable, "-c", "import jevbench"], capture_output=True)
    if chk.returncode != 0:
        print(f"Installing jevbench into {sys.executable} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(jevbench_dir)], check=True)


def run_jevbench_for_mlx(
    variant_name: str,
    model_path: str,
    reports_root: Path,
    jevbench_dir: Path,
    splits: list[str],
    port: int,
) -> dict:
    """Launch serve.py --mlx for one MLX variant and run official JevBench."""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "serve.py"),
        "--model",
        model_path,
        "--mlx",
        "--port",
        str(port),
    ]

    variant_dir = reports_root / variant_name
    variant_dir.mkdir(parents=True, exist_ok=True)
    server_log = open(variant_dir / "server.log", "w", encoding="utf-8")

    print(f"\n==================================================================")
    print(f"Starting MLX server for [{variant_name}] on port {port} ...")
    print(f"==================================================================")
    server = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)

    env = os.environ.copy()
    env["TYPESAFE_API_KEY"] = "local-dummy-key"

    summaries: dict[str, dict] = {}
    try:
        ready = False
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError(
                    f"serve.py exited prematurely for {variant_name} (rc={server.returncode}). "
                    f"Check {variant_dir / 'server.log'}"
                )
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("loaded"):
                        ready = True
                        break
            except Exception:
                time.sleep(2)
        if not ready:
            raise TimeoutError(f"serve.py failed to load {variant_name} within 240s")

        for split in splits:
            dpath = jevbench_dir / "datasets" / "public" / f"{split}.jsonl"
            run_dir = variant_dir / split
            shutil.rmtree(run_dir, ignore_errors=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n--- Official JevBench [{variant_name} / {split}] ---")
            t0 = time.perf_counter()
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
                    variant_name,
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
            )
            elapsed = time.perf_counter() - t0
            s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            summaries[split] = s
            print(
                f"  -> {split}: acc={s.get('accuracy', 0)*100:.2f}%, "
                f"ece={s.get('ece', {}).get('ece', 0):.4f}, "
                f"brier={s.get('brier_mean', 0):.4f}, "
                f"p50={s.get('latency', {}).get('p50_s', 0)*1000:.1f} ms "
                f"(wall {elapsed:.1f}s)"
            )
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        server_log.close()

    return summaries


def build_markdown_report(all_results: dict, machine_info: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Official JevBench Report — Apple Silicon MLX (`L25` Full-Corpus Suite)",
        "",
        f"- **Generated:** {now}",
        f"- **Hardware:** {machine_info}",
        "- **Benchmark:** Official `fstandhartinger/jevbench` (`easy` 48 tasks, `original` 72 tasks, `hard` 111 tasks — 231 tasks total)",
        "- **Serving:** `serve.py --mlx` (Apple Silicon Metal GPU, native `/v1/systemone` endpoint)",
        "",
        "## Summary Comparison Table",
        "",
        "| Variant | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier | `original` p50 ms | `hard` p50 ms |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def fmt_pct(d: dict, key: str = "accuracy") -> str:
        v = d.get(key)
        return f"{v*100:.2f}%" if isinstance(v, (int, float)) else "—"

    def fmt_f4(v) -> str:
        return f"{v:.4f}" if isinstance(v, (int, float)) else "—"

    def fmt_ms(d: dict) -> str:
        v = d.get("latency", {}).get("p50_s")
        return f"{v*1000:.1f} ms" if isinstance(v, (int, float)) else "—"

    for name, info in all_results.items():
        disk = info.get("disk_gb", 0.0)
        disk_str = f"{disk:.2f}" if disk > 0 else "HF"
        jb = info.get("jevbench", {})
        e = jb.get("easy", {})
        o = jb.get("original", {})
        h = jb.get("hard", {})
        para = o.get("paraphrase_consistency", {}).get("agreement")
        para_str = f"{para*100:.1f}%" if isinstance(para, (int, float)) else "—"

        lines.append(
            f"| **`{name}`** | {disk_str} | {fmt_pct(e)} | {fmt_f4(e.get('ece', {}).get('ece'))} | "
            f"{fmt_pct(o)} | {fmt_f4(o.get('ece', {}).get('ece'))} | {para_str} | "
            f"{fmt_pct(h)} | {fmt_f4(h.get('brier_mean'))} | {fmt_ms(o)} | {fmt_ms(h)} |"
        )

    lines.extend([
        "",
        "## Per-Split Detailed Metrics",
        "",
        "| Variant | Split | Accuracy | Brier (↓) | ECE (↓) | Paraphrase | p50 Latency | Failures |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name, info in all_results.items():
        for split, s in info.get("jevbench", {}).items():
            para = s.get("paraphrase_consistency", {}).get("agreement")
            para_str = f"{para*100:.1f}%" if isinstance(para, (int, float)) else "—"
            fails = s.get("counts", {}).get("failed", 0)
            lines.append(
                f"| `{name}` | `{split}` | {fmt_pct(s)} | {fmt_f4(s.get('brier_mean'))} | "
                f"{fmt_f4(s.get('ece', {}).get('ece'))} | {para_str} | {fmt_ms(s)} | {fails} |"
            )

    return "\n".join(lines) + "\n"


def get_machine_info() -> str:
    chip = platform.processor() or platform.machine()
    try:
        import mlx.core as mx

        if hasattr(mx.metal, "device_info"):
            info = mx.metal.device_info()
            gpu = info.get("device_name", chip)
            mem_gb = info.get("max_recommended_working_set_size", 0) / (1024**3)
            return f"{gpu} (MLX {mx.__version__}, {mem_gb:.1f} GB max working set)"
    except Exception:
        pass
    return f"{platform.system()} {platform.machine()}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Local MLX model dirs or HF repo IDs. Default: artifacts/jevma-4-E2B-it-L25-MLX-{4bit,6bit,8bit,3bit}",
    )
    parser.add_argument("--include-2bit", action="store_true", help="Also include 2bit and mixed_2_6 when auto-discovering")
    parser.add_argument("--splits", nargs="+", default=["easy", "original", "hard"])
    parser.add_argument("--jevbench-dir", type=str, default="/tmp/jevbench")
    parser.add_argument("--reports-dir", type=str, default="reports/jevbench/l25_mlx")
    parser.add_argument("--skip-existing", action="store_true", help="Resume cleanly by skipping already-benchmarked variants")
    parser.add_argument("--base-port", type=int, default=8200)
    args = parser.parse_args()

    ensure_jevbench(Path(args.jevbench_dir))

    if args.models:
        targets = args.models
    else:
        artifacts_dir = REPO_ROOT / "artifacts"
        preferred = [
            "jevma-4-E2B-it-L25-MLX-4bit",
            "jevma-4-E2B-it-L25-MLX-6bit",
            "jevma-4-E2B-it-L25-MLX-8bit",
            "jevma-4-E2B-it-L25-MLX-3bit",
        ]
        if args.include_2bit:
            preferred.extend([
                "jevma-4-E2B-it-L25-MLX-mixed_2_6",
                "jevma-4-E2B-it-L25-MLX-2bit",
            ])
        targets = [str(artifacts_dir / name) for name in preferred if (artifacts_dir / name).is_dir()]
        if not targets:
            raise SystemExit("No local L25 MLX folders found under artifacts/. Pass --models <path_or_repo>.")

    reports_root = REPO_ROOT / args.reports_dir
    reports_root.mkdir(parents=True, exist_ok=True)
    summary_json = reports_root / "l25_mlx_jevbench_summary.json"
    report_md = reports_root / "l25_mlx_jevbench_report.md"

    all_results: dict = {}
    if summary_json.exists():
        try:
            all_results = json.loads(summary_json.read_text(encoding="utf-8"))
        except Exception:
            all_results = {}

    machine_info = get_machine_info()
    print(f"Machine: {machine_info}")
    print(f"Models to benchmark ({len(targets)}): {[Path(t).name for t in targets]}")

    for idx, model_ref in enumerate(targets):
        vname = Path(model_ref).name
        if args.skip_existing and vname in all_results and all(s in all_results[vname].get("jevbench", {}) for s in args.splits):
            print(f"Skipping {vname} (already in {summary_json})")
            continue

        jb = run_jevbench_for_mlx(
            variant_name=vname,
            model_path=model_ref,
            reports_root=reports_root,
            jevbench_dir=Path(args.jevbench_dir),
            splits=args.splits,
            port=args.base_port + idx,
        )
        local_p = Path(model_ref)
        all_results[vname] = {
            "model": model_ref,
            "disk_gb": round(dir_size_gb(local_p), 3) if local_p.is_dir() else 0.0,
            "jevbench": jb,
        }
        # Save incrementally after every model so progress is never lost
        summary_json.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
        md_text = build_markdown_report(all_results, machine_info)
        report_md.write_text(md_text, encoding="utf-8")

    md_text = build_markdown_report(all_results, machine_info)
    report_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"Saved Markdown report: {report_md}")
    print(f"Saved JSON summary:    {summary_json}")


if __name__ == "__main__":
    main()
