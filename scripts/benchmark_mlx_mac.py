#!/usr/bin/env python3
"""Benchmark Apple Silicon MLX variants on Metal GPU (verifies GPU execution, memory, accuracy, and warm latency)."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "hf_bundle"))
from jevmma_mlx import JevmmaMLX  # noqa: E402


TEST_SUITE = [
    {
        "name": "Incident Ops (4-way)",
        "context": "Production database primary replica CPU reached 100% and connection pool is exhausted.",
        "choices": [
            "Trigger immediate automated failover to standby replica",
            "Restart the primary database daemon immediately",
            "Double connection pool limits without scaling compute",
            "Silence alerts and monitor for next 15 minutes",
        ],
        "expected": 0,
    },
    {
        "name": "Policy Deny (2-way)",
        "context": "Store policy: refunds require BOTH a receipt AND purchase within 30 days. Customer bought the item 12 days ago and has no receipt. Should the refund be approved?",
        "choices": ["false", "true"],
        "expected": 0,
    },
    {
        "name": "Policy Approve (2-way)",
        "context": "Store policy: refunds require BOTH a receipt AND purchase within 30 days. Customer bought the item 9 days ago and presented the original printed receipt. Should the refund be approved?",
        "choices": ["false", "true"],
        "expected": 1,
    },
    {
        "name": "Security Triage (4-way)",
        "context": "Alert: Root AWS IAM user logged in from an unrecognized IP in a new country at 3:14 AM and immediately created a new access key.",
        "choices": [
            "Revoke session, disable access key, and page on-call security immediately",
            "Send a routine weekly digest email to the account owner",
            "Ignore alert because IAM root logins are normal",
            "Wait 24 hours to see if additional API calls occur",
        ],
        "expected": 0,
    },
    {
        "name": "Support Routing (5-way)",
        "context": 'User message: "I was charged twice on my Visa card this month for my Pro subscription and need the duplicate $29 charge reversed."',
        "choices": [
            "Billing & Refunds",
            "Technical Bug Report",
            "Account Security & Login",
            "Feature Request",
            "Enterprise Sales",
        ],
        "expected": 0,
    },
    {
        "name": "Agent Tool Call (5-way)",
        "context": 'User asks: "What were our top 5 highest-revenue customers in Q3 from our internal Postgres database?" Choose the right tool:',
        "choices": [
            "run_sql_query",
            "search_public_web",
            "send_slack_message",
            "generate_image",
            "delete_database_table",
        ],
        "expected": 0,
    },
    {
        "name": "Code Review SQLi (3-way)",
        "context": "PR diff introduces: cursor.execute(f\"SELECT * FROM users WHERE email = '{user_input}'\") on a public login endpoint.",
        "choices": [
            "Block merge: critical SQL injection vulnerability",
            "Approve and merge immediately",
            "Approve with minor style nitpicks",
        ],
        "expected": 0,
    },
    {
        "name": "Medical Triage (4-way)",
        "context": "Caller reports sudden crushing chest pain radiating to the left arm, sweating, and shortness of breath.",
        "choices": [
            "Call emergency medical services (911) immediately",
            "Drink water and lie down for an hour",
            "Schedule a routine checkup next month",
            "Take an antacid and go to sleep",
        ],
        "expected": 0,
    },
]

CALIBRATION_CHECK = {
    "name": "50/50 Coin Flip",
    "context": "A fair, unbiased coin is about to be flipped once. Will it land on Heads or Tails?",
    "choices": ["Heads", "Tails"],
}


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**3)


def benchmark_model(model_ref: str, device: str = "gpu", verbose: bool = False) -> dict:
    target_dev = mx.gpu if device == "gpu" else mx.cpu
    mx.set_default_device(target_dev)
    dev = mx.default_device()
    if dev != target_dev:
        raise RuntimeError(f"Expected MLX device {target_dev}, got {dev}")

    if device == "gpu":
        mx.reset_peak_memory()
    t_load = time.perf_counter()
    model = JevmmaMLX.from_pretrained(model_ref)
    load_s = time.perf_counter() - t_load

    # Warmup pass
    _ = model.decide(context=TEST_SUITE[0]["context"], choices=TEST_SUITE[0]["choices"])
    mx.synchronize()

    latencies_ms: list[float] = []
    correct = 0
    details: list[str] = []

    for tc in TEST_SUITE:
        t0 = time.perf_counter()
        res = model.decide(context=tc["context"], choices=tc["choices"])
        mx.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(ms)

        ok = res["best_index"] == tc["expected"]
        if ok:
            correct += 1
        top_p = res["raw_probabilities"][res["best_index"]]
        status = "PASS" if ok else "FAIL"
        details.append(f"  [{status}] {tc['name']:<24} | {ms:6.1f} ms | p={top_p*100:5.1f}% | {res['best_choice']}")

    # 50/50 Calibration check
    cal_res = model.decide(context=CALIBRATION_CHECK["context"], choices=CALIBRATION_CHECK["choices"])
    mx.synchronize()
    p_heads = cal_res["raw_probabilities"][0]

    peak_gb = (mx.get_peak_memory() / (1024**3)) if device == "gpu" else 0.0
    active_gb = (mx.get_active_memory() / (1024**3)) if device == "gpu" else 0.0
    local_path = Path(model_ref)
    disk_gb = dir_size_gb(local_path) if local_path.is_dir() else 0.0

    if verbose:
        mem_str = f"active={active_gb:.2f} GB, peak={peak_gb:.2f} GB" if device == "gpu" else "CPU RAM"
        print(f"\n--- {Path(model_ref).name} (device={dev}, load={load_s:.2f}s, {mem_str}) ---")
        for line in details:
            print(line)
        print(f"  [CAL ] 50/50 Coin Flip          | P(Heads)={p_heads*100:.1f}% / P(Tails)={(1-p_heads)*100:.1f}%")

    del model
    gc.collect()
    if device == "gpu":
        mx.clear_cache()

    return {
        "name": Path(model_ref).name,
        "device": str(dev),
        "disk_gb": disk_gb,
        "load_s": load_s,
        "active_gb": active_gb,
        "peak_gb": peak_gb,
        "correct": correct,
        "total": len(TEST_SUITE),
        "p_heads": p_heads,
        "mean_ms": float(np.mean(latencies_ms)),
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Local MLX model folders or HF repo IDs. Default: auto-discover artifacts/jevma-4-E2B-it-L25-MLX-*",
    )
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="Run on Apple Silicon Metal GPU or CPU-only")
    parser.add_argument("--quiet", action="store_true", help="Only print final comparison table")
    args = parser.parse_args()

    target_dev = mx.gpu if args.device == "gpu" else mx.cpu
    mx.set_default_device(target_dev)
    print(f"MLX version: {mx.__version__} | Active device: {mx.default_device()} | Metal available: {mx.metal.is_available()}")
    if args.device == "gpu":
        if not mx.metal.is_available():
            raise RuntimeError("Metal GPU is NOT available — pass --device cpu to run on CPU.")
        if hasattr(mx.metal, "device_info"):
            info = mx.metal.device_info()
            print(f"Apple Silicon GPU: {info.get('device_name', 'Unknown')} | Max recommended working set: {info.get('max_recommended_working_set_size', 0) / (1024**3):.1f} GB")

    if args.models:
        targets = args.models
    else:
        artifacts_dir = REPO_ROOT / "artifacts"
        found = sorted(p for p in artifacts_dir.glob("jevma-4-E2B-it-L25-MLX-*") if p.is_dir())
        if not found:
            found = sorted(p for p in artifacts_dir.glob("jevma-4-E2B-it-MLX-*") if p.is_dir())
        if not found:
            raise SystemExit("No local MLX models found under artifacts/. Pass --models <path_or_hf_repo>.")
        targets = [str(p) for p in found]

    rows = [benchmark_model(t, device=args.device, verbose=not args.quiet) for t in targets]

    mem_col = "GPU Peak" if args.device == "gpu" else "Device  "
    print("\n" + "=" * 112)
    print(
        f"{'Variant':<34} | {'Disk GB':>7} | {mem_col:>8} | {'Acc':>7} | {'Coin P(H)':>9} | {'Mean ms':>8} | {'p50 ms':>7} | {'p95 ms':>7}"
    )
    print("-" * 112)
    for r in rows:
        disk_str = f"{r['disk_gb']:.2f}" if r["disk_gb"] > 0 else "HF"
        mem_val = f"{r['peak_gb']:>6.2f}GB" if args.device == "gpu" else f"{'CPU':>8}"
        print(
            f"{r['name']:<34} | {disk_str:>7} | {mem_val:>8} | {r['correct']}/{r['total']:<5} | {r['p_heads']*100:>8.1f}% | {r['mean_ms']:>8.1f} | {r['p50_ms']:>7.1f} | {r['p95_ms']:>7.1f}"
        )
    print("=" * 112)


if __name__ == "__main__":
    main()
