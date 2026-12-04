#!/usr/bin/env python3
"""Run on Apple Silicon Mac: convert pruned p-hoep/jevma-4-E2B-it to MLX 4-bit / 8-bit & publish to HF."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def build_mlx_readme(variant_repo: str, parent_repo: str, bits: int, is_equivariant: bool = False) -> str:
    head_desc = (
        "the permutation-equivariant `EquivariantOptionHead` (`equivariant_head.safetensors`, 6 latent pause tokens, unlimited choices)"
        if is_equivariant
        else "the 2-layer MLP `DecisionHead` (`decision_head.safetensors`)"
    )
    return f"""---
language:
  - en
license: apache-2.0
base_model:
  - {parent_repo}
datasets:
  - SargeDev/jev-distill-corpus-v3
library_name: mlx
pipeline_tag: text-classification
tags:
  - mlx
  - apple-silicon
  - gemma4
  - gemma
  - text-only
  - pruned
  - decision-making
  - decision-model
  - probabilistic-reasoning
  - low-latency
  - jevbench
  - jev
  - {bits}-bit
---

# {variant_repo.split('/')[-1]} (Apple Silicon MLX {bits}-bit)

Native **Apple Silicon (M1/M2/M3/M4 Metal GPU)** `{bits}-bit` MLX quantized version of [`{parent_repo}`](https://huggingface.co/{parent_repo}), with unused vision/audio towers stripped and {head_desc} preserved in full `float32`.

## Quickstart on Mac (Apple Silicon)
```bash
pip install mlx mlx-lm huggingface_hub
```
```python
from jevmma_mlx import JevmmaMLX

model = JevmmaMLX.from_pretrained("{variant_repo}")
print(model.decide(
    context="Primary database replica CPU hit 100% and connection pool is exhausted.",
    choices=["Trigger automated failover", "Restart primary daemon", "Silence alerts"],
))
```
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="p-hoep/jevma-4-E2B-it", help="Local pruned bf16 dir or HF repo")
    parser.add_argument("--base-hf-repo", type=str, default="p-hoep/jevma-4-E2B-it")
    parser.add_argument("--out-root", type=str, default="artifacts")
    parser.add_argument("--bits", nargs="+", type=int, default=[4, 8], choices=[2, 3, 4, 6, 8])
    parser.add_argument(
        "--quant-predicate",
        type=str,
        default=None,
        choices=["mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"],
        help="Optional mlx_lm mixed quantization recipe (e.g., mixed_2_6).",
    )
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    base_name = args.base_hf_repo.split("/")[-1]
    src_path = Path(args.source)
    if not src_path.is_dir():
        print(f"Downloading latest {args.source} from Hugging Face Hub...")
        src_path = Path(snapshot_download(repo_id=args.source))

    # mlx_lm's gemma4_text.Model expects weight keys prefixed with 'model.'
    # whereas pruned HF Gemma4TextModel saves them without 'model.'. Stage prefixed weights cleanly.
    import mlx.core as mx

    staging_dir = Path(args.out_root) / "_mlx_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    for item in src_path.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, staging_dir / item.name)

    shard_files = sorted(p for p in src_path.glob("model*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No model*.safetensors found in {src_path}")
    print(f"Staging {len(shard_files)} weight shard(s) with 'model.' prefix for mlx_lm...")
    prefixed_weights = {}
    for shard in shard_files:
        for k, v in mx.load(str(shard)).items():
            new_k = k if k.startswith("model.") else f"model.{k}"
            prefixed_weights[new_k] = v
    mx.save_safetensors(str(staging_dir / "model.safetensors"), prefixed_weights)
    del prefixed_weights

    try:
        sys.path.insert(0, str(repo_root / "hf_bundle"))
        from jevmma_mlx import JevmmaMLX

        for bits in args.bits:
            suffix = f"MLX-{args.quant_predicate}" if args.quant_predicate else f"MLX-{bits}bit"
            out_dir = Path(args.out_root) / f"{base_name}-{suffix}"
            variant_repo = f"{args.base_hf_repo}-{suffix}"
            if out_dir.exists():
                shutil.rmtree(out_dir)

            print(f"\n[{suffix}] Converting {staging_dir} -> {out_dir}...")
            cmd = [
                sys.executable,
                "-m",
                "mlx_lm",
                "convert",
                "--hf-path",
                str(staging_dir),
                "--mlx-path",
                str(out_dir),
                "-q",
                "--q-bits",
                str(bits),
            ]
            if args.quant_predicate:
                cmd.extend(["--quant-predicate", args.quant_predicate])
            subprocess.run(cmd, check=True)

            # Copy unquantized float32 Head (v2 EquivariantOptionHead or v1 DecisionHead) + Mac MLX SDK + License + Model Card
            is_equiv = (src_path / "equivariant_head_config.json").is_file()
            head_files = (
                ("equivariant_head.safetensors", "equivariant_head_config.json")
                if is_equiv
                else ("decision_head.safetensors", "decision_head_config.json")
            )
            for fname in head_files:
                shutil.copy2(src_path / fname, out_dir / fname)
            shutil.copy2(repo_root / "hf_bundle" / "jevmma_mlx.py", out_dir / "jevmma_mlx.py")
            if (repo_root / "LICENSE").is_file():
                shutil.copy2(repo_root / "LICENSE", out_dir / "LICENSE")
            (out_dir / "README.md").write_text(
                build_mlx_readme(variant_repo, args.base_hf_repo, bits, is_equivariant=is_equiv), encoding="utf-8"
            )

            size_gb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / (1024**3)
            print(f"[MLX {bits}-bit] Exported to {out_dir} ({size_gb:.2f} GB)")

            # Quick local Apple Silicon Metal smoke test before uploading
            print(f"[MLX {bits}-bit] Running Metal smoke test...")
            m = JevmmaMLX.from_pretrained(str(out_dir))
            res = m.decide(
                context="Production database primary replica CPU reached 100% and connection pool is exhausted.",
                choices=[
                    "Trigger automated failover to standby replica",
                    "Restart primary daemon immediately",
                    "Silence alerts and wait 15 minutes",
                ],
            )
            print(f"[MLX {bits}-bit] Smoke test OK: best='{res['best_choice']}', probs={[round(p, 4) for p in res['raw_probabilities']]}, latency={res['latency_ms']} ms")
            del m

            if args.upload:
                api = HfApi()
                api.create_repo(repo_id=variant_repo, repo_type="model", private=args.private, exist_ok=True)
                api.upload_folder(
                    folder_path=str(out_dir),
                    repo_id=variant_repo,
                    repo_type="model",
                    commit_message=f"Upload Apple Silicon MLX {bits}-bit variant ({size_gb:.2f} GB)",
                )
                print(f"Published: https://huggingface.co/{variant_repo}")
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


if __name__ == "__main__":
    main()
