#!/usr/bin/env python3
"""Deploy the Space build (web/dist-space/, `npm --prefix web run build:space`) to the HF Static Space.

See web/DEPLOY.md for what to redeploy when. Old hashed assets on the Space are deleted on each upload.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

SPACE_README = """---
title: Jevma — In-Browser WebGPU Decision Model
emoji: ⚡
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - p-hoep/jevma-4-E2B-it-L25-ONNX-Q4
  - p-hoep/jevma-4-E2B-it-L25
  - p-hoep/jevma-4-E2B-it
short_description: Calibrated System 1 decisions in browser via WebGPU
---

# Jevma — In-Browser WebGPU Decision Playground

Runs [`p-hoep/jevma-4-E2B-it-L25-ONNX-Q4`](https://huggingface.co/p-hoep/jevma-4-E2B-it-L25-ONNX-Q4) (~1.8 GB, asymmetric 4-bit with `float32` activations and `float32` `DecisionHead`) **100% locally in your browser via WebGPU** (`onnxruntime-web`), with zero server GPU required.

- **Official JevBench (`L25-ONNX-Q4`, 231 tasks, 0 failures):** `easy` **100.00%** (`ECE 0.0413`) · `original` **79.17%** (`ECE 0.0463`, `86.1%` paraphrase) · `hard` **42.34%**
- **Source Code:** [P-Hoep/Jevmma-2b](https://github.com/P-Hoep/Jevmma-2b)
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--space-id", type=str, default="p-hoep/jevma-playground")
    parser.add_argument("--dist-dir", type=str, default="web/dist-space")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    dist_dir = repo_root / args.dist_dir
    if not (dist_dir / "index.html").is_file():
        raise FileNotFoundError(f"Built site not found at {dist_dir}/index.html. Run `npm --prefix web run build:space` first.")

    (dist_dir / "README.md").write_text(SPACE_README, encoding="utf-8")

    api = HfApi()
    api.create_repo(
        repo_id=args.space_id,
        repo_type="space",
        space_sdk="static",
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(dist_dir),
        repo_id=args.space_id,
        repo_type="space",
        commit_message="Deploy Jevma WebGPU playground (p-hoep/jevma-4-E2B-it-L25-ONNX-Q4)",
        # Drop stale hashed bundles and the template style.css; files being uploaded are kept.
        delete_patterns=["assets/*", "style.css", "favicon.svg"],
    )
    print(f"Published Space: https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()
