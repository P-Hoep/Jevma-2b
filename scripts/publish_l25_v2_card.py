#!/usr/bin/env python3
"""Upload the L25-v2 HF Model Card (README.md) and standalone SDK (jevmma.py) to p-hoep/jevma-4-E2B-it-L25-v2."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, default="p-hoep/jevma-4-E2B-it-L25-v2")
    args = parser.parse_args()

    api = HfApi()
    card_path = REPO_ROOT / "docs" / "MODEL_CARD_L25_V2.md"
    sdk_path = REPO_ROOT / "hf_bundle" / "jevmma.py"

    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        commit_message="Add L25-v2 model card with official JevBench results",
    )
    api.upload_file(
        path_or_fileobj=str(sdk_path),
        path_in_repo="jevmma.py",
        repo_id=args.repo_id,
        commit_message="Add standalone v2-compatible jevmma.py SDK",
    )
    print(f"Updated README.md and jevmma.py on https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
