#!/usr/bin/env python3
"""Validate release folder and upload p-hoep/jevma-4-E2B-it to Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

REQUIRED_FILES = [
    "README.md",
    "config.json",
    "decision_head.safetensors",
    "decision_head_config.json",
    "jevmma.py",
    "handler.py",
    "LICENSE",
]


def validate_release_dir(folder: Path) -> None:
    missing = [f for f in REQUIRED_FILES if not (folder / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Release folder {folder} is missing required files: {missing}")

    has_weights = any(folder.glob("model*.safetensors"))
    if not has_weights:
        raise FileNotFoundError(f"No model*.safetensors backbone weights found in {folder}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, default="artifacts/jevma-4-E2B-it")
    parser.add_argument("--repo-id", type=str, default="p-hoep/jevma-4-E2B-it")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--commit-message", type=str, default="Upload Jevma-4-E2B-it single-pass decision model")
    args = parser.parse_args()

    folder = Path(args.folder)
    validate_release_dir(folder)

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    print(f"Uploading {folder} to https://huggingface.co/{args.repo_id} ...")
    api.upload_folder(
        folder_path=str(folder),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=args.commit_message,
    )
    print(f"Successfully published: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
