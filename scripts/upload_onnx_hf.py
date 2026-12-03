#!/usr/bin/env python3
"""Upload the browser ONNX export (model.onnx + model.onnx.data) into an `onnx/` folder of a HF model repo.

The token is read from the HF_TOKEN environment variable (`export HF_TOKEN=hf_...`).

The web playground (web/) then loads the model from:
    https://huggingface.co/<repo-id>/resolve/main/<path-in-repo>

Usage:
    python scripts/upload_onnx_hf.py --dry-run
    python scripts/upload_onnx_hf.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

ONNX_FILES = ["model.onnx", "model.onnx.data"]


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n:.2f} GB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default="onnx_q4_webgpu", help="Local folder holding the ONNX export")
    parser.add_argument("--repo-id", default="p-hoep/jevma-4-E2B-it-L25", help="Target HF model repo")
    parser.add_argument("--path-in-repo", default="onnx", help="Folder inside the repo to upload into")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--commit-message", default="Add Q4 WebGPU ONNX export for in-browser inference")
    parser.add_argument("--dry-run", action="store_true", help="Validate everything but do not upload")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Run: export HF_TOKEN=hf_...")

    folder = Path(args.folder)
    missing = [f for f in ONNX_FILES if not (folder / f).is_file()]
    if missing:
        sys.exit(f"{folder} is missing required files: {missing}")

    api = HfApi(token=token)
    user = api.whoami()["name"]
    print(f"Authenticated as: {user}")

    info = api.model_info(args.repo_id, revision=args.revision)
    if info.private:
        print(
            "WARNING: repo is private. The browser playground cannot load private files without a token;\n"
            "         make the repo public for the deployed site to work."
        )

    dest = args.path_in_repo.strip("/")
    print(f"Uploading to {args.repo_id}@{args.revision} under {dest}/:")
    for f in ONNX_FILES:
        print(f"  {folder / f}  ({human((folder / f).stat().st_size)})  ->  {dest}/{f}")

    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return

    # HF has no real directories: uploading to path_in_repo="onnx" creates the onnx/ folder.
    # upload_folder pushes both files in a single commit; large files go through LFS/Xet automatically.
    commit = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(folder),
        path_in_repo=dest,
        allow_patterns=ONNX_FILES,
        revision=args.revision,
        commit_message=args.commit_message,
    )
    print(f"Done: {commit.commit_url}")

    base = f"https://huggingface.co/{args.repo_id}/resolve/{args.revision}/{dest}"
    print("\nModel base URL for the web playground:")
    print(f"  {base}")
    print("\nRedeploy with it as the default:")
    print(f"  cd web && VITE_MODEL_BASE_URL={base} npm run deploy")


if __name__ == "__main__":
    main()
