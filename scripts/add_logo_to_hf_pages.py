#!/usr/bin/env python3
"""Upload docs/assets/jevma_logo.png and embed it at the top of README.md on all Jevma Hugging Face repos."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
LOGO_PATH = REPO_ROOT / "docs" / "assets" / "jevma_logo.png"

LOGO_BLOCK = (
    '<p align="center">\n'
    '  <img src="./jevma_logo.png" alt="Jevma Logo" width="320" />\n'
    '</p>\n\n'
)

REPOS = [
    "p-hoep/jevma-4-E2B-it",
    "p-hoep/jevma-4-E2B-it-8bit",
    "p-hoep/jevma-4-E2B-it-4bit",
    "p-hoep/jevma-4-E2B-it-MLX-4bit",
    "p-hoep/jevma-4-E2B-it-MLX-8bit",
    "p-hoep/jevma-4-E2B-it-L25",
    "p-hoep/jevma-4-E2B-it-L25-8bit",
    "p-hoep/jevma-4-E2B-it-L25-4bit",
    "p-hoep/jevma-4-E2B-it-L25-ONNX-Q4",
    "p-hoep/jevma-4-E2B-it-L25-MLX-8bit",
    "p-hoep/jevma-4-E2B-it-L25-MLX-6bit",
    "p-hoep/jevma-4-E2B-it-L25-MLX-4bit",
    "p-hoep/jevma-4-E2B-it-L25-MLX-3bit",
    "p-hoep/jevma-4-E2B-it-L25-MLX-mixed_2_6",
    "p-hoep/jevma-4-E2B-it-L25-MLX-2bit",
]


def insert_logo(readme: str) -> str:
    if "jevma_logo.png" in readme:
        return readme
    if readme.startswith("---"):
        # Find the closing YAML frontmatter delimiter
        end_idx = readme.find("\n---", 3)
        if end_idx != -1:
            after_yaml = end_idx + len("\n---")
            rest = readme[after_yaml:].lstrip("\r\n")
            return readme[:after_yaml] + "\n\n" + LOGO_BLOCK + rest
    return LOGO_BLOCK + readme


def main() -> None:
    if not LOGO_PATH.is_file():
        raise FileNotFoundError(f"Logo not found at {LOGO_PATH}")

    api = HfApi()
    logo_bytes = LOGO_PATH.read_bytes()

    for repo_id in REPOS:
        try:
            readme_file = hf_hub_download(repo_id=repo_id, filename="README.md", force_download=True)
            current = Path(readme_file).read_text(encoding="utf-8")
        except Exception as exc:
            print(f"[SKIP] {repo_id}: could not fetch README.md ({exc})")
            continue

        updated = insert_logo(current)
        ops = [
            CommitOperationAdd(path_in_repo="jevma_logo.png", path_or_fileobj=logo_bytes),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=updated.encode("utf-8")),
        ]
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=ops,
            commit_message="Add Jevma logo to Model Card",
        )
        print(f"[OK] https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
