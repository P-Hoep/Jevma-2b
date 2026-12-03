#!/usr/bin/env bash
set -euo pipefail

# Run on Apple Silicon Mac to pull the latest full-corpus p-hoep/jevma-4-E2B-it-L25,
# convert to ultra-low-bit MLX variants (2-bit, mixed_2_6, and 3-bit),
# run a Metal smoke test on each, and upload to Hugging Face.
#
# Note: MLX natively supports 2, 3, 4, 6, and 8-bit quantization (1-bit is not supported by MLX).
#
# Usage:
#   ./scripts/publish_l25_mlx_ultra_lowbit_mac.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${REPO_ROOT}/.venv-mlx/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: ${PYTHON_BIN} not found. Create .venv-mlx with Python 3.12 + mlx-lm first." >&2
  exit 1
fi

cd "${REPO_ROOT}"

echo "=== [1/2] Exporting & publishing pure 2-bit and 3-bit MLX variants ==="
"${PYTHON_BIN}" scripts/export_mlx_mac.py \
  --source p-hoep/jevma-4-E2B-it-L25 \
  --base-hf-repo p-hoep/jevma-4-E2B-it-L25 \
  --out-root artifacts \
  --bits 2 3 \
  --upload

echo ""
echo "=== [2/2] Exporting & publishing mixed_2_6 (2-bit body + 6-bit sensitive layers) MLX variant ==="
"${PYTHON_BIN}" scripts/export_mlx_mac.py \
  --source p-hoep/jevma-4-E2B-it-L25 \
  --base-hf-repo p-hoep/jevma-4-E2B-it-L25 \
  --out-root artifacts \
  --bits 2 \
  --quant-predicate mixed_2_6 \
  --upload
