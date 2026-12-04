#!/usr/bin/env bash
set -euo pipefail

# Run on Apple Silicon Mac to pull p-hoep/jevma-4-E2B-it-L25-v2,
# convert to MLX (4-bit, 6-bit, 8-bit) with float32 EquivariantOptionHead,
# run a Metal smoke test, upload to Hugging Face, run official JevBench
# (easy, original, hard), and sync the measured results back to each HF model card.
#
# Usage:
#   ./scripts/publish_l25_v2_mlx_mac.sh            # exports, benchmarks & uploads 4-bit, 6-bit, 8-bit
#   ./scripts/publish_l25_v2_mlx_mac.sh 4 8        # only 4-bit and 8-bit

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${REPO_ROOT}/.venv-mlx/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: ${PYTHON_BIN} not found. Create .venv-mlx with Python 3.12 + mlx-lm first." >&2
  exit 1
fi

BITS=("$@")
if [[ ${#BITS[@]} -eq 0 ]]; then
  BITS=(4 6 8)
fi

VARIANTS=()
for b in "${BITS[@]}"; do
  VARIANTS+=("mlx_${b}bit")
done

echo "Using Python: ${PYTHON_BIN}"
echo "Source model: p-hoep/jevma-4-E2B-it-L25-v2"
echo "Target MLX bit-widths: ${BITS[*]}"
echo ""

cd "${REPO_ROOT}"
"${PYTHON_BIN}" scripts/export_mlx_mac.py \
  --source p-hoep/jevma-4-E2B-it-L25-v2 \
  --base-hf-repo p-hoep/jevma-4-E2B-it-L25-v2 \
  --out-root artifacts \
  --bits "${BITS[@]}" \
  --upload

echo ""
echo ">>> Running Official JevBench & syncing HF model cards for: ${VARIANTS[*]}"
"${PYTHON_BIN}" scripts/benchmark_and_sync_l25_v2_colab.py \
  --variants "${VARIANTS[@]}" \
  --jevbench-dir /tmp/jevbench \
  --reports-dir "${REPO_ROOT}/reports/jevbench_l25_v2_mlx" \
  --upload
