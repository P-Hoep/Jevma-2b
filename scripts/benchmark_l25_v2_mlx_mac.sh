#!/usr/bin/env bash
set -euo pipefail

# Run official JevBench (easy, original, hard) with 5-request warmup on all local
# Apple Silicon MLX L25-v2 variants (4-bit, 6-bit, 8-bit) without re-exporting,
# then sync the unified L25-v2 family table across all Hugging Face repos.
#
# Usage:
#   ./scripts/benchmark_l25_v2_mlx_mac.sh            # benchmarks 4, 6, 8-bit & syncs all HF cards
#   ./scripts/benchmark_l25_v2_mlx_mac.sh 4 8        # benchmarks only 4-bit and 8-bit

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${REPO_ROOT}/.venv-mlx/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: ${PYTHON_BIN} not found." >&2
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

cd "${REPO_ROOT}"
echo ">>> Benchmarking Apple Silicon MLX variants (warmup=5): ${VARIANTS[*]}"
"${PYTHON_BIN}" scripts/benchmark_and_sync_l25_v2_colab.py \
  --variants "${VARIANTS[@]}" \
  --jevbench-dir /tmp/jevbench \
  --reports-dir "${REPO_ROOT}/reports/jevbench_l25_v2_mlx" \
  --warmup 5

echo ""
echo ">>> Syncing unified L25-v2 family table (RTX 5090 + Apple Silicon MLX + ONNX-Q4) to all HF repos..."
"${PYTHON_BIN}" scripts/sync_l25_v2_all_hf_readmes.py --upload
