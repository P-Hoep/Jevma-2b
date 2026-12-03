# Official JevBench Report — Apple Silicon MLX (`L25` Full-Corpus Suite)

- **Generated:** 2026-12-02 22:43
- **Hardware:** Apple M2 (MLX 0.32.5, 11.8 GB max working set)
- **Benchmark:** Official `fstandhartinger/jevbench` (`easy` 48 tasks, `original` 72 tasks, `hard` 111 tasks — 231 tasks total)
- **Serving:** `serve.py --mlx` (Apple Silicon Metal GPU, native `/v1/systemone` endpoint)

## Summary Comparison Table

| Variant | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier | `original` p50 ms | `hard` p50 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`jevma-4-E2B-it-L25-MLX-4bit`** | 1.76 | 100.00% | 0.0423 | 80.56% | 0.0723 | 88.9% | 44.14% | 0.6905 | 301.7 ms | 1857.6 ms |
| **`jevma-4-E2B-it-L25-MLX-6bit`** | 2.53 | 100.00% | 0.0220 | 80.56% | 0.0596 | 83.3% | 41.44% | 0.7670 | 320.5 ms | 2777.5 ms |
| **`jevma-4-E2B-it-L25-MLX-8bit`** | 3.30 | 100.00% | 0.0224 | 80.56% | 0.0444 | 83.3% | 41.44% | 0.7861 | 453.1 ms | 2619.0 ms |
| **`jevma-4-E2B-it-L25-MLX-3bit`** | 1.38 | 97.92% | 0.1598 | 72.22% | 0.1888 | 77.8% | 36.04% | 0.6868 | 284.5 ms | 1904.5 ms |

## Per-Split Detailed Metrics

| Variant | Split | Accuracy | Brier (↓) | ECE (↓) | Paraphrase | p50 Latency | Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `jevma-4-E2B-it-L25-MLX-4bit` | `easy` | 100.00% | 0.0194 | 0.0423 | — | 236.1 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-4bit` | `original` | 80.56% | 0.2738 | 0.0723 | 88.9% | 301.7 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-4bit` | `hard` | 44.14% | 0.6905 | 0.1688 | — | 1857.6 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-6bit` | `easy` | 100.00% | 0.0095 | 0.0220 | — | 238.7 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-6bit` | `original` | 80.56% | 0.2503 | 0.0596 | 83.3% | 320.5 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-6bit` | `hard` | 41.44% | 0.7670 | 0.2250 | — | 2777.5 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-8bit` | `easy` | 100.00% | 0.0080 | 0.0224 | — | 305.2 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-8bit` | `original` | 80.56% | 0.2576 | 0.0444 | 83.3% | 453.1 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-8bit` | `hard` | 41.44% | 0.7861 | 0.2342 | — | 2619.0 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-3bit` | `easy` | 97.92% | 0.1036 | 0.1598 | — | 249.3 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-3bit` | `original` | 72.22% | 0.4456 | 0.1888 | 77.8% | 284.5 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-3bit` | `hard` | 36.04% | 0.6868 | 0.1333 | — | 1904.5 ms | 0 |
