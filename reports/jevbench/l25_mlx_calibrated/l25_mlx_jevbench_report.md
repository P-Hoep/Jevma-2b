# Official JevBench Report — Apple Silicon MLX (`L25` Full-Corpus Suite)

- **Generated:** 2026-12-03 03:10
- **Hardware:** Apple M2 (MLX 0.32.5, 11.8 GB max working set)
- **Benchmark:** Official `fstandhartinger/jevbench` (`easy` 48 tasks, `original` 72 tasks, `hard` 111 tasks — 231 tasks total)
- **Serving:** `serve.py --mlx` (Apple Silicon Metal GPU, native `/v1/systemone` endpoint)

## Summary Comparison Table

| Variant | Disk GB | `easy` Acc | `easy` ECE | `original` Acc | `original` ECE | `original` Paraphrase | `hard` Acc | `hard` Brier | `original` p50 ms | `hard` p50 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`jevma-4-E2B-it-L25-MLX-4bit`** | 1.76 | 100.00% | 0.0376 | 80.56% | 0.1076 | 88.9% | 44.14% | 0.6972 | 280.7 ms | 1623.0 ms |

## Per-Split Detailed Metrics

| Variant | Split | Accuracy | Brier (↓) | ECE (↓) | Paraphrase | p50 Latency | Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `jevma-4-E2B-it-L25-MLX-4bit` | `easy` | 100.00% | 0.0171 | 0.0376 | — | 231.9 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-4bit` | `original` | 80.56% | 0.2748 | 0.1076 | 88.9% | 280.7 ms | 0 |
| `jevma-4-E2B-it-L25-MLX-4bit` | `hard` | 44.14% | 0.6972 | 0.1881 | — | 1623.0 ms | 0 |
