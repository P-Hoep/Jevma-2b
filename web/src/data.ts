// All figures below are taken from the published Hugging Face model cards
// (p-hoep/jevma-4-E2B-it and p-hoep/jevma-4-E2B-it-L25).

export const HF = 'https://huggingface.co';
export const hfRepo = (repo: string) => `${HF}/p-hoep/${repo}`;

export const LINKS = {
  hfL25: hfRepo('jevma-4-E2B-it-L25'),
  hfFlagship: hfRepo('jevma-4-E2B-it'),
  hfOnnx: `${hfRepo('jevma-4-E2B-it-L25')}/tree/main/onnx`,
  hfProfile: `${HF}/p-hoep`,
  github: 'https://github.com/P-Hoep/Jevmma-2b',
  jevbench: 'https://github.com/fstandhartinger/jevbench',
  dataset: `${HF}/datasets/SargeDev/jev-distill-corpus-v3`,
  baseModel: `${HF}/google/gemma-4-E2B-it`,
};

export const HEADLINE_STATS = [
  { value: '13.6×', label: 'faster p95 tail latency than autoregressive Gemma 4 E2B' },
  { value: '11.7×', label: 'higher top-1 accuracy than the base model (70% vs 6%)' },
  { value: '100%', label: 'strict schema validity across all 231 JevBench tasks' },
  { value: '52 ms', label: 'p50 decision latency for the L25 variant on an NVIDIA L4' },
];

export const SERIES = [
  { key: 'l35', name: 'L35 · flagship', short: 'L35', color: 'var(--series-1)' },
  { key: 'l25', name: 'L25 · this demo', short: 'L25', color: 'var(--series-2)' },
] as const;

export interface SplitRow {
  split: string;
  tasks: number;
  l35: { acc: number; brier: number; ece: number; para: number | null; p50: number };
  l25: { acc: number; brier: number; ece: number; para: number | null; p50: number };
}

export const JEVBENCH: SplitRow[] = [
  {
    split: 'Easy',
    tasks: 48,
    l35: { acc: 100, brier: 0.0534, ece: 0.1285, para: null, p50: 73.31 },
    l25: { acc: 100, brier: 0.0116, ece: 0.0421, para: null, p50: 52.23 },
  },
  {
    split: 'Original',
    tasks: 72,
    l35: { acc: 81.94, brier: 0.2788, ece: 0.0988, para: 77.8, p50: 72.98 },
    l25: { acc: 73.61, brier: 0.304, ece: 0.1265, para: 69.4, p50: 53.1 },
  },
  {
    split: 'Hard',
    tasks: 111,
    l35: { acc: 41.44, brier: 0.7299, ece: 0.1696, para: null, p50: 88.82 },
    l25: { acc: 36.94, brier: 0.7268, ece: 0.1883, para: null, p50: 62.27 },
  },
];

export const VS_BASE = [
  { metric: 'Top-1 accuracy', base: '6.00%', jevma: '70.00%', note: '11.7× higher' },
  { metric: 'Parseable output', base: '10.00%', jevma: '100.00%', note: 'native' },
  { metric: 'p50 latency', base: '80.69 ms', jevma: '68.85 ms', note: '' },
  { metric: 'p95 latency', base: '1,112.92 ms', jevma: '82.07 ms', note: '13.6× faster' },
  { metric: 'Throughput', base: '12.39 dec/s', jevma: '14.52 dec/s', note: '' },
];

export interface Variant {
  name: string;
  repo: string;
  format: string;
  size: string;
  p50: string;
  blurb: string;
  featured?: boolean;
}

export const VARIANTS: Variant[] = [
  { name: 'Jevma-4-E2B-it', repo: 'jevma-4-E2B-it', format: 'bf16 · 35 layers', size: '8.65 GB', p50: '68.9 ms', blurb: 'Flagship. Highest accuracy on CUDA.' },
  { name: 'Jevma L25 · Early-exit', repo: 'jevma-4-E2B-it-L25', format: 'ONNX Q4', size: '1.86 GB', p50: '52.2 ms', blurb: '25 of 35 layers, ~30% faster. Runs in the browser.', featured: true },
  { name: 'Jevma 4-bit', repo: 'jevma-4-E2B-it-4bit', format: 'NF4', size: '6.06 GB', p50: '113 ms', blurb: 'Lowest VRAM (6.46 GB peak) and best held-out KL.' },
  { name: 'Jevma 8-bit', repo: 'jevma-4-E2B-it-8bit', format: 'INT8', size: '6.91 GB', p50: '318 ms', blurb: 'Best JevBench calibration (ECE 0.071 on original).' },
  { name: 'Jevma MLX 4-bit', repo: 'jevma-4-E2B-it-MLX-4bit', format: 'MLX 4-bit', size: '2.46 GB', p50: '~306 ms', blurb: 'Native Metal inference on Apple Silicon.' },
  { name: 'Jevma MLX 8-bit', repo: 'jevma-4-E2B-it-MLX-8bit', format: 'MLX 8-bit', size: '4.61 GB', p50: '—', blurb: 'Higher-precision Metal inference on Apple Silicon.' },
];

export const PIPELINE = [
  { title: 'Prompt', detail: 'Context + options A–J in the canonical System-1 template' },
  { title: 'Pruned Gemma4TextModel decoder', detail: '35 layers (L25: 25) · hidden 1536 · QLoRA merged', dark: true },
  { title: 'DecisionHead · float32', detail: 'LayerNorm → Linear 1536→512 → GELU → Linear 512→10', accent: true },
  { title: 'Dynamic logit mask', detail: 'Calibrated softmax over exactly N options' },
];

export const TRAINING = [
  { step: 'Stage 1', title: 'Frozen-backbone head warm-up', meta: '4,000 steps · 1h 12m', result: 'val KL 0.300 · top-1 64.7%' },
  { step: 'Stage 2', title: 'QLoRA joint optimisation', meta: 'NF4, r=16, 5.36M params · 9h 15m', result: 'val KL 0.132 · top-1 75.0%' },
  { step: 'Prune', title: 'Text-only extraction', meta: '1,951 → 540 tensors', result: '0.000000 parity diff' },
  { step: 'L25', title: 'Early-exit truncation', meta: '25 layers + 100k-sample QLoRA recovery', result: '~30% faster, ECE 0.042 (easy)' },
];
