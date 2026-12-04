// All figures below are taken from the published Hugging Face model cards
// (p-hoep/jevma-4-E2B-it and p-hoep/jevma-4-E2B-it-L25).

export const HF = 'https://huggingface.co';
export const hfRepo = (repo: string) => `${HF}/p-hoep/${repo}`;

export const LINKS = {
  hfL25: hfRepo('jevma-4-E2B-it-L25'),
  hfFlagship: hfRepo('jevma-4-E2B-it'),
  hfOnnx: hfRepo('jevma-4-E2B-it-L25-v2-ONNX-Q4'),
  hfProfile: `${HF}/p-hoep`,
  github: 'https://github.com/P-Hoep/Jevmma-2b',
  jevbench: 'https://github.com/fstandhartinger/jevbench',
  dataset: `${HF}/datasets/SargeDev/jev-distill-corpus-v3`,
  baseModel: `${HF}/google/gemma-4-E2B-it`,
};

export const HEADLINE_STATS = [
  { value: '13.6×', label: 'faster p95 tail latency than autoregressive Gemma 4 E2B' },
  { value: '100%', label: 'accuracy & strict schema validity on JevBench Easy (0.041 ECE in browser ONNX)' },
  { value: '0.046', label: 'Expected Calibration Error on JevBench Original (ONNX Q4 WebGPU)' },
  { value: '18 ms', label: 'p50 decision latency for full-corpus L25 on an RTX 5090' },
];

export const SERIES = [
  { key: 'l35', name: 'L35 · 35-layer bf16', short: 'L35', color: 'var(--series-1)' },
  { key: 'l25', name: 'L25 ONNX Q4 · this demo', short: 'L25 Q4', color: 'var(--series-2)' },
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
    l25: { acc: 100, brier: 0.0162, ece: 0.0413, para: null, p50: 201.9 },
  },
  {
    split: 'Original',
    tasks: 72,
    l35: { acc: 81.94, brier: 0.2788, ece: 0.0988, para: 77.8, p50: 72.98 },
    l25: { acc: 79.17, brier: 0.2704, ece: 0.0463, para: 86.1, p50: 209.0 },
  },
  {
    split: 'Hard',
    tasks: 111,
    l35: { acc: 41.44, brier: 0.7299, ece: 0.1696, para: null, p50: 88.82 },
    l25: { acc: 42.34, brier: 0.7108, ece: 0.1846, para: null, p50: 627.1 },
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
  { name: 'Jevma L25-v2 · WebGPU ONNX', repo: 'jevma-4-E2B-it-L25-v2-ONNX-Q4', format: 'ONNX Q4 · FP32 act', size: '2.14 GB', p50: '—', blurb: 'L25-v2 with equivariant option head + pause tokens, asymmetric 4-bit. Runs in browser (80.6% orig, 48.6% hard, 0.056 ECE).', featured: true },
  { name: 'Jevma L25 · Full-Corpus', repo: 'jevma-4-E2B-it-L25', format: 'bf16 · 25 layers', size: '6.19 GB', p50: '18.1 ms', blurb: 'RTX 5090 speed champion (80.6% orig, 44.1% hard, 0.043 ECE).' },
  { name: 'Jevma L25 · MLX 4-bit', repo: 'jevma-4-E2B-it-L25-MLX-4bit', format: 'MLX 4-bit', size: '1.76 GB', p50: '302 ms', blurb: 'Apple Silicon Metal winner (80.6% orig, 88.9% para, 44.1% hard).' },
  { name: 'Jevma L25 · MLX 8-bit', repo: 'jevma-4-E2B-it-L25-MLX-8bit', format: 'MLX 8-bit', size: '3.30 GB', p50: '453 ms', blurb: 'Max calibration on Apple Silicon (ECE 0.044 on original).' },
  { name: 'Jevma-4-E2B-it (35L)', repo: 'jevma-4-E2B-it', format: 'bf16 · 35 layers', size: '8.65 GB', p50: '68.9 ms', blurb: 'Original 35-layer pruned text-only flagship (81.9% original).' },
  { name: 'Jevma L25 · CUDA 4-bit', repo: 'jevma-4-E2B-it-L25-4bit', format: 'NF4', size: '~4.5 GB', p50: '—', blurb: 'Low-VRAM CUDA bitsandbytes quant with float32 DecisionHead.' },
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
