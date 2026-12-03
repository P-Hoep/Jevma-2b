import * as ort from 'onnxruntime-web/webgpu';

// Hide ORT's routine "some nodes assigned to CPU" warnings (shape ops are intentionally on CPU).
ort.env.logLevel = 'error';


export const TOKENIZER_REPO = 'p-hoep/jevma-4-E2B-it-L25';
const CACHE_NAME = 'jevma-model-v1';
const KEYS = 'ABCDEFGHIJ';

export type Backend = 'WebGPU' | 'WASM';

export interface LoadProgress {
  phase: 'tokenizer' | 'graph' | 'weights' | 'session';
  loaded: number;
  total: number;
  cached?: boolean;
}

export interface DecisionResult {
  probs: number[];
  logits: number[];
  latencyMs: number;
  tokens: number;
  backend: Backend;
  warm: boolean;
}

type Tokenizer = (text: string) => Promise<{
  input_ids: { data: ArrayLike<number | bigint> };
  attention_mask: { data: ArrayLike<number | bigint> };
}>;

export type KeyStyle = 'alpha' | 'numeric' | 'index';

export const KEY_STYLES: Record<KeyStyle, string[]> = {
  alpha: KEYS.split(''),
  numeric: Array.from({ length: 10 }, (_, i) => String(i + 1)),
  index: Array.from({ length: 10 }, (_, i) => String(i)),
};

/** Byte-for-byte port of `format_decision_prompt` in src/jevmma/prompting.py (v1). */
export function formatPrompt(context: string, choices: string[], question?: string | null, keyStyle: KeyStyle = 'alpha'): string {
  const keys = KEY_STYLES[keyStyle];
  const lines = ['Evaluate the context and assign calibrated decision probabilities to each option.'];
  const ctx = (context || '').trim();
  if (ctx) lines.push(`\nContext:\n${ctx}`);
  if (question && question.trim()) lines.push(`\nQuestion:\n${question.trim()}`);
  lines.push('\nOptions:');
  choices.forEach((c, i) => lines.push(`  [${keys[i]}] ${String(c).trim()}`));
  lines.push('\nDecision:');
  return `<start_of_turn>user\n${lines.join('\n')}<end_of_turn>\n<start_of_turn>model\n`;
}

export interface DecideInput {
  context: string;
  choices: string[];
  question?: string | null;
  keyStyle?: KeyStyle;
}

/** Noul question text, mirroring serve.py: criteria descriptions are appended to the question. */
export function noulQuestion(question: string, criteria?: { false?: string; true?: string }): string {
  const f = criteria?.false?.trim() ?? '';
  const t = criteria?.true?.trim() ?? '';
  return f || t ? `${question}\nfalse: ${f}\ntrue: ${t}`.trim() : question;
}

export function softmax(arr: number[]): number[] {
  const m = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export function entropyBits(p: number[]): number {
  return -p.reduce((acc, v) => (v > 0 ? acc + v * Math.log2(v) : acc), 0);
}

export const hasWebGPU = () => typeof navigator !== 'undefined' && 'gpu' in navigator;

function joinUrl(base: string, file: string) {
  return base.replace(/\/+$/, '') + '/' + file;
}

/** Fetch a file into memory with progress, using Cache Storage so repeat visits skip the download. */
async function fetchBytes(
  url: string,
  onProgress: (loaded: number, total: number, cached: boolean) => void,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  const cache = 'caches' in self ? await caches.open(CACHE_NAME).catch(() => null) : null;
  let res = cache ? await cache.match(url) : undefined;
  const cached = !!res;
  if (!res) {
    res = await fetch(url, { signal });
    if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  }
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onProgress(buf.length, buf.length, cached);
    return buf;
  }

  const reader = res.body.getReader();
  // Preallocate when size is known: avoids holding 2x the 1.8 GB weights in chunks + final copy.
  let out = total ? new Uint8Array(total) : new Uint8Array(0);
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (total && loaded + value.length <= total) out.set(value, loaded);
    else chunks.push(value);
    loaded += value.length;
    onProgress(loaded, total || loaded, cached);
  }
  if (chunks.length || !total) {
    const merged = new Uint8Array(loaded);
    let off = 0;
    if (total) {
      merged.set(out.subarray(0, Math.min(total, loaded)), 0);
      off = Math.min(total, loaded);
    }
    for (const c of chunks) {
      merged.set(c, off);
      off += c.length;
    }
    out = merged;
  }

  if (cache && !cached) {
    // Best effort: storage quota may be too small for the weights.
    cache
      .put(url, new Response(out, { headers: { 'content-length': String(out.length) } }))
      .catch((e) => console.warn('Model cache write skipped:', e));
  }
  return out;
}

export async function clearModelCache() {
  if ('caches' in self) await caches.delete(CACHE_NAME);
}

export class DecisionEngine {
  private session: ort.InferenceSession | null = null;
  private tokenizer: Tokenizer | null = null;
  private runs = 0;
  backend: Backend | null = null;
  loadedFrom: string | null = null;

  get ready() {
    return !!this.session && !!this.tokenizer;
  }

  async load(baseUrl: string, onProgress: (p: LoadProgress) => void, preferGpu = true) {
    if (this.ready && this.loadedFrom === baseUrl) return;
    await this.dispose();

    onProgress({ phase: 'tokenizer', loaded: 0, total: 1 });
    const { AutoTokenizer } = await import('@huggingface/transformers');
    this.tokenizer = (await AutoTokenizer.from_pretrained(TOKENIZER_REPO)) as unknown as Tokenizer;
    onProgress({ phase: 'tokenizer', loaded: 1, total: 1 });

    const graph = await fetchBytes(joinUrl(baseUrl, 'model.onnx'), (l, t, c) =>
      onProgress({ phase: 'graph', loaded: l, total: t, cached: c }),
    );
    const weights = await fetchBytes(joinUrl(baseUrl, 'model.onnx.data'), (l, t, c) =>
      onProgress({ phase: 'weights', loaded: l, total: t, cached: c }),
    );

    onProgress({ phase: 'session', loaded: 0, total: 1 });
    const externalData = [{ path: 'model.onnx.data', data: weights }];
    if (preferGpu && hasWebGPU()) {
      try {
        this.session = await ort.InferenceSession.create(graph, {
          executionProviders: ['webgpu'],
          externalData,
          logSeverityLevel: 3,
        });
        this.backend = 'WebGPU';
      } catch (err) {
        console.warn('WebGPU session init failed, falling back to WASM:', err);
      }
    }
    if (!this.session) {
      this.session = await ort.InferenceSession.create(graph, {
        executionProviders: ['wasm'],
        externalData,
        logSeverityLevel: 3,
      });
      this.backend = 'WASM';
    }
    this.loadedFrom = baseUrl;
    this.runs = 0;
    onProgress({ phase: 'session', loaded: 1, total: 1 });
  }

  async decide({ context, choices, question, keyStyle = 'alpha' }: DecideInput): Promise<DecisionResult> {
    if (!this.session || !this.tokenizer || !this.backend) throw new Error('Model not loaded');
    if (choices.length < 2 || choices.length > 10) {
      throw new Error(`Provide between 2 and 10 options (currently ${choices.length}).`);
    }
    const enc = await this.tokenizer(formatPrompt(context, choices, question, keyStyle));
    const ids = BigInt64Array.from(Array.from(enc.input_ids.data, (x) => BigInt(x)));
    const mask = BigInt64Array.from(Array.from(enc.attention_mask.data, (x) => BigInt(x)));
    const shape = [1, ids.length];

    const t0 = performance.now();
    const out = await this.session.run({
      input_ids: new ort.Tensor('int64', ids, shape),
      attention_mask: new ort.Tensor('int64', mask, shape),
    });
    const latencyMs = performance.now() - t0;
    this.runs += 1;

    const logits = Array.from(out.logits.data as Float32Array).slice(0, choices.length);
    return {
      probs: softmax(logits),
      logits,
      latencyMs,
      tokens: ids.length,
      backend: this.backend,
      warm: this.runs > 1,
    };
  }

  async dispose() {
    await this.session?.release().catch(() => {});
    this.session = null;
    this.backend = null;
    this.loadedFrom = null;
  }
}

/** Shared singleton: the playground and the dev eval harness use the same loaded session. */
export const engine = new DecisionEngine();
