import * as ort from 'onnxruntime-web/webgpu';

// Hide ORT's routine "some nodes assigned to CPU" warnings (shape ops are intentionally on CPU).
ort.env.logLevel = 'error';

// ORT's WebGPU wasm (~27 MiB) exceeds Cloudflare Pages' 25 MiB file limit, so production builds load it from
// jsDelivr at the exact installed version (the files are stripped from dist/ in vite.config.ts).
if (!import.meta.env.DEV) ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;


export const MODEL_URL_KEY = 'jevma.modelUrl.v2';
export const DEFAULT_MODEL_URL: string = import.meta.env.VITE_MODEL_BASE_URL ?? (import.meta.env.DEV ? '/model' : '');
/** The model source the user picked in the playground settings, else the build default. */
export const currentModelUrl = () => localStorage.getItem(MODEL_URL_KEY) || DEFAULT_MODEL_URL;

export const TOKENIZER_REPO = 'p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4';
// Bump when the weights at the model URL are replaced (see DEPLOY.md); older caches are deleted on load.
const CACHE_NAME = 'jevma-model-v4';
const STALE_CACHES = ['jevma-model-v1', 'jevma-model-v2', 'jevma-model-v3'];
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

type Tokenizer = ((text: string) => Promise<{
  input_ids: { data: ArrayLike<number | bigint> };
  attention_mask: { data: ArrayLike<number | bigint> };
}>) & { encode(text: string, options?: { add_special_tokens?: boolean }): number[] };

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

/**
 * Port of `encode_with_option_spans` in src/jevmma/prompting.py (L25-v2 equivariant head): token ids plus the index
 * of each option's last token and of the decision token. Contexts are not truncated here (the playground's inputs are
 * short); the model accepts 2048+ tokens.
 */
export function encodeWithOptionSpans(
  tokenizer: Tokenizer,
  context: string,
  choices: string[],
  question?: string | null,
  keyStyle: KeyStyle = 'alpha',
  pauseIds: number[] = [],
): { ids: number[]; optEnds: number[]; decisionIdx: number } {
  const keys = KEY_STYLES[keyStyle];
  const ctx = (context || '').trim();
  let prefix = '<start_of_turn>user\nEvaluate the context and assign calibrated decision probabilities to each option.';
  if (ctx) prefix += '\n\nContext:\n';
  let mid = '';
  if (question && question.trim()) mid += `\n\nQuestion:\n${question.trim()}`;
  mid += '\n\nOptions:';
  const enc = (t: string) => tokenizer.encode(t, { add_special_tokens: false });

  const ids = [...tokenizer.encode(prefix, { add_special_tokens: true }), ...(ctx ? enc(ctx) : []), ...enc(mid)];
  const optEnds: number[] = [];
  choices.forEach((c, i) => {
    ids.push(...enc(`\n  [${keys[i]}] ${String(c).trim()}`));
    optEnds.push(ids.length - 1);
  });
  ids.push(...enc('\n\nDecision:<end_of_turn>\n<start_of_turn>model\n'), ...pauseIds);
  return { ids, optEnds, decisionIdx: ids.length - 1 };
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
  if ('caches' in self) for (const name of STALE_CACHES) await caches.delete(name).catch(() => {});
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
  /** L25-v2 graphs take option spans (opt_end_indices / opt_mask / decision_idx) and trailing pause tokens. */
  private equivariant = false;
  private pauseIds: number[] = [];
  backend: Backend | null = null;
  loadedFrom: string | null = null;
  // One model, many callers (playground tab, game tab): share a single in-flight load and run one inference at a time.
  private loading: { url: string; promise: Promise<void> } | null = null;
  private progressListener: (p: LoadProgress) => void = () => {};
  private queue: Promise<unknown> = Promise.resolve();

  get ready() {
    return !!this.session && !!this.tokenizer;
  }

  /** Load (or reuse) the model. A second caller for the same URL joins the in-flight load and takes over its progress. */
  load(baseUrl: string, onProgress: (p: LoadProgress) => void, preferGpu = true): Promise<void> {
    this.progressListener = onProgress;
    if (this.ready && this.loadedFrom === baseUrl) return Promise.resolve();
    if (this.loading?.url === baseUrl) return this.loading.promise;
    const promise = this.loadNow(baseUrl, (p) => this.progressListener(p), preferGpu).finally(() => {
      if (this.loading?.promise === promise) this.loading = null;
    });
    this.loading = { url: baseUrl, promise };
    return promise;
  }

  private async loadNow(baseUrl: string, onProgress: (p: LoadProgress) => void, preferGpu: boolean) {
    await this.queue.catch(() => {});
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
    this.equivariant = this.session.inputNames.includes('opt_end_indices');
    this.pauseIds = [];
    if (this.equivariant) {
      const cfg = await fetch(joinUrl(baseUrl, 'equivariant_head_config.json'))
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null);
      this.pauseIds = Array.isArray(cfg?.pause_token_ids) ? cfg.pause_token_ids.map(Number) : [];
    }
    this.loadedFrom = baseUrl;
    this.runs = 0;
    onProgress({ phase: 'session', loaded: 1, total: 1 });
  }

  /** Inferences are serialized: concurrent callers wait their turn instead of sharing the GPU. */
  decide(input: DecideInput): Promise<DecisionResult> {
    const next = this.queue.catch(() => {}).then(() => this.decideNow(input));
    this.queue = next;
    return next;
  }

  private async decideNow({ context, choices, question, keyStyle = 'alpha' }: DecideInput): Promise<DecisionResult> {
    if (!this.session || !this.tokenizer || !this.backend) throw new Error('Model not loaded');
    if (choices.length < 2 || choices.length > 10) {
      throw new Error(`Provide between 2 and 10 options (currently ${choices.length}).`);
    }
    let feeds: Record<string, ort.Tensor>;
    let ids: BigInt64Array;
    if (this.equivariant) {
      const span = encodeWithOptionSpans(this.tokenizer, context, choices, question, keyStyle, this.pauseIds);
      ids = BigInt64Array.from(span.ids, (x) => BigInt(x));
      const n = choices.length;
      feeds = {
        input_ids: new ort.Tensor('int64', ids, [1, ids.length]),
        attention_mask: new ort.Tensor('int64', new BigInt64Array(ids.length).fill(1n), [1, ids.length]),
        opt_end_indices: new ort.Tensor('int64', BigInt64Array.from(span.optEnds, (x) => BigInt(x)), [1, n]),
        opt_mask: new ort.Tensor('bool', new Uint8Array(n).fill(1), [1, n]),
        decision_idx: new ort.Tensor('int64', BigInt64Array.of(BigInt(span.decisionIdx)), [1]),
      };
    } else {
      const enc = await this.tokenizer(formatPrompt(context, choices, question, keyStyle));
      ids = BigInt64Array.from(Array.from(enc.input_ids.data, (x) => BigInt(x)));
      const mask = BigInt64Array.from(Array.from(enc.attention_mask.data, (x) => BigInt(x)));
      feeds = {
        input_ids: new ort.Tensor('int64', ids, [1, ids.length]),
        attention_mask: new ort.Tensor('int64', mask, [1, ids.length]),
      };
    }

    const t0 = performance.now();
    const out = await this.session.run(feeds);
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
