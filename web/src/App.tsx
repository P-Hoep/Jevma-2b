import Playground from './components/Playground';
import GroupedBars from './components/GroupedBars';
import { HEADLINE_STATS, JEVBENCH, LINKS, PIPELINE, SERIES, TRAINING, VARIANTS, VS_BASE, hfRepo } from './data';

// Real output of the in-browser 4-bit L25 build for the "Incident Ops" preset
// (WebGPU, Chrome on Apple Silicon, measured 2026-12-02). Re-measure if the ONNX export changes.
const HERO_EXAMPLE = {
  context: 'Production database primary replica CPU reached 100% and connection pool is exhausted.',
  rows: [
    { label: 'Trigger immediate automated failover to standby replica', p: 0.375 },
    { label: 'Restart the primary database daemon immediately', p: 0.229 },
    { label: 'Double connection pool limits without scaling compute', p: 0.237 },
    { label: 'Silence alerts and monitor for next 15 minutes', p: 0.159 },
  ],
};

function HfLogo({ size = 18 }: { size?: number }) {
  return <img src="/hf-logo.svg" alt="" width={size} height={Math.round(size * 0.93)} className="hf-logo" />;
}

function GitHubLogo({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" aria-hidden>
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}

const ext = { target: '_blank', rel: 'noopener noreferrer' } as const;

export default function App() {
  const heroTop = Math.max(...HERO_EXAMPLE.rows.map((r) => r.p));
  return (
    <>
      <header className="nav">
        <div className="container nav-inner">
          <a href="#top" className="brand">
            <span className="logo">
              <span />
            </span>
            Jevma
          </a>
          <nav className="nav-links">
            <a href="#demo">Demo</a>
            <a href="#benchmarks">Benchmarks</a>
            <a href="#models">Models</a>
            <a href="#architecture">Architecture</a>
          </nav>
          <div className="nav-cta">
            <a className="btn btn-ghost sm" href={LINKS.github} {...ext}>
              <GitHubLogo /> GitHub
            </a>
            <a className="btn btn-hf sm" href={LINKS.hfL25} {...ext}>
              <HfLogo /> Hugging Face
            </a>
          </div>
        </div>
      </header>

      <main id="top">
        {/* ---------- Hero ---------- */}
        <section className="hero">
          <div className="container hero-grid">
            <div>
              <a className="tag" href={LINKS.baseModel} {...ext}>
                <span className="tag-dot" />
                Open weights · Apache 2.0 · Built on Gemma 4 E2B
              </a>
              <h1>Calibrated decisions in a single forward pass.</h1>
              <p className="lede">
                Jevma turns Google's Gemma 4 E2B into a System-1 decision model. Give it a context and 2–10 options; get back a
                calibrated probability for each, in one pass, with 100% valid output.
              </p>
              <div className="hero-cta">
                <a className="btn btn-primary lg" href="#demo">
                  Try the live demo <span aria-hidden>→</span>
                </a>
                <a className="btn btn-ghost lg" href={LINKS.hfL25} {...ext}>
                  <HfLogo size={20} /> View on Hugging Face
                </a>
              </div>
            </div>

            <div className="hero-card" aria-label="Example model output">
              <div className="hero-card-head">
                <span className="mono">jevma-4-E2B-it-L25</span>
                <span className="status ok sm">
                  <span className="dot" />
                  WebGPU
                </span>
              </div>
              <p className="hero-card-ctx">{HERO_EXAMPLE.context}</p>
              <div className="dist">
                {HERO_EXAMPLE.rows.map((r) => (
                  <div className={`dist-row ${r.p === heroTop ? 'top' : ''}`} key={r.label}>
                    <div className="dist-label">
                      <span className="dist-name">{r.label}</span>
                      <span className="mono">{(r.p * 100).toFixed(1)}%</span>
                    </div>
                    <div className="track">
                      <div className="fill" style={{ ['--w' as string]: `${Math.max(r.p * 100, 0.8)}%` }} />
                    </div>
                  </div>
                ))}
              </div>
              <div className="hero-card-foot">Actual output of the 4-bit browser build · 1 forward pass · 4 options</div>
            </div>
          </div>

          <div className="container">
            <div className="stats">
              {HEADLINE_STATS.map((s) => (
                <div className="stat" key={s.value}>
                  <div className="stat-value">{s.value}</div>
                  <div className="stat-label">{s.label}</div>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* ---------- Demo ---------- */}
        <section className="section alt" id="demo">
          <div className="container">
            <div className="section-head">
              <div>
                <div className="kicker">Live demo</div>
                <h2>Runs entirely in your browser</h2>
              </div>
              <p>
                The L25 variant, exported to 4-bit ONNX (1.86 GB), executes on your GPU via WebGPU. No server, no API key:
                nothing leaves your machine. Weights stream from{' '}
                <a href={LINKS.hfOnnx} {...ext}>
                  Hugging Face
                </a>{' '}
                and are cached after the first load. It supports the three JevBench task types: <strong>choice</strong> (2–10
                options), <strong>noul</strong> (P(true) for a yes/no statement) and <strong>score</strong> (an ordinal rating).
              </p>
            </div>
            <Playground />
            <p className="footnote">
              Needs a WebGPU browser (Chrome, Edge, Safari 26+) and ~2 GB free memory; falls back to CPU (WASM) without it.
              The browser build is 4-bit quantized: its distributions are noticeably flatter and its accuracy is lower than the
              full-precision models benchmarked below, so treat it as a demo of the runtime, not of the benchmark scores. Its latency depends on your GPU and is not comparable to the L4 numbers.
            </p>
          </div>
        </section>

        {/* ---------- Benchmarks ---------- */}
        <section className="section" id="benchmarks">
          <div className="container">
            <div className="section-head">
              <div>
                <div className="kicker">Benchmarks</div>
                <h2>Measured on JevBench</h2>
              </div>
              <p>
                Official public suite (
                <a href={LINKS.jevbench} {...ext}>
                  fstandhartinger/jevbench
                </a>
                ): 231 tasks across easy, original and hard splits, typesafe <code>/v1/systemone</code> adapter on a Colab L4.
                0 failures and 100% strict schema validity across all trials.
              </p>
            </div>

            <div className="charts">
              <GroupedBars
                title="Accuracy by split"
                subtitle="Top-1, % · higher is better"
                series={SERIES}
                groups={JEVBENCH.map((r) => ({ label: r.split, sub: `${r.tasks}`, values: { l35: r.l35.acc, l25: r.l25.acc } }))}
                max={100}
                ticks={[0, 25, 50, 75, 100]}
                format={(v) => (v === 100 ? '100' : v.toFixed(1))}
              />
              <GroupedBars
                title="Median latency by split"
                subtitle="p50, ms on NVIDIA L4 · lower is better"
                series={SERIES}
                groups={JEVBENCH.map((r) => ({ label: r.split, sub: `${r.tasks}`, values: { l35: r.l35.p50, l25: r.l25.p50 } }))}
                max={100}
                ticks={[0, 25, 50, 75, 100]}
                format={(v) => v.toFixed(1)}
              />
            </div>

            <div className="table-card">
              <table>
                <thead>
                  <tr>
                    <th>Variant / split</th>
                    <th>Tasks</th>
                    <th>Accuracy</th>
                    <th>Brier ↓</th>
                    <th>ECE ↓</th>
                    <th>Paraphrase</th>
                    <th>p50 latency</th>
                  </tr>
                </thead>
                <tbody>
                  {JEVBENCH.flatMap((r) =>
                    (['l35', 'l25'] as const).map((k) => {
                      const m = r[k];
                      return (
                        <tr key={r.split + k} className={k === 'l25' ? 'hl' : ''}>
                          <td>
                            <span className="swatch" style={{ background: k === 'l35' ? 'var(--series-1)' : 'var(--series-2)' }} />
                            {k === 'l35' ? 'L35' : 'L25'} · {r.split}
                          </td>
                          <td className="mono">{r.tasks}</td>
                          <td className="mono">{m.acc.toFixed(2)}%</td>
                          <td className="mono">{m.brier.toFixed(4)}</td>
                          <td className="mono">{m.ece.toFixed(4)}</td>
                          <td className="mono">{m.para == null ? '—' : `${m.para.toFixed(1)}%`}</td>
                          <td className="mono">{m.p50.toFixed(2)} ms</td>
                        </tr>
                      );
                    }),
                  )}
                </tbody>
              </table>
            </div>

            <div className="vs">
              <div className="vs-head">
                <h3>vs. autoregressive Gemma 4 E2B</h3>
                <p className="muted small">50 held-out samples, Colab L4. Base model prompted to answer; Jevma reads its decision head.</p>
              </div>
              <div className="table-card">
                <table>
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>google/gemma-4-E2B-it</th>
                      <th>p-hoep/jevma-4-E2B-it</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {VS_BASE.map((r) => (
                      <tr key={r.metric}>
                        <td>{r.metric}</td>
                        <td className="mono muted">{r.base}</td>
                        <td className="mono strong">{r.jevma}</td>
                        <td>{r.note && <span className="chip">{r.note}</span>}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>

        {/* ---------- Models ---------- */}
        <section className="section alt" id="models">
          <div className="container">
            <div className="section-head">
              <div>
                <div className="kicker">Model family</div>
                <h2>One model, every runtime</h2>
              </div>
              <p>
                Every variant shares the pruned <code>Gemma4TextModel</code> backbone and keeps the DecisionHead in full float32
                to preserve calibration. All published on{' '}
                <a href={LINKS.hfProfile} {...ext}>
                  Hugging Face
                </a>
                .
              </p>
            </div>
            <div className="variants">
              {VARIANTS.map((v) => (
                <a key={v.repo} className={`variant ${v.featured ? 'featured' : ''}`} href={hfRepo(v.repo)} {...ext}>
                  <div className="variant-head">
                    <div>
                      <div className="variant-name">{v.name}</div>
                      <div className="variant-repo mono">p-hoep/{v.repo}</div>
                    </div>
                    {v.featured && <span className="chip blue">In this demo</span>}
                  </div>
                  <dl className="variant-specs">
                    <div>
                      <dt>Format</dt>
                      <dd>{v.format}</dd>
                    </div>
                    <div>
                      <dt>Size</dt>
                      <dd>{v.size}</dd>
                    </div>
                    <div>
                      <dt>p50</dt>
                      <dd>{v.p50}</dd>
                    </div>
                  </dl>
                  <p className="variant-blurb">{v.blurb}</p>
                  <span className="variant-link">
                    <HfLogo size={16} /> View on Hugging Face <span aria-hidden>→</span>
                  </span>
                </a>
              ))}
            </div>
            <p className="footnote">p50 latencies: NVIDIA L4 for CUDA variants, Apple Silicon for MLX. Quantized CUDA variants trade speed for memory.</p>
          </div>
        </section>

        {/* ---------- Architecture ---------- */}
        <section className="section" id="architecture">
          <div className="container arch">
            <div>
              <div className="kicker">How it works</div>
              <h2>A decision head, not a decoder loop</h2>
              <p className="lede sm">
                Vision, audio and <code>lm_head</code> towers are pruned (1,951 → 540 tensors). The final hidden state feeds a
                float32 MLP with dynamic logit masking, so every call returns exactly one valid distribution over 2–10 options:
                no sampling, no parsing, no retries.
              </p>
              <ol className="timeline">
                {TRAINING.map((t) => (
                  <li key={t.step}>
                    <span className="timeline-step">{t.step}</span>
                    <div>
                      <div className="timeline-title">{t.title}</div>
                      <div className="timeline-meta">{t.meta}</div>
                      <div className="timeline-result mono">{t.result}</div>
                    </div>
                  </li>
                ))}
              </ol>
              <p className="footnote">
                Trained on{' '}
                <a href={LINKS.dataset} {...ext}>
                  SargeDev/jev-distill-corpus-v3
                </a>{' '}
                (150k-sample slice, hash-split by context) on a single NVIDIA L4.
              </p>
            </div>
            <div className="pipeline">
              {PIPELINE.map((s, i) => (
                <div key={s.title} className="pipeline-step-wrap">
                  <div className={`pipeline-step ${s.dark ? 'dark' : ''} ${s.accent ? 'accent' : ''}`}>
                    <div className="pipeline-title">{s.title}</div>
                    <div className="pipeline-detail mono">{s.detail}</div>
                  </div>
                  {i < PIPELINE.length - 1 && <div className="pipeline-arrow" aria-hidden />}
                </div>
              ))}
              <pre className="code">
                <code>
                  <span className="c">{'# jevmma.py ships in the Hugging Face repo'}</span>
                  {'\n'}
                  <span className="k">from</span> jevmma <span className="k">import</span> Jevmma{'\n\n'}
                  model = Jevmma.from_pretrained(<span className="s">"p-hoep/jevma-4-E2B-it-L25"</span>){'\n'}
                  model.decide(context=<span className="s">"…"</span>, choices=[<span className="s">"A"</span>,{' '}
                  <span className="s">"B"</span>, <span className="s">"C"</span>])
                </code>
              </pre>
            </div>
          </div>
        </section>
      </main>

      <footer className="footer">
        <div className="container footer-inner">
          <div>
            <a href="#top" className="brand sm">
              <span className="logo">
                <span />
              </span>
              Jevma
            </a>
            <p className="faint small">
              Apache 2.0 · Built on{' '}
              <a href={LINKS.baseModel} {...ext}>
                Google Gemma 4 E2B
              </a>{' '}
              · Inspired by QJev-1.5B and JevBench
            </p>
          </div>
          <nav className="footer-links">
            <a href={LINKS.hfL25} {...ext}>
              <HfLogo size={16} /> Hugging Face
            </a>
            <a href={LINKS.github} {...ext}>
              <GitHubLogo size={14} /> GitHub
            </a>
            <a href={LINKS.jevbench} {...ext}>
              JevBench
            </a>
            <a href={LINKS.dataset} {...ext}>
              Dataset
            </a>
          </nav>
        </div>
      </footer>
    </>
  );
}
