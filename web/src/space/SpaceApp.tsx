import DemoTabs from '../components/DemoTabs';
import { JEVBENCH, LINKS, hfRepo } from '../data';
import './space.css';

// Hugging Face Space variant: no landing page, just the tool plus a compact model card.
// HF already renders the Space title, likes and repo links above the iframe.

const MODEL_REPO = 'jevma-4-E2B-it-L25-v2-ONNX-Q4';
const ext = { target: '_blank', rel: 'noopener noreferrer' } as const;

const TAGS = ['WebGPU', 'ONNX', '4-bit', 'Gemma 4 E2B', 'apache-2.0'];

function HfLogo({ size = 16 }: { size?: number }) {
  return <img src="/hf-logo.svg" alt="" width={size} height={Math.round(size * 0.93)} className="hf-logo" />;
}

export default function SpaceApp() {
  return (
    <div className="sp">
      <header className="sp-head">
        <div className="sp-title">
          <h1>
            <img className="sp-logo" src="/jevma-mark.png" alt="" />
            Jevma decision playground
          </h1>
          <p>
            Calibrated probabilities over 2–10 options in a single forward pass. The 4-bit L25 model runs locally in your
            browser via WebGPU: nothing is sent to a server.
          </p>
        </div>
        <div className="sp-links">
          <a className="sp-repo" href={hfRepo(MODEL_REPO)} {...ext}>
            <HfLogo /> <span>p-hoep/{MODEL_REPO}</span>
          </a>
          <a className="sp-btn" href={LINKS.github} {...ext}>
            GitHub
          </a>
        </div>
      </header>

      <div className="sp-tags">
        {TAGS.map((t) => (
          <span className="sp-tag" key={t}>
            {t}
          </span>
        ))}
      </div>

      <DemoTabs />

      <p className="sp-note">
        First run downloads ~2 GB of weights from the model repo and caches them in your browser. Needs a WebGPU browser
        (Chrome, Edge, Safari 26+); falls back to CPU (WASM), which is much slower.
      </p>

      <div className="sp-cards">
        <section className="sp-card">
          <h2>How it works</h2>
          <ul>
            <li>
              <strong>choice</strong>: pick one of 2–10 options.
            </li>
            <li>
              <strong>noul</strong>: probability that a statement is true.
            </li>
            <li>
              <strong>score</strong>: a rating on an ordinal scale (0–N).
            </li>
          </ul>
          <p>
            A pruned Gemma 4 E2B backbone (25 of 35 layers) feeds a float32 decision head, so every call returns one valid
            distribution: no sampling, no parsing, no retries. Trained on{' '}
            <a href={LINKS.dataset} {...ext}>
              jev-distill-corpus-v3
            </a>
            .
          </p>
        </section>

        <section className="sp-card">
          <h2>
            JevBench <span className="sp-sub">this ONNX-Q4 build · 231 tasks</span>
          </h2>
          <table className="sp-table">
            <thead>
              <tr>
                <th>Split</th>
                <th>Tasks</th>
                <th>Accuracy</th>
                <th>ECE ↓</th>
                <th>Brier ↓</th>
              </tr>
            </thead>
            <tbody>
              {JEVBENCH.map((r) => (
                <tr key={r.split}>
                  <td>{r.split}</td>
                  <td className="mono">{r.tasks}</td>
                  <td className="mono">{r.l25.acc.toFixed(1)}%</td>
                  <td className="mono">{r.l25.ece.toFixed(3)}</td>
                  <td className="mono">{r.l25.brier.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="sp-small">
            Suite:{' '}
            <a href={LINKS.jevbench} {...ext}>
              fstandhartinger/jevbench
            </a>
            . Other variants (bf16, MLX, CUDA 4-bit) are listed on the{' '}
            <a href={LINKS.hfProfile} {...ext}>
              p-hoep
            </a>{' '}
            profile.
          </p>
        </section>
      </div>
    </div>
  );
}
