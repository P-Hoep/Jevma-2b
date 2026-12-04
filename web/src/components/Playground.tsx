import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  engine,
  entropyBits,
  hasWebGPU,
  clearModelCache,
  currentModelUrl,
  MODEL_URL_KEY,
  noulQuestion,
  KEY_STYLES,
  type DecisionResult,
  type KeyStyle,
  type LoadProgress,
} from '../engine';
import { PRESETS, isCorrect, type Kind, type Preset } from '../presets';
import { runEval } from '../eval';

const NOUL = ['false', 'true'];

const KIND_META: Record<Kind, { label: string; hint: string }> = {
  choice: { label: 'Choice', hint: 'Pick one of 2–10 options' },
  noul: { label: 'Noul', hint: 'Probability that a statement is true' },
  score: { label: 'Score', hint: 'Rate on an ordinal scale' },
};

type Status = 'idle' | 'loading' | 'ready' | 'running' | 'error';

interface Run extends DecisionResult {
  kind: Kind;
  choices: string[];
  keys: string[];
  context: string;
  question: string;
  criteria?: { false: string; true: string };
  preset: Preset | null;
}

const fmtBytes = (n: number) =>
  n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.round(n / 1e3)} KB`;
const pct = (p: number, d = 1) => `${(p * 100).toFixed(d)}%`;

function progressLabel(p: LoadProgress | null): string {
  if (!p) return '';
  switch (p.phase) {
    case 'tokenizer':
      return 'Fetching tokenizer';
    case 'graph':
      return 'Fetching graph';
    case 'weights':
      return `${p.cached ? 'Reading cached weights' : 'Downloading weights'} · ${fmtBytes(p.loaded)} / ${fmtBytes(p.total)}`;
    case 'session':
      return hasWebGPU() ? 'Uploading weights to GPU' : 'Initialising WASM runtime';
  }
}

function progressFraction(p: LoadProgress | null): number {
  if (!p) return 0;
  const span = { tokenizer: [0, 0.03], graph: [0.03, 0.05], weights: [0.05, 0.9], session: [0.9, 1] }[p.phase];
  const f = p.total ? p.loaded / p.total : 0;
  return span[0] + (span[1] - span[0]) * f;
}

const scaleOf = (max: number) => Array.from({ length: max + 1 }, (_, i) => String(i));

/** The `/v1/systemone` answer object serve.py would return for this run. */
function systemOneAnswer(run: Run) {
  const top = run.probs.indexOf(Math.max(...run.probs));
  const probMap = Object.fromEntries(run.choices.map((c, i) => [c, +run.probs[i].toFixed(6)]));
  if (run.kind === 'noul') return { type: 'noul', noul: +run.probs[1].toFixed(6) };
  if (run.kind === 'score') return { type: 'score', score: top, probabilities: probMap };
  return { type: 'choice', choice: run.choices[top], probabilities: probMap };
}

function systemOneRequest(run: Run) {
  const q: Record<string, unknown> = { type: run.kind, instructions: run.question };
  if (run.kind === 'choice') q.options = run.choices;
  if (run.kind === 'noul' && run.criteria && (run.criteria.false || run.criteria.true)) q.criteria = run.criteria;
  if (run.kind === 'score') q.options = run.choices;
  return { state: run.context, questions: { decision: q } };
}

export default function Playground() {
  const [modelUrl, setModelUrl] = useState(() => currentModelUrl());
  const [status, setStatus] = useState<Status>('idle');
  const [progress, setProgress] = useState<LoadProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [presetId, setPresetId] = useState<string | null>(PRESETS[0]?.id ?? null);
  const first = PRESETS[0];
  const [kind, setKind] = useState<Kind>(first?.kind ?? 'choice');
  const [context, setContext] = useState(first?.context ?? '');
  const [question, setQuestion] = useState(first?.question ?? '');
  const [choices, setChoices] = useState<string[]>(first?.kind === 'choice' ? first.choices : ['', '']);
  const [criteria, setCriteria] = useState<{ false: string; true: string }>({ false: '', true: '' });
  const [scaleMax, setScaleMax] = useState(5);
  const [keyStyle, setKeyStyle] = useState<KeyStyle>('alpha');
  const [filter, setFilter] = useState<Kind>('choice');
  const [run, setRun] = useState<Run | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [autoRun, setAutoRun] = useState(true);
  const rootRef = useRef<HTMLDivElement>(null);
  const optionRefs = useRef<(HTMLInputElement | null)[]>([]);
  const focusIndex = useRef<number | null>(null);

  const busy = status === 'loading' || status === 'running';
  const cleanChoices = useMemo(() => choices.map((c) => c.trim()).filter(Boolean), [choices]);
  const activeChoices = kind === 'choice' ? cleanChoices : kind === 'noul' ? NOUL : scaleOf(scaleMax);
  const keys = kind === 'choice' ? KEY_STYLES[keyStyle] : KEY_STYLES.alpha;
  const preset = PRESETS.find((p) => p.id === presetId) ?? null;
  const unmodified =
    !!preset &&
    preset.kind === kind &&
    preset.context === context &&
    preset.question === question &&
    preset.choices.join('\n') === activeChoices.join('\n') &&
    (preset.kind !== 'choice' || keyStyle === 'alpha') &&
    (preset.criteria?.false ?? '') === criteria.false &&
    (preset.criteria?.true ?? '') === criteria.true;

  useEffect(() => {
    if (focusIndex.current != null) {
      optionRefs.current[focusIndex.current]?.focus();
      focusIndex.current = null;
    }
  }, [choices.length]);

  // Dev-only harness: `await __jevmmaEval()` in the console scores every candidate preset.
  useEffect(() => {
    if (import.meta.env.DEV) {
      const w = window as unknown as Record<string, unknown>;
      w.__jevmmaEval = () => runEval(modelUrl);
      w.__jevmmaDecide = async (input: Parameters<typeof engine.decide>[0]) => {
        await engine.load(modelUrl, () => {});
        return engine.decide(input);
      };
    }
  }, [modelUrl]);

  const ensureLoaded = useCallback(async () => {
    if (engine.ready && engine.loadedFrom === modelUrl) return;
    if (!modelUrl) {
      setSettingsOpen(true);
      throw new Error('Set a model source URL first (the folder holding model.onnx and model.onnx.data).');
    }
    setStatus('loading');
    await engine.load(modelUrl, setProgress);
    setProgress(null);
  }, [modelUrl]);

  interface Job {
    kind: Kind;
    context: string;
    question: string;
    choices: string[];
    criteria: { false: string; true: string };
    keyStyle: KeyStyle;
    preset: Preset | null;
  }

  const execute = useCallback(
    async (job: Job) => {
      if (busy) return;
      setError(null);
      try {
        await ensureLoaded();
        setStatus('running');
        // Let the browser paint the spinner and start its animation before inference occupies the main thread.
        await new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r())));
        const res = await engine.decide({
          context: job.context,
          choices: job.choices,
          question: job.kind === 'noul' ? noulQuestion(job.question, job.criteria) : job.question,
          keyStyle: job.kind === 'choice' ? job.keyStyle : 'alpha',
        });
        setRun({
          ...res,
          kind: job.kind,
          choices: job.choices,
          keys: job.kind === 'choice' ? KEY_STYLES[job.keyStyle] : KEY_STYLES.alpha,
          context: job.context,
          question: job.question,
          criteria: job.criteria,
          preset: job.preset,
        });
        setStatus('ready');
      } catch (e) {
        console.error(e);
        setError(e instanceof Error ? e.message : String(e));
        setStatus(engine.ready ? 'ready' : modelUrl ? 'error' : 'idle');
        setProgress(null);
      }
    },
    [busy, ensureLoaded, modelUrl],
  );

  const runCurrent = () =>
    execute({ kind, context, question, choices: activeChoices, criteria, keyStyle, preset: unmodified ? preset : null });

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && rootRef.current?.contains(document.activeElement)) {
        e.preventDefault();
        runCurrent();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const selectPreset = (p: Preset) => {
    const crit = { false: p.criteria?.false ?? '', true: p.criteria?.true ?? '' };
    setPresetId(p.id);
    setKind(p.kind);
    setContext(p.context);
    setQuestion(p.question);
    setCriteria(crit);
    setKeyStyle('alpha');
    setRun(null);
    if (p.kind === 'choice') setChoices(p.choices);
    if (p.kind === 'score') setScaleMax(p.choices.length - 1);
    if (autoRun && engine.ready && !busy)
      execute({ kind: p.kind, context: p.context, question: p.question, choices: p.choices, criteria: crit, keyStyle: 'alpha', preset: p });
  };

  const switchKind = (k: Kind) => {
    if (k === kind) return;
    setKind(k);
    setPresetId(null);
    setRun(null);
    if (k === 'noul' && !/\?\s*$/.test(question)) setQuestion('Is this scenario one where: ');
    if (k === 'score' && !/scale/i.test(question)) setQuestion(`Rate severity for this scenario on a 0-${scaleMax} scale.`);
    if (k === 'choice' && cleanChoices.length < 2) setChoices(['', '']);
  };

  const blank = () => {
    setPresetId(null);
    setContext('');
    setQuestion(kind === 'noul' ? 'Is this scenario one where: ' : kind === 'score' ? `Rate severity for this scenario on a 0-${scaleMax} scale.` : '');
    setChoices(['', '']);
    setCriteria({ false: '', true: '' });
    setRun(null);
  };

  const updateChoice = (i: number, v: string) => setChoices((cs) => cs.map((c, j) => (j === i ? v : c)));
  const addChoice = (after = choices.length - 1) => {
    if (choices.length >= 10) return;
    focusIndex.current = after + 1;
    setChoices((cs) => [...cs.slice(0, after + 1), '', ...cs.slice(after + 1)]);
  };
  const removeChoice = (i: number) => {
    if (choices.length <= 2) return;
    setChoices((cs) => cs.filter((_, j) => j !== i));
  };
  const changeScale = (max: number) => {
    setScaleMax(max);
    setQuestion((q) => q.replace(/0-\d+ scale/, `0-${max} scale`));
  };

  const saveUrl = (url: string) => {
    const v = url.trim();
    setModelUrl(v);
    localStorage.setItem(MODEL_URL_KEY, v);
  };

  const statusPill = (() => {
    if (status === 'loading') return { cls: 'loading', text: 'Loading model' };
    if (status === 'running') return { cls: 'loading', text: `${engine.backend} · running` };
    if (engine.ready) return { cls: engine.backend === 'WebGPU' ? 'ok' : 'warn', text: `${engine.backend} · ready` };
    if (status === 'error') return { cls: 'err', text: 'Load failed' };
    return { cls: hasWebGPU() ? 'idle' : 'warn', text: hasWebGPU() ? 'WebGPU available' : 'No WebGPU · CPU fallback' };
  })();

  const visiblePresets = PRESETS.filter((p) => p.kind === filter);

  return (
    <div className="pg" ref={rootRef}>
      <div className="pg-head">
        <div className="pg-model">
          <span className="mono">p-hoep/jevma-4-E2B-it-L25-v2-ONNX-Q4</span>
          <span className="pg-model-meta">ONNX Q4 · 2.14 GB</span>
        </div>
        <div className="pg-head-right">
          <span className={`status ${statusPill.cls}`}>
            <span className="dot" />
            {statusPill.text}
          </span>
          <button className="btn-icon" onClick={() => setSettingsOpen((o) => !o)} aria-label="Model source settings" title="Model source">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="12" cy="12" r="3" />
              <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
            </svg>
          </button>
          {settingsOpen && (
            <SettingsPopover
              url={modelUrl}
              onSave={(u) => {
                saveUrl(u);
                setSettingsOpen(false);
              }}
              onClose={() => setSettingsOpen(false)}
            />
          )}
        </div>
      </div>

      <div className="pg-grid">
        <aside className="pg-side">
          <div className="eyebrow">Scenarios</div>
          <div className="filter" role="tablist" aria-label="Filter scenarios">
            {(['choice', 'noul', 'score'] as const).map((f) => (
              <button key={f} role="tab" aria-selected={filter === f} className={filter === f ? 'on' : ''} onClick={() => setFilter(f)}>
                {KIND_META[f].label}
              </button>
            ))}
          </div>
          <nav className="scenarios">
            {visiblePresets.map((p) => (
              <button key={p.id} className={`scenario ${p.id === presetId ? 'active' : ''}`} onClick={() => selectPreset(p)}>
                <span className="scenario-title">
                  {p.label}
                  <span className={`kind-badge ${p.kind}`}>{KIND_META[p.kind].label}</span>
                </span>
                <span className="scenario-blurb">{p.blurb}</span>
              </button>
            ))}
          </nav>
          <label className="toggle">
            <input type="checkbox" checked={autoRun} onChange={(e) => setAutoRun(e.target.checked)} />
            <span className="switch" />
            Auto-run on select
          </label>
          <button className="scenario blank" onClick={blank}>
            <span className="scenario-title">+ Blank scenario</span>
            <span className="scenario-blurb">Write your own</span>
          </button>
        </aside>

        <section className="pg-input">
          <div className="segmented" role="tablist" aria-label="Task type">
            {(['choice', 'noul', 'score'] as const).map((k) => (
              <button key={k} role="tab" aria-selected={kind === k} className={kind === k ? 'on' : ''} onClick={() => switchKind(k)} title={KIND_META[k].hint}>
                {KIND_META[k].label}
              </button>
            ))}
          </div>
          <p className="kind-hint">{KIND_META[kind].hint}</p>

          <label className="eyebrow" htmlFor="pg-context">
            Context <span className="faint">· state</span>
          </label>
          <textarea
            id="pg-context"
            className="field context"
            value={context}
            placeholder="Describe the situation. Plain text or a JSON state both work."
            onChange={(e) => setContext(e.target.value)}
            rows={4}
          />

          <label className="eyebrow" htmlFor="pg-question">
            Question <span className="faint">· {kind === 'choice' ? 'optional' : 'recommended'}</span>
          </label>
          <input
            id="pg-question"
            className="field question"
            value={question}
            placeholder={kind === 'noul' ? 'Is this scenario one where: …?' : kind === 'score' ? 'Rate … for this scenario on a 0-5 scale.' : 'Best next action for this scenario.'}
            onChange={(e) => setQuestion(e.target.value)}
          />

          {kind === 'choice' && (
            <>
              <div className="row-between">
                <div className="eyebrow">Options</div>
                <div className="inline-controls">
                  <select className="mini-select" value={keyStyle} onChange={(e) => setKeyStyle(e.target.value as KeyStyle)} aria-label="Option labels">
                    <option value="alpha">A, B, C</option>
                    <option value="numeric">1, 2, 3</option>
                    <option value="index">0, 1, 2</option>
                  </select>
                  <span className="mono faint small">{cleanChoices.length} / 10</span>
                </div>
              </div>
              <div className="options">
                {choices.map((c, i) => (
                  <div className="option" key={i}>
                    <span className="key">{keys[i]}</span>
                    <input
                      ref={(el) => {
                        optionRefs.current[i] = el;
                      }}
                      value={c}
                      placeholder={`Option ${keys[i]}`}
                      onChange={(e) => updateChoice(i, e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.metaKey && !e.ctrlKey) {
                          e.preventDefault();
                          addChoice(i);
                        } else if (e.key === 'Backspace' && c === '' && choices.length > 2) {
                          e.preventDefault();
                          focusIndex.current = Math.max(0, i - 1);
                          removeChoice(i);
                        }
                      }}
                    />
                    <button className="remove" onClick={() => removeChoice(i)} disabled={choices.length <= 2} aria-label={`Remove option ${keys[i]}`}>
                      ×
                    </button>
                  </div>
                ))}
                {choices.length < 10 && (
                  <button className="add-option" onClick={() => addChoice()}>
                    + Add option
                  </button>
                )}
              </div>
            </>
          )}

          {kind === 'noul' && (
            <>
              <div className="eyebrow">
                Criteria <span className="faint">· optional</span>
              </div>
              <div className="criteria">
                <div className="option">
                  <span className="key">F</span>
                  <input value={criteria.false} placeholder="false means… (e.g. legitimate email)" onChange={(e) => setCriteria((c) => ({ ...c, false: e.target.value }))} />
                </div>
                <div className="option">
                  <span className="key accent">T</span>
                  <input value={criteria.true} placeholder="true means… (e.g. phishing attempt)" onChange={(e) => setCriteria((c) => ({ ...c, true: e.target.value }))} />
                </div>
              </div>
              <p className="faint small field-note">The model scores the fixed options [A] false, [B] true and returns P(true).</p>
            </>
          )}

          {kind === 'score' && (
            <>
              <div className="row-between">
                <div className="eyebrow">Scale</div>
                <span className="mono faint small">
                  0 – {scaleMax}
                </span>
              </div>
              <div className="scale-picker" role="radiogroup" aria-label="Scale maximum">
                {[1, 2, 3, 4, 5, 6, 7, 8, 9].map((m) => (
                  <button key={m} role="radio" aria-checked={scaleMax === m} className={scaleMax === m ? 'on' : ''} onClick={() => changeScale(m)}>
                    0–{m}
                  </button>
                ))}
              </div>
              <p className="faint small field-note">Trained mostly on 0–5 rubrics. Returns the top score, the expected score and the full distribution.</p>
            </>
          )}

          <div className="spacer" />
          {error && <div className="error">{error}</div>}
          <button className="btn btn-primary run" onClick={runCurrent} disabled={busy}>
            {status === 'loading' ? (
              <>
                <span className="spinner" /> Loading model…
              </>
            ) : status === 'running' ? (
              <>
                <span className="spinner" /> Running…
              </>
            ) : (
              <>
                {engine.ready ? 'Run decision' : 'Load model & run'}
                <kbd>⌘↵</kbd>
              </>
            )}
          </button>
        </section>

        <section className="pg-result">
          {status === 'loading' ? (
            <LoadingState progress={progress} />
          ) : status === 'running' ? (
            <RunningState backend={engine.backend} />
          ) : run ? (
            <ResultView run={run} />
          ) : (
            <EmptyState />
          )}
        </section>
      </div>
    </div>
  );
}

function SettingsPopover({ url, onSave, onClose }: { url: string; onSave: (u: string) => void; onClose: () => void }) {
  const [draft, setDraft] = useState(url);
  const [cleared, setCleared] = useState(false);
  return (
    <div className="popover" role="dialog" aria-label="Model source">
      <div className="eyebrow">Model source</div>
      <p className="muted small">
        Base URL of a folder containing <code>model.onnx</code> and <code>model.onnx.data</code>, served with CORS. Defaults
        to the <code>onnx/</code> folder of the Hugging Face repo.
      </p>
      <input className="field" value={draft} placeholder="https://…/onnx" onChange={(e) => setDraft(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && onSave(draft)} autoFocus />
      <div className="popover-actions">
        <button
          className="btn btn-ghost sm"
          onClick={async () => {
            await clearModelCache();
            setCleared(true);
          }}
        >
          {cleared ? 'Cache cleared' : 'Clear cached weights'}
        </button>
        <div style={{ flex: 1 }} />
        <button className="btn btn-ghost sm" onClick={onClose}>
          Cancel
        </button>
        <button className="btn btn-primary sm" onClick={() => onSave(draft)}>
          Save
        </button>
      </div>
    </div>
  );
}

function EmptyState() {
  return (
    <div className="empty">
      <div className="empty-icon">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
          <rect x="3" y="12" width="4" height="8" rx="1" />
          <rect x="10" y="4" width="4" height="16" rx="1" />
          <rect x="17" y="9" width="4" height="11" rx="1" />
        </svg>
      </div>
      <h3>Run a decision on your GPU</h3>
      <p className="muted small">
        Choose a scenario, or pick a task type and write your own. The 2.14 GB model downloads once from Hugging Face, is
        cached in your browser, and executes locally via WebGPU.
      </p>
    </div>
  );
}

function RunningState({ backend }: { backend: string | null }) {
  return (
    <div className="empty running-state" role="status" aria-live="polite">
      <span className="spinner spinner-lg" />
      <h3>Scoring options…</h3>
      <p className="muted small mono">One forward pass on {backend ?? 'device'}</p>
    </div>
  );
}

export function LoadingState({ progress }: { progress: LoadProgress | null }) {
  const p = Math.round(progressFraction(progress) * 100);
  return (
    <div className="empty">
      <div className="load-pct">{p}%</div>
      <div className="progress" role="progressbar" aria-valuenow={p} aria-valuemin={0} aria-valuemax={100}>
        <div className="progress-fill" style={{ width: `${p}%` }} />
      </div>
      <p className="muted small mono">{progressLabel(progress)}</p>
      <p className="faint small">First load only — weights are cached for next time.</p>
    </div>
  );
}

function Verdict({ run }: { run: Run }) {
  if (!run.preset) return null;
  const ok = isCorrect(run.preset, run.probs);
  if (ok === null) return <div className="verdict neutral">Calibration check: {run.preset.note}</div>;
  return <div className={`verdict ${ok ? 'ok' : 'warn'}`}>{ok ? `✓ Matches expected: ${run.preset.note}` : `! Expected: ${run.preset.note}`}</div>;
}

function Distribution({ run, labels }: { run: Run; labels?: string[] }) {
  const top = run.probs.indexOf(Math.max(...run.probs));
  return (
    <div className="dist">
      {run.probs.map((p, i) => (
        <div className={`dist-row ${i === top ? 'top' : ''}`} key={i} style={{ animationDelay: `${i * 30}ms` }}>
          <div className="dist-label">
            <span className="dist-name">
              <span className="mono faint">{run.keys[i]}</span>
              {(labels ?? run.choices)[i]}
            </span>
            <span className="mono">{pct(p)}</span>
          </div>
          <div className="track">
            <div className="fill" style={{ ['--w' as string]: `${Math.max(p * 100, 0.8)}%` }} />
          </div>
        </div>
      ))}
    </div>
  );
}

function ResultView({ run }: { run: Run }) {
  const [view, setView] = useState<'visual' | 'json'>('visual');
  const [copied, setCopied] = useState(false);
  const top = run.probs.indexOf(Math.max(...run.probs));
  const json = JSON.stringify({ request: systemOneRequest(run), response: { answers: { decision: systemOneAnswer(run) } } }, null, 2);

  return (
    <div className="result" key={run.latencyMs}>
      <div className="row-between result-head">
        <div className="eyebrow">
          {run.kind === 'noul' ? 'P(true)' : run.kind === 'score' ? 'Score' : 'Decision'}
          <span className={`kind-badge ${run.kind}`}>{KIND_META[run.kind].label}</span>
        </div>
        <div className="mini-tabs" role="tablist">
          <button role="tab" aria-selected={view === 'visual'} className={view === 'visual' ? 'on' : ''} onClick={() => setView('visual')}>
            Visual
          </button>
          <button role="tab" aria-selected={view === 'json'} className={view === 'json' ? 'on' : ''} onClick={() => setView('json')}>
            JSON
          </button>
        </div>
      </div>

      {view === 'json' ? (
        <div className="json-view">
          <p className="faint small">
            The <code>/v1/systemone</code> request and answer <code>serve.py</code> would produce for this run.
          </p>
          <pre className="code">
            <code>{json}</code>
          </pre>
          <button
            className="btn btn-ghost sm"
            onClick={() => {
              navigator.clipboard.writeText(json);
              setCopied(true);
              setTimeout(() => setCopied(false), 1500);
            }}
          >
            {copied ? 'Copied' : 'Copy JSON'}
          </button>
        </div>
      ) : run.kind === 'noul' ? (
        <NoulView run={run} />
      ) : run.kind === 'score' ? (
        <ScoreView run={run} />
      ) : (
        <>
          <div className="big-pct">
            {(run.probs[top] * 100).toFixed(1)}
            <span>%</span>
          </div>
          <div className="top-choice">
            <span className="key accent">{run.keys[top]}</span>
            {run.choices[top]}
          </div>
          <Verdict run={run} />
          <div className="eyebrow" style={{ marginTop: 22 }}>
            Distribution
          </div>
          <Distribution run={run} />
        </>
      )}

      <div className="spacer" />
      <div className="metrics">
        <Metric label="Latency" value={`${Math.round(run.latencyMs).toLocaleString()} ms`} hint={run.warm ? 'warm' : 'cold · shader compile'} />
        <Metric label="Tokens" value={String(run.tokens)} hint="input" />
        <Metric label="Entropy" value={entropyBits(run.probs).toFixed(2)} hint={`of ${Math.log2(run.choices.length).toFixed(2)} bits`} />
      </div>
    </div>
  );
}

function NoulView({ run }: { run: Run }) {
  const pTrue = run.probs[1];
  const verdict = pTrue >= 0.5;
  return (
    <>
      <div className="big-pct">
        {(pTrue * 100).toFixed(1)}
        <span>%</span>
      </div>
      <div className="top-choice">
        <span className={`bool-chip ${verdict ? 'true' : 'false'}`}>{verdict ? 'true' : 'false'}</span>
        {run.question}
      </div>
      <Verdict run={run} />
      <div className="eyebrow" style={{ marginTop: 22 }}>
        false ↔ true
      </div>
      <div className="noul-bar" aria-label={`P(false) ${pct(run.probs[0])}, P(true) ${pct(pTrue)}`}>
        <div className="noul-false" style={{ width: `${run.probs[0] * 100}%` }} />
        <div className="noul-true" style={{ width: `${pTrue * 100}%` }} />
        <div className="noul-mid" />
      </div>
      <div className="noul-legend">
        <span>
          <span className="mono">{pct(run.probs[0])}</span> false{run.criteria?.false ? ` · ${run.criteria.false}` : ''}
        </span>
        <span>
          true{run.criteria?.true ? ` · ${run.criteria.true}` : ''} <span className="mono">{pct(pTrue)}</span>
        </span>
      </div>
    </>
  );
}

function ScoreView({ run }: { run: Run }) {
  const top = run.probs.indexOf(Math.max(...run.probs));
  const expected = run.probs.reduce((acc, p, i) => acc + p * i, 0);
  const max = run.choices.length - 1;
  const peak = Math.max(...run.probs);
  return (
    <>
      <div className="score-head">
        <div className="big-pct">
          {top}
          <span>/{max}</span>
        </div>
        <div className="score-ev">
          <div className="metric-label">Expected</div>
          <div className="mono">{expected.toFixed(2)}</div>
        </div>
      </div>
      <div className="top-choice">{run.question}</div>
      <Verdict run={run} />
      <div className="eyebrow" style={{ marginTop: 22 }}>
        Distribution
      </div>
      <div className="score-bars">
        {run.probs.map((p, i) => (
          <div key={i} className={`score-col ${i === top ? 'top' : ''}`} title={`${i}: ${pct(p)}`}>
            <div className="score-track">
              <span className="score-val mono">{Math.round(p * 100)}%</span>
              <div className="score-bar" style={{ height: `calc((100% - 18px) * ${Math.max(p / peak, 0.015)})` }} />
            </div>
            <span className="score-label mono">{i}</span>
          </div>
        ))}
        <div className="score-ev-line" style={{ left: `${((expected + 0.5) / (max + 1)) * 100}%` }} title={`Expected ${expected.toFixed(2)}`}>
          <span className="mono">E {expected.toFixed(2)}</span>
        </div>
      </div>
    </>
  );
}

function Metric({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <div className="metric">
      <div className="metric-label">{label}</div>
      <div className="metric-value mono">{value}</div>
      <div className="metric-hint">{hint}</div>
    </div>
  );
}

