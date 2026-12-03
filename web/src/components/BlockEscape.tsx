import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { currentModelUrl, engine, formatPrompt, hasWebGPU, type LoadProgress } from '../engine';
import { LoadingState } from './Playground';
import {
  generateLevel,
  isWon,
  legalMoves,
  movePrompt,
  randomSeed,
  solve,
  stateKey,
  type Difficulty,
  type Dir,
  type Level,
  type Move,
  type State,
  type Vec,
} from '../game/blockEscape';

type Phase = 'idle' | 'loading' | 'playing' | 'paused' | 'won' | 'stuck';

interface Turn {
  n: number;
  /** Player position the options were computed from (the board has already moved on when this is shown). */
  from: [number, number];
  options: string[];
  probs: number[];
  pick: number;
  /** Options the guards ruled out (dead end or revisiting a position); the pick is the model's best remaining one. */
  ruledOut: boolean[];
  forced: boolean;
  latencyMs: number;
  /** Exact text the tokenizer received (null when only one move was possible and the model wasn't asked). */
  prompt: string | null;
}

const MAX_STEPS = 80;
const STEP_DELAY_MS = 250;
const AUTO_NEXT_DELAY_MS = 2000;
const ARROWS: Record<Dir, string> = {
  up: '↑',
  down: '↓',
  left: '←',
  right: '→',
};
const DIFFICULTIES: Difficulty[] = ['easy', 'medium', 'hard'];

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export default function BlockEscape() {
  const [difficulty, setDifficulty] = useState<Difficulty>('easy');
  const [level, setLevel] = useState<Level>(() => generateLevel('easy', randomSeed()));
  const [state, setState] = useState<State>(level.start);
  const [phase, setPhase] = useState<Phase>('idle');
  const [turns, setTurns] = useState<Turn[]>([]);
  const [pushes, setPushes] = useState(0);
  const [safeOnly, setSafeOnly] = useState(true);
  const [progress, setProgress] = useState<LoadProgress | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [showPrompt, setShowPrompt] = useState(false);
  // Last prompt the model actually received; kept across forced moves and new levels so the panel never blanks out.
  const [lastPrompt, setLastPrompt] = useState<{
    n: number;
    seed: number;
    from: [number, number];
    text: string;
  } | null>(null);
  const [autoPlay, setAutoPlay] = useState(false);
  const [tally, setTally] = useState({ played: 0, escaped: 0 });
  const autoPlayRef = useRef(autoPlay);
  autoPlayRef.current = autoPlay;
  const [copied, setCopied] = useState(false);

  // The play loop reads live values through refs; bumping `runId` cancels any loop in flight.
  const runId = useRef(0);
  const live = useRef({
    level,
    state,
    safeOnly,
    visits: new Map([[stateKey(level.start), 1]]),
    /** Player positions so far, current last; the latest few go into the prompt. */
    path: [level.start.player] as Vec[],
    steps: 0,
  });
  live.current.level = level;
  live.current.safeOnly = safeOnly;

  useEffect(() => () => void runId.current++, []); // stop playing when the tab is switched away

  const reset = useCallback((lvl: Level) => {
    runId.current++;
    setLevel(lvl);
    setState(lvl.start);
    setTurns([]);
    setPushes(0);
    setMessage(null);
    setPhase((p) => (p === 'loading' ? p : 'idle'));
    live.current = {
      ...live.current,
      level: lvl,
      state: lvl.start,
      visits: new Map([[stateKey(lvl.start), 1]]),
      path: [lvl.start.player],
      steps: 0,
    };
  }, []);

  const newLevel = (d = difficulty) => reset(generateLevel(d, randomSeed()));

  /**
   * The model always sees every legal move. Guards then mark moves to skip: optionally dead ends, and moves back to
   * positions visited more often than the alternatives (stops walking in circles). The model's highest-probability
   * move that isn't ruled out is played.
   */
  const ruleOut = (lvl: Level, moves: Move[]): boolean[] => {
    let ok = moves.map(() => true);
    if (live.current.safeOnly) {
      const safe = moves.map((m) => solve(lvl, m.next, true, 20_000) != null);
      if (safe.some(Boolean)) ok = safe;
    }
    const count = (m: Move) => live.current.visits.get(stateKey(m.next)) ?? 0;
    const least = Math.min(...moves.filter((_, i) => ok[i]).map(count));
    return moves.map((m, i) => !ok[i] || count(m) !== least);
  };

  /** Ask the model for one move and apply it. Returns false when the game ended. */
  const step = async (id: number): Promise<boolean> => {
    const { level: lvl, state: s } = live.current;
    const moves = legalMoves(lvl, s);
    if (!moves.length) {
      setPhase('stuck');
      setMessage('No legal moves left.');
      return false;
    }
    const ruledOut = ruleOut(lvl, moves);
    let pick = 0;
    let probs = [1];
    let latencyMs = 0;
    const input = movePrompt(lvl, s, moves, live.current.path);
    if (moves.length > 1) {
      const res = await engine.decide(input);
      if (id !== runId.current) return false;
      probs = res.probs;
      latencyMs = res.latencyMs;
      pick = probs.reduce((best, p, i) => (!ruledOut[i] && (best < 0 || p > probs[best]) ? i : best), -1);
    }
    const move = moves[pick];
    const next = move.next;
    live.current.state = next;
    live.current.path.push(next.player);
    live.current.visits.set(stateKey(next), (live.current.visits.get(stateKey(next)) ?? 0) + 1);
    live.current.steps += 1;
    setState(next);
    if (move.push) setPushes((p) => p + 1);
    const prompt = moves.length > 1 ? formatPrompt(input.context, input.choices, input.question) : null;
    if (prompt) setLastPrompt({ n: live.current.steps, seed: lvl.seed, from: s.player, text: prompt });
    setTurns((t) => [
      {
        n: live.current.steps,
        from: s.player,
        options: input.choices,
        probs,
        pick,
        ruledOut,
        forced: moves.length === 1,
        latencyMs,
        prompt,
      },
      ...t,
    ]);

    const finish = (escaped: boolean) => {
      if (autoPlayRef.current) setTally((t) => ({ played: t.played + 1, escaped: t.escaped + (escaped ? 1 : 0) }));
    };
    if (isWon(lvl, next)) {
      finish(true);
      setPhase('won');
      setMessage(`Escaped in ${live.current.steps} moves (shortest possible: ${lvl.optimal}).`);
      return false;
    }
    if (solve(lvl, next) == null) {
      finish(false);
      setPhase('stuck');
      setMessage('That push blocked every route to the exit.');
      return false;
    }
    if (live.current.steps >= MAX_STEPS) {
      finish(false);
      setPhase('stuck');
      setMessage(`Gave up after ${MAX_STEPS} moves.`);
      return false;
    }
    return true;
  };

  const ensureLoaded = async (id: number) => {
    if (engine.ready && engine.loadedFrom === currentModelUrl()) return true;
    setPhase('loading');
    await engine.load(currentModelUrl(), setProgress);
    setProgress(null);
    return id === runId.current;
  };

  const run = async (single = false) => {
    const id = ++runId.current;
    setMessage(null);
    try {
      if (!(await ensureLoaded(id))) return;
      setPhase(single ? 'paused' : 'playing');
      for (;;) {
        const more = await step(id);
        if (!more || id !== runId.current) return;
        if (single) {
          setPhase('paused');
          return;
        }
        await sleep(STEP_DELAY_MS);
        if (id !== runId.current) return;
      }
    } catch (e) {
      console.error(e);
      if (id === runId.current) {
        setPhase('idle');
        setMessage(e instanceof Error ? e.message : String(e));
      }
    }
  };

  const pause = () => {
    runId.current++;
    setPhase('paused');
  };

  const over = phase === 'won' || phase === 'stuck';

  // Auto-play: after a finished game, start a fresh random level of the same difficulty.
  useEffect(() => {
    if (!autoPlay || !over) return;
    const timer = setTimeout(() => {
      reset(generateLevel(difficulty, randomSeed()));
      run();
    }, AUTO_NEXT_DELAY_MS);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoPlay, over, phase, difficulty]);

  const toggleAutoPlay = (on: boolean) => {
    setAutoPlay(on);
    autoPlayRef.current = on;
    if (!on) return;
    setTally({ played: 0, escaped: 0 });
    if (phase === 'playing' || phase === 'loading') return;
    if (over) reset(generateLevel(difficulty, randomSeed()));
    run();
  };
  const latest = turns[0];
  const avgMs = useMemo(() => {
    const t = turns.filter((x) => !x.forced);
    return t.length ? t.reduce((a, b) => a + b.latencyMs, 0) / t.length : 0;
  }, [turns]);

  const statusPill = (() => {
    if (phase === 'loading') return { cls: 'loading', text: 'Loading model' };
    if (phase === 'playing') return { cls: 'loading', text: `${engine.backend} · playing` };
    if (phase === 'won') return { cls: 'ok', text: 'Escaped' };
    if (phase === 'stuck') return { cls: 'err', text: 'Stuck' };
    if (engine.ready)
      return {
        cls: engine.backend === 'WebGPU' ? 'ok' : 'warn',
        text: `${engine.backend} · ready`,
      };
    return {
      cls: hasWebGPU() ? 'idle' : 'warn',
      text: hasWebGPU() ? 'WebGPU available' : 'No WebGPU · CPU fallback',
    };
  })();

  return (
    <div className="pg game">
      <div className="pg-head">
        <div className="pg-model">
          <span className="mono">Block Escape</span>
          <span className="pg-model-meta">
            Level #{level.seed} · {level.width}×{level.height} · the model picks every move
          </span>
        </div>
        <span className={`status ${statusPill.cls}`}>
          <span className="dot" />
          {statusPill.text}
        </span>
      </div>

      <div className="game-grid">
        <section className="game-board-col">
          <div className="segmented" role="tablist" aria-label="Difficulty">
            {DIFFICULTIES.map((d) => (
              <button
                key={d}
                role="tab"
                aria-selected={difficulty === d}
                className={difficulty === d ? 'on' : ''}
                disabled={phase === 'playing' || phase === 'loading'}
                onClick={() => {
                  setDifficulty(d);
                  newLevel(d);
                }}
              >
                {d[0].toUpperCase() + d.slice(1)}
              </button>
            ))}
          </div>

          <Board level={level} state={state} lastDir={latest ? dirOf(latest) : null} won={phase === 'won'} />

          <div className="game-stats">
            <Stat label="Moves" value={turns.length} />
            <Stat label="Pushes" value={pushes} />
            <Stat label="Shortest" value={level.optimal} />
            <Stat label="Avg / move" value={avgMs ? `${Math.round(avgMs)} ms` : '—'} />
          </div>

          {message && <div className={`verdict ${phase === 'won' ? 'ok' : 'warn'}`}>{message}</div>}

          <div className="game-controls">
            {phase === 'playing' ? (
              <button className="btn btn-primary run" onClick={pause}>
                Pause
              </button>
            ) : (
              <button
                className="btn btn-primary run"
                onClick={() => (over ? reset(level) : run())}
                disabled={phase === 'loading'}
              >
                {phase === 'loading' ? 'Loading model…' : over ? 'Replay level' : turns.length ? 'Resume' : 'Let the model play'}
              </button>
            )}
            <div className="game-controls-row">
              <button
                className="btn btn-ghost sm"
                onClick={() => run(true)}
                disabled={phase === 'playing' || phase === 'loading' || over}
              >
                Step
              </button>
              <button className="btn btn-ghost sm" onClick={() => reset(level)} disabled={phase === 'loading' || !turns.length}>
                Restart
              </button>
              <button className="btn btn-ghost sm" onClick={() => newLevel()} disabled={phase === 'loading'}>
                New level
              </button>
            </div>
            <label className="toggle">
              <input type="checkbox" checked={autoPlay} onChange={(e) => toggleAutoPlay(e.target.checked)} />
              <span className="switch" />
              Auto-play new random levels
              {autoPlay && tally.played > 0 && (
                <span className="game-tally mono">
                  {tally.escaped}/{tally.played} escaped
                </span>
              )}
            </label>
            <label className="toggle">
              <input type="checkbox" checked={safeOnly} onChange={(e) => setSafeOnly(e.target.checked)} />
              <span className="switch" />
              Skip moves that make the level unsolvable
            </label>
          </div>
        </section>

        <section className="pg-result game-result">
          <div className="game-result-inner">
            {phase === 'loading' ? (
              <LoadingState progress={progress} />
            ) : latest || lastPrompt ? (
              <>
                <div className="row-between result-head">
                  <div className="eyebrow">{latest ? `Move ${latest.n} · options from (${latest.from.join(', ')})` : 'New level'}</div>
                  <div className="game-move-meta">
                    <span className="faint small mono">
                      {!latest ? '' : latest.forced ? 'only one option' : `${Math.round(latest.latencyMs)} ms`}
                    </span>
                    <button className="btn btn-ghost sm" onClick={() => setShowPrompt((v) => !v)} aria-expanded={showPrompt}>
                      {showPrompt ? 'Hide prompt' : 'View prompt'}
                    </button>
                  </div>
                </div>
                <div className="game-result-body">
                  {showPrompt && (
                    <div className="game-prompt">
                      <div className="row-between game-prompt-head">
                        <span className="faint small">
                          {lastPrompt
                            ? `Sent for move ${lastPrompt.n}, player at (${lastPrompt.from.join(', ')}) · level #${lastPrompt.seed}`
                            : 'No prompt sent yet'}
                        </span>
                        <button
                          className="btn btn-ghost sm"
                          disabled={!lastPrompt}
                          onClick={() => {
                            navigator.clipboard.writeText(lastPrompt?.text ?? '');
                            setCopied(true);
                            setTimeout(() => setCopied(false), 1500);
                          }}
                        >
                          {copied ? 'Copied' : 'Copy'}
                        </button>
                      </div>
                      <pre className="code">
                        <code>{lastPrompt?.text ?? ''}</code>
                      </pre>
                    </div>
                  )}
                  {latest && (
                    <>
                      <div className="dist">
                        {latest.options.map((o, i) => (
                          <div
                            className={`dist-row ${i === latest.pick ? 'top' : ''} ${latest.ruledOut[i] ? 'ruled-out' : ''}`}
                            key={`${latest.n}-${o}`}
                            style={{ animationDelay: `${i * 30}ms` }}
                          >
                            <div className="dist-label">
                              <span className="dist-name">
                                {o}
                                {latest.ruledOut[i] && <span className="faint small"> · skipped by guard</span>}
                              </span>
                              <span className="mono">{(latest.probs[i] * 100).toFixed(1)}%</span>
                            </div>
                            <div className="track">
                              <div
                                className="fill"
                                style={{
                                  ['--w' as string]: `${Math.max(latest.probs[i] * 100, 0.8)}%`,
                                }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                      <div className="eyebrow game-log-head">Moves</div>
                      <ol className="game-log">
                        {turns.map((t) => (
                          <li key={t.n}>
                            <span className="mono faint">{String(t.n).padStart(2, '0')}</span>
                            <span className="game-log-move">
                              {ARROWS[dirOf(t)]} {t.options[t.pick]}
                            </span>
                            <span className="mono faint">{t.forced ? 'forced' : `${(t.probs[t.pick] * 100).toFixed(0)}%`}</span>
                          </li>
                        ))}
                      </ol>
                    </>
                  )}
                </div>
              </>
            ) : (
              <div className="empty">
                <h3>Can the model escape?</h3>
                <p className="muted small">
                  Each turn the board is sent to the model as a JSON state with every legal move as an option. It returns a
                  probability per move and the top one is played. Push the yellow blocks out of the way to reach the green exit.
                </p>
                <p className="faint small">
                  Guards skip moves that revisit a position more than the alternatives (and, optionally, dead ends); the model's
                  best remaining move is played instead.
                </p>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

const dirOf = (t: Turn) => t.options[t.pick].split(' ')[0] as Dir;

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="game-stat">
      <div className="game-stat-value mono">{value}</div>
      <div className="game-stat-label">{label}</div>
    </div>
  );
}

function Board({ level, state, lastDir, won }: { level: Level; state: State; lastDir: Dir | null; won: boolean }) {
  const cells = [];
  const at = (list: [number, number][], x: number, y: number) => list.some(([a, b]) => a === x && b === y);
  for (let y = 0; y < level.height; y++) {
    for (let x = 0; x < level.width; x++) {
      const isPlayer = state.player[0] === x && state.player[1] === y;
      const isExit = level.exit[0] === x && level.exit[1] === y;
      const cls = at(level.walls, x, y) ? 'wall' : at(state.blocks, x, y) ? 'block' : isExit ? 'exit' : '';
      cells.push(
        <div key={`${x},${y}`} className={`cell ${cls}`}>
          {isExit && !isPlayer && !at(state.blocks, x, y) && <span className="exit-mark">EXIT</span>}
          {isPlayer && <span className={`player ${won ? 'won' : ''}`}>{lastDir && !won ? ARROWS[lastDir] : ''}</span>}
        </div>,
      );
    }
  }
  return (
    <div
      className="board"
      style={{
        gridTemplateColumns: `repeat(${level.width}, minmax(0, 1fr))`,
        gridTemplateRows: `repeat(${level.height}, minmax(0, 1fr))`,
      }}
      role="img"
      aria-label="Puzzle board"
    >
      {cells}
    </div>
  );
}
