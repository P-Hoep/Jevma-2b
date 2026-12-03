// Block Escape: a small push-block puzzle the decision model plays one move at a time.
// The player walks on a grid; walking into a block pushes it one cell if the cell behind is free.
// Reach the exit to escape. Levels are random but seeded, solvable, and always need at least one push.

export type Vec = [number, number];
export type Dir = 'up' | 'down' | 'left' | 'right';
export type Difficulty = 'easy' | 'medium' | 'hard';

export const DIRS: Record<Dir, Vec> = { up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0] };
export const DIR_ORDER: Dir[] = ['up', 'down', 'left', 'right'];

export interface Level {
  seed: number;
  difficulty: Difficulty;
  width: number;
  height: number;
  walls: Vec[];
  exit: Vec;
  start: { player: Vec; blocks: Vec[] };
  /** Moves in the shortest solution. */
  optimal: number;
}

export interface State {
  player: Vec;
  blocks: Vec[];
}

export interface Move {
  dir: Dir;
  push: boolean;
  next: State;
}

const SPECS: Record<Difficulty, { size: number; blocks: number; walls: number; minMoves: number; maxMoves: number }> = {
  easy: { size: 6, blocks: 3, walls: 3, minMoves: 4, maxMoves: 9 },
  medium: { size: 7, blocks: 5, walls: 5, minMoves: 7, maxMoves: 14 },
  hard: { size: 8, blocks: 7, walls: 8, minMoves: 10, maxMoves: 20 },
};

const key = ([x, y]: Vec) => `${x},${y}`;
export const stateKey = (s: State) => key(s.player) + '|' + s.blocks.map(key).sort().join(';');
const eq = (a: Vec, b: Vec) => a[0] === b[0] && a[1] === b[1];

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Every move the rules allow from this state (walls, edges and blocked pushes excluded). */
export function legalMoves(level: Level, s: State): Move[] {
  const walls = new Set(level.walls.map(key));
  const blocks = new Set(s.blocks.map(key));
  const free = ([x, y]: Vec) => x >= 0 && y >= 0 && x < level.width && y < level.height && !walls.has(key([x, y]));
  const moves: Move[] = [];
  for (const dir of DIR_ORDER) {
    const [dx, dy] = DIRS[dir];
    const to: Vec = [s.player[0] + dx, s.player[1] + dy];
    if (!free(to)) continue;
    if (!blocks.has(key(to))) {
      moves.push({ dir, push: false, next: { player: to, blocks: s.blocks } });
      continue;
    }
    const beyond: Vec = [to[0] + dx, to[1] + dy];
    // A block can be pushed unless the cell behind it is a wall, another block, or off the board.
    if (!free(beyond) || blocks.has(key(beyond))) continue;
    moves.push({ dir, push: true, next: { player: to, blocks: s.blocks.map((b) => (eq(b, to) ? beyond : b)) } });
  }
  return moves;
}

export const isWon = (level: Level, s: State) => eq(s.player, level.exit);

/** Shortest number of moves to escape from `s`, or null if impossible. `allowPush: false` = walking only. */
export function solve(level: Level, s: State, allowPush = true, limit = 60_000): number | null {
  const seen = new Set([stateKey(s)]);
  let frontier = [s];
  for (let depth = 0; frontier.length; depth++) {
    const next: State[] = [];
    for (const cur of frontier) {
      if (isWon(level, cur)) return depth;
      for (const m of legalMoves(level, cur)) {
        if (m.push && !allowPush) continue;
        const k = stateKey(m.next);
        if (seen.has(k)) continue;
        seen.add(k);
        if (seen.size > limit) return null;
        next.push(m.next);
      }
    }
    frontier = next;
  }
  return null;
}

export function generateLevel(difficulty: Difficulty, seed: number): Level {
  const spec = SPECS[difficulty];
  for (let attempt = 0; ; attempt++) {
    const rnd = mulberry32(seed * 7919 + attempt);
    const n = spec.size;
    const taken = new Set<string>();
    const pick = (avoidEdge = false): Vec => {
      for (;;) {
        const lo = avoidEdge ? 1 : 0;
        const p: Vec = [lo + Math.floor(rnd() * (n - 2 * lo)), lo + Math.floor(rnd() * (n - 2 * lo))];
        if (!taken.has(key(p))) {
          taken.add(key(p));
          return p;
        }
      }
    };
    // Exit on the board edge, player on the far side.
    const side = Math.floor(rnd() * 4);
    const along = Math.floor(rnd() * n);
    const exit: Vec = side === 0 ? [along, 0] : side === 1 ? [n - 1, along] : side === 2 ? [along, n - 1] : [0, along];
    taken.add(key(exit));
    let player = pick();
    while (Math.abs(player[0] - exit[0]) + Math.abs(player[1] - exit[1]) < n - 1) {
      taken.delete(key(player));
      player = pick();
    }
    const walls = Array.from({ length: spec.walls }, () => pick());
    const blocks = Array.from({ length: spec.blocks }, () => pick(true)); // not on edges: edge blocks are often stuck
    const level: Level = { seed, difficulty, width: n, height: n, walls, exit, start: { player, blocks }, optimal: 0 };
    const optimal = solve(level, level.start);
    if (optimal == null || optimal < spec.minMoves || optimal > spec.maxMoves) continue;
    if (solve(level, level.start, false) != null) continue; // must require pushing a block
    level.optimal = optimal;
    return level;
  }
}

export const randomSeed = () => 1 + Math.floor(Math.random() * 99_999);

/** The prompt pieces for one move, in the same JSON-state style as the Snake preset. */
export function movePrompt(level: Level, s: State, options: Move[], path: Vec[] = [s.player]) {
  const context = JSON.stringify({
    game: 'block_escape',
    coordinates: 'x increases right; y increases down; walls are outside the board',
    width: level.width,
    height: level.height,
    player: s.player,
    exit: level.exit,
    exit_offset: [level.exit[0] - s.player[0], level.exit[1] - s.player[1]],
    blocks: s.blocks,
    walls: level.walls,
    recent_positions: path.slice(-6),
  });
  // Wording chosen by benchmark (172 positions, 2026-12-03): mirrors the Snake preset's question style.
  const question =
    'Choose a direction to move the player toward the exit and escape. Walking into a block pushes it one cell if the cell behind it is free; walls and the board edge stop movement.';
  // Full-game benchmark (60 levels, MLX 4-bit, 2026-12-03): naming where each move lands plus recent_positions escaped
  // 56/60 vs 52/60 for bare directions. An ASCII board, neighbour labels, or walking distance around walls did worse.
  const dist = (p: Vec) => Math.abs(level.exit[0] - p[0]) + Math.abs(level.exit[1] - p[1]);
  const choices = options.map(
    (m) => `${m.dir}${m.push ? ' (push block)' : ''} → player at [${m.next.player.join(', ')}], ${dist(m.next.player)} steps from exit`,
  );
  return { context, question, choices };
}
