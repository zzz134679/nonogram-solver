// Nonogram solver for make.fun: "Build the best nonogram solver, 2 December 2026".
//
// Approach (written from scratch; standard exact techniques):
//   1. Exact line solving: for each row/column, a forward/backward DP over the
//      clue's blocks finds every cell forced in all placements consistent with
//      the cells already known. Applied to a fixed point (propagation).
//   2. Belief propagation: loopy BP on the row/column factor graph. Each
//      line factor sends every cell a message (a weighted forward/backward
//      DP, the cell's own prior divided out); a cell's belief is the
//      normalised product of its row and column messages, damped and
//      iterated to near-convergence. This is what sharpens the picture on
//      the big puzzles, where line solving alone settles nothing.
//   3. Depth-first search: branch one cell at a time on the unknown cell
//      whose belief is furthest from a half (most settled), likelier value
//      first. Propagation runs at every node, and the first full grid found
//      is verified against every clue.
//   4. Portfolio driver: pass 1 solves every instance once with BP 15
//      rounds / damping 0.5 under a 200,000-unit per-instance cap, so one
//      hard instance cannot burn the whole budget. Still-unsolved instances
//      are retried, strategy-major, with BP 10 rounds / damping 0.5, 0.9,
//      1.0 — the high-damping settings crack several big puzzles the
//      damped ones miss. See RETRY_STRATEGIES below.
//   5. Determinism: the search is budgeted purely in counted line solves, never
//      by the wall clock, with no randomness and no network, so two runs write
//      the same bytes. An instance the budget does not finish is still answered
//      with its partial grid (unknown cells empty), a valid answer in format.
//
// Usage (as the harness runs it): node main.ts
//   reads  /input/<id>/puzzle.txt   (or $MAKEFUN_INPUT_DIR/<id>/puzzle.txt)
//   writes /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR/<id>/solution.txt)
// Local test: mkdir -p out && MAKEFUN_INPUT_DIR=practice/input \
//   MAKEFUN_OUTPUT_DIR=out node main.ts
// With MAKEFUN_DEBUG=1, per-instance status and work counts go to stderr.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/** The block lengths of one line of filled/empty cells. */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

// ---------------------------------------------------------------------------
// Exact line analysis: forward/backward DP over a line's blocks.
// solve() writes the cells forced in every consistent placement into `out`
// (UNKNOWN where placements disagree) and answers false when no placement fits.
// marginals() answers, per cell, the share of consistent placements that fill
// it; it is a branching heuristic only, never used to force a cell.
// Tables are reused across calls (lines are at most 128 cells here).
// ---------------------------------------------------------------------------
const MAXL = 128;

class LineDP {
  private fwd = new Uint8Array((MAXL + 1) * (MAXL + 1));
  private bwd = new Uint8Array((MAXL + 1) * (MAXL + 2));
  private cntF = new Float64Array((MAXL + 1) * (MAXL + 1));
  private cntB = new Float64Array((MAXL + 1) * (MAXL + 2));
  private emptyBefore = new Int32Array(MAXL + 1);
  private filledBefore = new Int32Array(MAXL + 1);
  private fillDiff = new Int32Array(MAXL + 1);
  private waysDiff = new Float64Array(MAXL + 1);
  private out = new Int8Array(MAXL);
  private marg = new Float64Array(MAXL);
  private wAdj = new Float64Array(MAXL);

  solve(line: Int8Array, clue: number[]): { ok: boolean; out: Int8Array } {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // Tables are reused across calls: clear them, since the recurrences
    // never write fwd[j][0] or bwd[j][L] and a stale 1 there would fake
    // feasibility.
    fwd.fill(0, 0, (k + 1) * W);
    bwd.fill(0, 0, (k + 1) * W2);
    this.emptyBefore[0] = 0;
    this.filledBefore[0] = 0;
    for (let i = 0; i <= L; i++) {
      this.emptyBefore[i + 1] = this.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledBefore[i + 1] = this.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => this.emptyBefore[b] - this.emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => this.filledBefore[b] - this.filledBefore[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W + L] !== 1) return { ok: false, out: this.out };
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // Cells that may be empty, and cells some placement fills (difference array).
    const canEmpty = new Uint8Array(L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    this.fillDiff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const fBase = j * W;
      const bBase = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[fBase + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[bBase + e + 1] === 1;
        if (!right) continue;
        this.fillDiff[s]++;
        this.fillDiff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fillDiff[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return { ok: false, out: this.out };
      this.out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return { ok: true, out: this.out };
  }

  /**
   * Weighted line messages: given per-cell prior fill probabilities
   * `weights`, the message the line factor sends each cell: the probability
   * the cell is filled under the line's clue, with the cell's own prior
   * divided out. Writes messages into `out` and answers false when no
   * placement fits the known cells. (Plain marginals are the special case
   * of all weights one half.)
   */
  weightedMessages(line: Int8Array, clue: number[], weights: Float64Array, out: Float64Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const W2 = L + 2;
    const cntF = this.cntF;
    const cntB = this.cntB;
    // Make the priors agree with the cells already known: a known filled
    // cell has prior 1, a known empty one 0, whatever the caller passed.
    for (let i = 0; i < L; i++) {
      this.wAdj[i] = line[i] === FILLED ? 1 : line[i] === EMPTY ? 0 : weights[i];
    }
    weights = this.wAdj;
    cntF.fill(0, 0, (k + 1) * W);
    cntB.fill(0, 0, (k + 1) * W2);
    this.emptyBefore[0] = 0;
    this.filledBefore[0] = 0;
    for (let i = 0; i <= L; i++) {
      this.emptyBefore[i + 1] = this.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledBefore[i + 1] = this.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => this.emptyBefore[b] - this.emptyBefore[a] === 0;
    const blockProd = (s: number, e: number): number => {
      let p = 1;
      for (let t = s; t < e; t++) p *= weights[t];
      return p;
    };
    // fwd[j][i]: weight of the ways the first j blocks fit in [0, i).
    cntF[0] = 1;
    for (let i = 1; i <= L; i++) cntF[i] = cntF[i - 1] * (1 - weights[i - 1]);
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let v = cntF[base + i - 1] * (1 - weights[i - 1]);
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          const left =
            j === 1
              ? cntF[s]
              : s >= 1 && line[s - 1] !== FILLED
                ? cntF[prev + s - 1] * (1 - weights[s - 1])
                : 0;
          v += left * blockProd(s, i);
        }
        cntF[base + i] = v;
      }
    }
    const total = cntF[k * W + L];
    if (!(total > 0)) return false;
    // bwd[j][i]: weight of the ways blocks j.. fit in [i, L).
    cntB[k * W2 + L] = 1;
    for (let i = L - 1; i >= 0; i--) cntB[k * W2 + i] = cntB[k * W2 + i + 1] * (1 - weights[i]);
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = (1 - weights[i]) * cntB[base + i + 1];
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          const right =
            j === k - 1
              ? cntB[k * W2 + e]
              : e < L && line[e] !== FILLED
                ? (1 - weights[e]) * cntB[next + e + 1]
                : 0;
          v += right * blockProd(i, e);
        }
        cntB[base + i] = v;
      }
    }
    // fillWays per cell, via the placement loop with a difference array.
    this.waysDiff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const fBase = j * W;
      const bBase = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0
            ? cntF[s]
            : s >= 1 && line[s - 1] !== FILLED
              ? cntF[fBase + s - 1] * (1 - weights[s - 1])
              : 0;
        if (left === 0) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? cntB[k * W2 + e]
            : e < L && line[e] !== FILLED
              ? (1 - weights[e]) * cntB[bBase + e + 1]
              : 0;
        if (right === 0) continue;
        const ways = left * right * blockProd(s, e);
        this.waysDiff[s] += ways;
        this.waysDiff[e] -= ways;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.waysDiff[c];
      const fillWays = run;
      const w = weights[c];
      if (w <= 1e-9) out[c] = 0;
      else if (w >= 1 - 1e-9) out[c] = 1;
      else {
        const fw = fillWays / w;
        const ew = (total - fillWays) / (1 - w);
        // Keep messages strictly inside (0,1): a message at exactly 0 or 1
        // makes the weighted total of another line underflow to zero and
        // falsely reports a contradiction.
        const m = fw / (fw + ew);
        out[c] = m < 1e-6 ? 1e-6 : m > 1 - 1e-6 ? 1 - 1e-6 : m;
      }
    }
    return true;
  }

  marginals(line: Int8Array, clue: number[]): Float64Array | null {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const W2 = L + 2;
    const cntF = this.cntF;
    const cntB = this.cntB;
    cntF.fill(0, 0, (k + 1) * W);
    cntB.fill(0, 0, (k + 1) * W2);
    this.emptyBefore[0] = 0;
    this.filledBefore[0] = 0;
    for (let i = 0; i <= L; i++) {
      this.emptyBefore[i + 1] = this.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledBefore[i + 1] = this.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => this.emptyBefore[b] - this.emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => this.filledBefore[b] - this.filledBefore[a] === 0;
    for (let i = 0; i <= L; i++) cntF[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let v = cntF[base + i - 1] * (line[i - 1] !== FILLED ? 1 : 0);
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          v += j === 1 ? cntF[s] : s >= 1 && line[s - 1] !== FILLED ? cntF[prev + s - 1] : 0;
        }
        cntF[base + i] = v;
      }
    }
    const total = cntF[k * W + L];
    if (!(total > 0)) return null;
    for (let i = 0; i <= L; i++) cntB[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = (line[i] !== FILLED ? 1 : 0) * cntB[base + i + 1];
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          v += j === k - 1 ? cntB[k * W2 + e] : e < L && line[e] !== FILLED ? cntB[next + e + 1] : 0;
        }
        cntB[base + i] = v;
      }
    }
    this.waysDiff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const fBase = j * W;
      const bBase = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? cntF[s] : s >= 1 && line[s - 1] !== FILLED ? cntF[fBase + s - 1] : 0;
        if (left === 0) continue;
        const e = s + len;
        const right = j === k - 1 ? cntB[k * W2 + e] : e < L && line[e] !== FILLED ? cntB[bBase + e + 1] : 0;
        if (right === 0) continue;
        const ways = left * right;
        this.waysDiff[s] += ways;
        this.waysDiff[e] -= ways;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.waysDiff[c];
      this.marg[c] = run / total;
    }
    return this.marg;
  }
}

// ---------------------------------------------------------------------------
// One puzzle: propagation, probing, depth-first search, all under a work
// budget counted in line solves. Work, never the clock, bounds the search.
// ---------------------------------------------------------------------------
type PropStatus = 'solved' | 'stuck' | 'contradiction';

class Solver {
  private p: Puzzle;
  private dp = new LineDP();
  private rowBuf: Int8Array;
  private colBuf: Int8Array;
  private rowDirty: Uint8Array;
  private colDirty: Uint8Array;
  private rowStack: number[] = [];
  private colStack: number[] = [];
  private rowMsg: Float64Array;
  private colMsg: Float64Array;
  private belief: Float64Array;
  private wBuf: Float64Array;
  private msgBuf: Float64Array;
  private bpRounds: number;
  private bpDamp: number;
  private bpRefresh: number;
  // Warm-start BP: when true, messages persist across refreshes instead of
  // restarting at 0.5, so each refresh costs far fewer rounds to converge.
  // bpGrid snapshots the grid at the last BP call; cells that were known
  // then but are unknown now (backtracked) restart at 0.5.
  private bpGrid: Int8Array | null = null;
  bpWarm = false;
  workUsed = 0;
  workLimit = 0;
  workOver = false;
  nodesSinceBP = 64;
  stats = { dfsNodes: 0, decBatches: 0, decCells: 0, decFailed: 0, branches: 0, probes: 0 };

  constructor(puzzle: Puzzle, bpRounds = BP_ROUNDS, bpDamp = BP_DAMP, bpRefresh = BP_REFRESH) {
    this.p = puzzle;
    this.bpRounds = bpRounds;
    this.bpDamp = bpDamp;
    this.bpRefresh = bpRefresh;
    this.rowBuf = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.rowDirty = new Uint8Array(puzzle.height);
    this.colDirty = new Uint8Array(puzzle.width);
    this.rowMsg = new Float64Array(puzzle.width * puzzle.height);
    this.colMsg = new Float64Array(puzzle.width * puzzle.height);
    this.belief = new Float64Array(puzzle.width * puzzle.height);
    this.wBuf = new Float64Array(Math.max(puzzle.width, puzzle.height));
    this.msgBuf = new Float64Array(Math.max(puzzle.width, puzzle.height));
  }

  private lineIsClue(line: Int8Array, clue: number[]): boolean {
    return sameClue(lineClue(line), clue);
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place). When
   * dirtyRow/dirtyCol are given, only that row and column start dirty (the
   * rest was already at a fixed point); otherwise every line starts dirty.
   */
  propagate(grid: Int8Array, dirtyRow = -1, dirtyCol = -1): PropStatus {
    const { width: W, height: H, rows, cols } = this.p;
    this.rowStack.length = 0;
    this.colStack.length = 0;
    this.rowDirty.fill(0);
    this.colDirty.fill(0);
    if (dirtyRow < 0) {
      for (let y = 0; y < H; y++) {
        this.rowDirty[y] = 1;
        this.rowStack.push(y);
      }
      for (let x = 0; x < W; x++) {
        this.colDirty[x] = 1;
        this.colStack.push(x);
      }
    } else {
      this.rowDirty[dirtyRow] = 1;
      this.rowStack.push(dirtyRow);
      this.colDirty[dirtyCol] = 1;
      this.colStack.push(dirtyCol);
    }
    while (this.rowStack.length > 0 || this.colStack.length > 0) {
      while (this.rowStack.length > 0) {
        const y = this.rowStack.pop() as number;
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!this.lineIsClue(this.rowBuf, rows[y])) return 'contradiction';
          continue;
        }
        if (++this.workUsed > this.workLimit) {
          this.workOver = true;
          return 'stuck';
        }
        const r = this.dp.solve(this.rowBuf, rows[y]);
        if (!r.ok) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (r.out[x] !== this.rowBuf[x]) {
            grid[y * W + x] = r.out[x];
            if (!this.colDirty[x]) {
              this.colDirty[x] = 1;
              this.colStack.push(x);
            }
          }
        }
      }
      while (this.colStack.length > 0) {
        const x = this.colStack.pop() as number;
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!this.lineIsClue(this.colBuf, cols[x])) return 'contradiction';
          continue;
        }
        if (++this.workUsed > this.workLimit) {
          this.workOver = true;
          return 'stuck';
        }
        const r = this.dp.solve(this.colBuf, cols[x]);
        if (!r.ok) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (r.out[y] !== this.colBuf[y]) {
            grid[y * W + x] = r.out[y];
            if (!this.rowDirty[y]) {
              this.rowDirty[y] = 1;
              this.rowStack.push(y);
            }
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!sameClue(lineClue(col), cols[x])) return false;
    }
    return true;
  }

  /**
   * Loopy belief propagation on the row/column factor graph. Each line
   * factor sends every cell a message (weightedMessages, the cell's own
   * prior divided out); a cell's belief is the normalised product of its
   * row and column messages. Messages are damped and iterated until they
   * barely move. Answers false when a line has no consistent placement
   * (a contradiction) or the work budget runs out.
   */
  private runBP(grid: Int8Array, rounds: number): boolean {
    const { width: W, height: H, rows, cols } = this.p;
    if (this.bpWarm && this.bpGrid) {
      // Warm start: keep previous messages for cells still unknown; reset
      // cells that were known at the last BP but are unknown now
      // (backtracked) to 0.5; known cells to their value.
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === FILLED) { this.rowMsg[i] = 1; this.colMsg[i] = 1; this.belief[i] = 1; }
        else if (grid[i] === EMPTY) { this.rowMsg[i] = 0; this.colMsg[i] = 0; this.belief[i] = 0; }
        else if (this.bpGrid[i] !== UNKNOWN) { this.rowMsg[i] = 0.5; this.colMsg[i] = 0.5; this.belief[i] = 0.5; }
        // else: keep previous rowMsg/colMsg/belief as the starting point.
      }
    } else {
      for (let i = 0; i < grid.length; i++) {
        const v = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : 0.5;
        this.rowMsg[i] = v;
        this.colMsg[i] = v;
        this.belief[i] = v;
      }
    }
    for (let round = 0; round < rounds; round++) {
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          this.wBuf[x] = this.colMsg[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if ((this.workUsed += 4) > this.workLimit) {
          this.workOver = true;
          return false;
        }
        if (!this.dp.weightedMessages(this.rowBuf, rows[y], this.wBuf, this.msgBuf)) return false;
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] !== UNKNOWN) continue;
          const nv = this.rowMsg[y * W + x] + this.bpDamp * (this.msgBuf[x] - this.rowMsg[y * W + x]);
          // Keep messages strictly inside (0,1) so a weighted line total
          // can never underflow to exactly zero.
          const cv = nv < 1e-6 ? 1e-6 : nv > 1 - 1e-6 ? 1 - 1e-6 : nv;
          const d = Math.abs(cv - this.rowMsg[y * W + x]);
          if (d > maxChange) maxChange = d;
          this.rowMsg[y * W + x] = cv;
        }
      }
      for (let x = 0; x < W; x++) {
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          this.wBuf[y] = this.rowMsg[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if ((this.workUsed += 4) > this.workLimit) {
          this.workOver = true;
          return false;
        }
        if (!this.dp.weightedMessages(this.colBuf, cols[x], this.wBuf, this.msgBuf)) return false;
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] !== UNKNOWN) continue;
          const nv = this.colMsg[y * W + x] + this.bpDamp * (this.msgBuf[y] - this.colMsg[y * W + x]);
          const cv = nv < 1e-6 ? 1e-6 : nv > 1 - 1e-6 ? 1 - 1e-6 : nv;
          const d = Math.abs(cv - this.colMsg[y * W + x]);
          if (d > maxChange) maxChange = d;
          this.colMsg[y * W + x] = cv;
        }
      }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const a = this.rowMsg[i];
        const b = this.colMsg[i];
        this.belief[i] = (a * b) / (a * b + (1 - a) * (1 - b) + 1e-300);
      }
      if (maxChange < 0.002) break;
    }
    // Snapshot the grid for the next warm start, so it can tell which
    // cells were known at this BP call and which were backtracked since.
    if (this.bpWarm) {
      if (!this.bpGrid) this.bpGrid = new Int8Array(grid.length);
      this.bpGrid.set(grid);
    }
    return true;
  }

  private dfs(grid: Int8Array, dirtyRow: number, dirtyCol: number): Int8Array | null {
    if (this.workOver) return null;
    this.stats.dfsNodes++;
    const st = this.propagate(grid, dirtyRow, dirtyCol);
    if (st === 'solved') return grid;
    if (st !== 'stuck') return null;
    if (this.workOver) return null;
    // Belief propagation is expensive (~5k work), so it runs only
    // periodically; between refreshes the search branches on the last
    // beliefs, which stay informative for many cells. A single-cell branch
    // keeps backtracking local: when a belief is wrong, only that level is
    // undone, instead of a whole decimation batch's subtree.
    if (this.nodesSinceBP >= this.bpRefresh) {
      if (!this.runBP(grid, this.bpRounds)) {
        // Belief refresh failed: either the work budget ran out (stop) or
        // a message underflowed (keep the previous beliefs and branch
        // anyway — propagation already proved this grid consistent).
        if (this.workOver) return null;
      }
      this.nodesSinceBP = 0;
    } else {
      this.nodesSinceBP++;
    }
    // Branch on the most settled cell (belief furthest from a half), most
    // likely value first. Calibration on fresh puzzles shows extreme
    // beliefs are ~99.9% right, so the first branch is usually correct.
    let cell = -1;
    let first = FILLED;
    let bestScore = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const s = Math.abs(this.belief[i] - 0.5);
      if (s > bestScore) {
        bestScore = s;
        cell = i;
        first = this.belief[i] >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (cell < 0) return null;
    this.stats.branches++;
    const second = first === FILLED ? EMPTY : FILLED;
    for (const value of [first, second]) {
      const g = grid.slice();
      g[cell] = value;
      const r = this.dfs(g, (cell / this.p.width) | 0, cell % this.p.width);
      if (r) return r;
      if (this.workOver) return null;
    }
    return null;
  }
  /**
   * Solve under `workLimit` line solves. Returns the solved grid, or the
   * best partial grid (unknown cells left UNKNOWN) when the budget runs out.
   */
  solve(workLimit: number): { grid: Int8Array; solved: boolean } {
    this.workUsed = 0;
    this.workLimit = workLimit;
    this.workOver = false;
    this.nodesSinceBP = 64;
    const grid = new Int8Array(this.p.width * this.p.height);
    const st = this.propagate(grid);
    if (st === 'solved') return { grid, solved: true };
    if (st === 'contradiction') return { grid, solved: false };
    if (!this.workOver) {
      const found = this.dfs(grid, -1, -1);
      if (found) return { grid: found, solved: true };
    }
    return { grid, solved: false };
  }
}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance in the input directory.
// The work budget is shared across the set: each instance gets a share
// proportional to its cells, and unspent shares roll over to later instances.
// Instances are solved smallest first, so cheap ones never starve the big ones.
// ---------------------------------------------------------------------------

// Belief-propagation schedule, tuned on the practice set and fresh random
// sets: refresh every 64 search nodes, 15 rounds per refresh. Fewer rounds
// under-converge (and double wall time); more rounds over-commit to wrong
// beliefs; refreshing more often burns the budget on BP instead of search.
const BP_REFRESH = 64;
const BP_ROUNDS = 15;
const BP_DAMP = 0.5;

// Portfolio driver: pass 1 solves every instance once with the best
// average setting (BP 15 rounds, damping 0.5) under a per-instance cap,
// so one hard instance cannot burn the whole budget. Unsolved instances
// are then retried, strategy-major, with BP settings that crack puzzles
// the first setting misses (10 rounds / damping 0.5, 0.9, 1.0 — the
// high-damping settings solve several big puzzles the damped ones miss,
// e.g. fresh-set i008s). All cutoffs are counted work, never the clock,
// so two runs still write identical bytes.
const SHARE_BASE = 1000000;
const TOTAL_WORK = 1800000;
const PASS1_CAP = 200000;
const RETRY_CAP = 180000;
const RETRY_STRATEGIES: { rounds: number; damp: number; warm: boolean }[] = [
  // Diversified warm-start retries: each schedule solved a different
  // stubborn puzzle in single-instance tests (fresh0 i010 by warm 5/0.9,
  // fresh0 i009 by warm 3/1.0, fresh4 i007 by warm 5/1.0 and warm 10/0.9,
  // fresh0 i009 also by cold 10/1.0). Warm BP converges in fewer rounds,
  // so the same work budget buys far more search nodes.
  { rounds: 5, damp: 0.9, warm: true },
  { rounds: 3, damp: 1.0, warm: true },
  { rounds: 5, damp: 1.0, warm: true },
  { rounds: 10, damp: 0.9, warm: true },
  { rounds: 10, damp: 1.0, warm: false },
];

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

export { LineDP, Solver, readPuzzle };

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const debug = process.env.MAKEFUN_DEBUG === '1';
  const ids = readdirSync(I).sort();
  const puzzles: { id: string; puzzle: Puzzle }[] = [];
  for (const id of ids) {
    const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    puzzles.push({ id, puzzle });
  }
  const totalCells = puzzles.reduce((s, e) => s + e.puzzle.width * e.puzzle.height, 0);
  puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height || (a.id < b.id ? -1 : 1));
  const writeOut = (id: string, puzzle: Puzzle, grid: Int8Array): void => {
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  };
  const log = (tag: string, id: string, puzzle: Puzzle, solver: Solver, solved: boolean, limit: number): void => {
    if (!debug) return;
    const st = solver.stats;
    process.stderr.write(
      `${tag} ${id} ${puzzle.width}x${puzzle.height} ${solved ? 'solved' : 'unsolved'} work=${solver.workUsed}/${limit} nodes=${st.dfsNodes} branches=${st.branches}\n`,
    );
  };
  const solvedBy = new Map<string, boolean>();
  let rollover = 0;
  let spent = 0;
  // Pass 1: best-average setting, capped per instance.
  for (const { id, puzzle } of puzzles) {
    const cells = puzzle.width * puzzle.height;
    const share = Math.max(20000, Math.floor((SHARE_BASE * cells) / totalCells));
    const limit = Math.min(share + rollover, PASS1_CAP);
    const solver = new Solver(puzzle, 15, 0.5, 64);
    solver.bpWarm = true;
    const { grid, solved } = solver.solve(limit);
    spent += solver.workUsed;
    rollover = Math.max(0, limit - solver.workUsed);
    solvedBy.set(id, solved);
    writeOut(id, puzzle, grid);
    log('p1', id, puzzle, solver, solved, limit);
  }
  // Retries: strategy-major over the still-unsolved instances, bounded by
  // the global counted-work budget (never the clock).
  let reserve = Math.max(0, TOTAL_WORK - spent);
  for (const strat of RETRY_STRATEGIES) {
    if (reserve <= 0) break;
    for (const { id, puzzle } of puzzles) {
      if (solvedBy.get(id) || reserve <= 0) continue;
      const limit = Math.min(reserve, RETRY_CAP);
      const solver = new Solver(puzzle, strat.rounds, strat.damp, 64);
      solver.bpWarm = strat.warm;
      const { grid, solved } = solver.solve(limit);
      reserve = Math.max(0, reserve - solver.workUsed);
      spent += solver.workUsed;
      if (solved) {
        solvedBy.set(id, true);
        writeOut(id, puzzle, grid);
      }
      log(`r${strat.rounds}d${strat.damp}${strat.warm ? 'w' : 'c'}`, id, puzzle, solver, solved, limit);
    }
  }
}

const isMain =
  typeof process !== 'undefined' &&
  process.argv[1] !== undefined &&
  (process.argv[1].endsWith('/main.ts') || process.argv[1].endsWith('main.ts'));
if (isMain) main();

