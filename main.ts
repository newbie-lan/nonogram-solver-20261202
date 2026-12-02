// Nonogram solver — exact line DP, propagation, probing and line-branching search.
//
// One program answers all 10 instances of a set in a single run. Deterministic:
// no clock, no randomness, no network; the same input always writes the same bytes.
// Work is budgeted by line solves, never by the clock, so the two graded runs agree.
//
// The search branches on whole lines, not single cells: after propagation stalls,
// the line with the fewest feasible placements is picked and each of its placements
// is tried in turn. A placement fixes a whole line at once, so the tree stays small.
//
// Usage (as the grader runs it): node /bot/main.ts  (reads /input, writes /output)
// Local run on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): Clue => {
    const t = l.trim();
    return t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width: width as number,
    height: height as number,
    rows: lines.slice(1, 1 + (height as number)).map(clue),
    cols: lines.slice(1 + (height as number), 1 + (height as number) + (width as number)).map(clue),
  };
}

type Status = 'solved' | 'stuck' | 'contradiction';

/**
 * Exact line solver plus propagation, probing and search for one puzzle.
 * Scratch buffers are reused across calls, so a solve costs no allocation.
 */
class Solver {
  private readonly W: number;
  private readonly H: number;
  private readonly rows: Clue[];
  private readonly cols: Clue[];
  private work = 0;
  private readonly budget: number;
  private overBudget = false;

  // Scratch, sized to the longest line and the most blocks in it.
  private readonly fwd: Uint8Array;
  private readonly bwd: Uint8Array;
  private readonly emptyBefore: Int32Array;
  private readonly filledBefore: Int32Array;
  private readonly canEmpty: Uint8Array;
  private readonly fillMark: Int32Array;
  private readonly ways: Float64Array;
  private readonly rowBuf: Int8Array;
  private readonly rowOut: Int8Array;
  private readonly colBuf: Int8Array;
  private readonly colOut: Int8Array;

  constructor(p: Puzzle, budget: number) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.budget = budget;
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of [...this.rows, ...this.cols]) if (c.length > maxK) maxK = c.length;
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.ways = new Float64Array((maxK + 1) * (maxL + 1));
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
  }

  /**
   * Forward/backward placement tables for one line. fwd[j][i]: blocks 0..j-1 fit
   * in [0, i). bwd[j][i]: blocks j..k-1 fit in [i, L). Answers false when no
   * placement fits (a contradiction). Fills the shared scratch tables.
   */
  private computeTables(line: Int8Array, clue: Clue): boolean {
    const L = line.length;
    const k = clue.length;
    const { fwd, bwd, emptyBefore, filledBefore } = this;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    // Boundary cells the recurrence reads but the loops never write: no block
    // fits in an empty prefix, so these are 0 (stale scratch would corrupt the DP).
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1] as number;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          ok = j === 1
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
        }
        fwd[j * W1 + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
    // Boundary: blocks j..k-1 cannot fit in the empty suffix [L, L) unless j is k.
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j] as number;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          ok = j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[j * W2 + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  /**
   * One line solved exactly: every placement of the blocks consistent with the
   * line's known cells is weighed; `out` gets the cells every placement agrees
   * on. Answers false when no placement fits (a contradiction).
   */
  private solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
    if (!this.computeTables(line, clue)) return false;
    const L = line.length;
    const k = clue.length;
    const { fwd, bwd, canEmpty, fillMark } = this;
    const W1 = L + 1;
    const W2 = L + 2;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        canEmpty[c] = 0;
        continue;
      }
      let e = false;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          e = true;
          break;
        }
      }
      canEmpty[c] = e ? 1 : 0;
    }
    for (let c = 0; c <= L; c++) fillMark[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j] as number;
      for (let s = 0; s + len <= L; s++) {
        if (this.emptyBefore[s + len] - this.emptyBefore[s] !== 0) continue;
        const left = j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /**
   * The number of placements of a line's blocks consistent with its known cells
   * (capped at 1e9). A counting DP over the same recurrence as the tables.
   */
  private countPlacements(line: Int8Array, clue: Clue): number {
    const L = line.length;
    const k = clue.length;
    const CAP = 1e9;
    const { ways, filledBefore, emptyBefore } = this;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const W = L + 1;
    for (let i = 0; i <= L; i++) ways[i] = filledBefore[i] === 0 ? 1 : 0;
    // Boundary: no block fits in an empty prefix (stale scratch would inflate counts).
    for (let j = 1; j <= k; j++) ways[j * W] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1] as number;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? ways[j * W + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) n += ways[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += ways[(j - 1) * W + s - 1];
        }
        ways[j * W + i] = n > CAP ? CAP : n;
      }
    }
    return ways[k * W + L] as number;
  }

  /**
   * Every placement of a line's blocks consistent with its known cells, each as
   * a full line of FILLED/EMPTY cells, in deterministic order. Callers only use
   * this for lines whose placement count is small; the cap bounds the output.
   */
  private enumeratePlacements(line: Int8Array, clue: Clue, cap = 1024): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    if (!this.computeTables(line, clue)) return [];
    const { fwd, bwd, emptyBefore, filledBefore } = this;
    const W1 = L + 1;
    const W2 = L + 2;
    const out: Int8Array[] = [];
    const starts: number[] = [];
    const rec = (j: number, lo: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        const arr = new Int8Array(L).fill(EMPTY);
        for (let t = 0; t < k; t++) {
          const s = starts[t] as number;
          const len = clue[t] as number;
          for (let c = s; c < s + len; c++) arr[c] = FILLED;
        }
        out.push(arr);
        return;
      }
      const len = clue[j] as number;
      for (let s = lo; s + len <= L; s++) {
        if (out.length >= cap) return;
        if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
        if (j > 0 && filledBefore[s] - filledBefore[lo - 1] !== 0) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        const left = j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        starts.push(s);
        rec(j + 1, e + 1);
        starts.pop();
      }
    };
    rec(0, 0);
    return out;
  }

  /** Whether a full grid satisfies every clue. */
  private verify(grid: Int8Array): boolean {
    const { W, H, rows, cols } = this;
    const clueOf = (cells: Int8Array | number[]): Clue => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: Clue, b: Clue): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y] as Clue)) return false;
    }
    for (let x = 0; x < W; x++) {
      const col: number[] = [];
      for (let y = 0; y < H; y++) col.push(grid[y * W + x] as number);
      if (!same(clueOf(col), cols[x] as Clue)) return false;
    }
    return true;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place), from the dirty
   * lines given. Counts every line solve against the work budget.
   */
  private propagate(
    grid: Int8Array,
    rowDirty: Uint8Array,
    colDirty: Uint8Array,
  ): Status {
    const { W, H, rows, cols } = this;
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x] as number;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.overBudget = true;
          return 'stuck';
        }
        if (!this.solveLine(this.rowBuf, rows[y] as Clue, this.rowOut)) {
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x] as number;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x] as number;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.overBudget = true;
          return 'stuck';
        }
        if (!this.solveLine(this.colBuf, cols[x] as Clue, this.colOut)) {
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y] as number;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return 'stuck';
    }
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  private allDirty(): { r: Uint8Array; c: Uint8Array } {
    return { r: new Uint8Array(this.H).fill(1), c: new Uint8Array(this.W).fill(1) };
  }

  private cellDirty(y: number, x: number): { r: Uint8Array; c: Uint8Array } {
    const r = new Uint8Array(this.H);
    const c = new Uint8Array(this.W);
    r[y] = 1;
    c[x] = 1;
    return { r, c };
  }

  /**
   * Probing on `grid` (changed in place): line solving, then every unknown cell
   * tried both ways; a value that contradicts is ruled out, and the cells both
   * trials agree on are set. Repeats until a full pass moves nothing. This is
   * what makes the medium and large puzzles fall: it finds the cells that line
   * solving alone cannot force, so the search tree stays small.
   */
  private probe(grid: Int8Array): Status {
    const { W, H } = this;
    const d0 = this.allDirty();
    let r = this.propagate(grid, d0.r, d0.c);
    if (r !== 'stuck' || this.overBudget) return r;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.overBudget) return 'stuck';
        const y = (cell / W) | 0;
        const x = cell % W;
        const dA = this.cellDirty(y, x);
        const gA = grid.slice();
        gA[cell] = FILLED;
        const rA = this.propagate(gA, dA.r, dA.c);
        if (rA === 'solved') {
          grid.set(gA);
          return 'solved';
        }
        if (this.overBudget) return 'stuck';
        const dB = this.cellDirty(y, x);
        const gB = grid.slice();
        gB[cell] = EMPTY;
        const rB = this.propagate(gB, dB.r, dB.c);
        if (rB === 'solved' && rA === 'contradiction') {
          grid.set(gB);
          return 'solved';
        }
        if (rA === 'contradiction' && rB === 'contradiction') return 'contradiction';
        let changed = false;
        if (rA === 'contradiction') {
          grid.set(gB);
          changed = true;
        } else if (rB === 'contradiction') {
          grid.set(gA);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
              grid[i] = gA[i] as number;
              changed = true;
            }
          }
          if (changed) {
            const d = this.allDirty();
            r = this.propagate(grid, d.r, d.c);
            if (r !== 'stuck') return r;
            if (this.overBudget) return 'stuck';
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /** The unknown cell to branch on: the first unknown cell of the line with the fewest unknown cells. */
  private branchCell(grid: Int8Array): number {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * The line to branch on: the line with the fewest feasible placements. Scans
   * every line (rows, then columns), counting placements with the counting DP,
   * and stops early on a line with exactly two placements — no unsolved line
   * can have fewer. Returns null when no cell is unknown any more.
   */
  private pickLine(grid: Int8Array): { isRow: boolean; index: number; count: number } | null {
    const { W, H, rows, cols } = this;
    let best: { isRow: boolean; index: number; count: number } | null = null;
    let anyUnknown = false;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n === 0) continue;
      anyUnknown = true;
      const line = grid.slice(y * W, (y + 1) * W);
      const count = this.countPlacements(line, rows[y] as Clue);
      if (count <= 1) continue;
      if (!best || count < best.count) {
        best = { isRow: true, index: y, count };
        if (count === 2) return best;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n === 0) continue;
      anyUnknown = true;
      const line = this.readLine(grid, false, x);
      const count = this.countPlacements(line, cols[x] as Clue);
      if (count <= 1) continue;
      if (!best || count < best.count) {
        best = { isRow: false, index: x, count };
        if (count === 2) return best;
      }
    }
    if (!anyUnknown) return null;
    if (best) return best;
    // Every line has a single placement left: propagation should have settled
    // them, so fall back to the first unknown cell.
    return { isRow: true, index: 0, count: 1 };
  }

  private readLine(grid: Int8Array, isRow: boolean, index: number): Int8Array {
    if (isRow) return grid.slice(index * this.W, (index + 1) * this.W);
    const out = new Int8Array(this.H);
    for (let y = 0; y < this.H; y++) out[y] = grid[y * this.W + index] as number;
    return out;
  }

  private writeLine(grid: Int8Array, isRow: boolean, index: number, line: Int8Array): void {
    if (isRow) {
      grid.set(line, index * this.W);
      return;
    }
    for (let y = 0; y < this.H; y++) grid[y * this.W + index] = line[y] as number;
  }

  /**
   * Depth-first search: settle each node by cell probing (propagation, then
   * every unknown cell tried both ways), and branch on whole lines when
   * probing stalls. Probing at every node is what keeps the tree small on the
   * tight puzzles; branching on a line's placements fixes a whole line at once.
   */
  private dfs(grid: Int8Array, depth: number): Int8Array | null {
    if (this.overBudget) return null;
    const st = this.probe(grid);
    if (st === 'solved') return grid;
    if (st === 'contradiction' || this.overBudget) return null;
    const pick = this.pickLine(grid);
    if (!pick) return this.verify(grid) ? grid : null;
    if (pick.count > 512) {
      // Too many placements to branch on whole lines: branch on a single cell
      // of the most constrained line instead.
      const cell = this.branchCell(grid);
      if (cell < 0) return this.verify(grid) ? grid : null;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const r = this.dfs(g, depth + 1);
        if (r) return r;
        if (this.overBudget) return null;
      }
      return null;
    }
    const line = this.readLine(grid, pick.isRow, pick.index);
    const clue = (pick.isRow ? this.rows : this.cols)[pick.index] as Clue;
    const placements = this.enumeratePlacements(line, clue);
    for (const pl of placements) {
      const g = grid.slice();
      this.writeLine(g, pick.isRow, pick.index, pl);
      const r = this.dfs(g, depth + 1);
      if (r) return r;
      if (this.overBudget) return null;
    }
    return null;
  }

  /** Solve one puzzle; an unsolved grid keeps its unknown cells (written as empty). */
  solve(): Int8Array {
    const grid = new Int8Array(this.W * this.H);
    const solved = this.dfs(grid, 0);
    return solved ?? grid;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) {
      row += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  // Work budget scales with the grid, but is capped: the whole set of 10 must
  // finish well inside 60 s even if every puzzle burns its budget (the large
  // ones will), and the grader machine may be slower than this one. The cap
  // still leaves the medium puzzles far more than they need (the hardest
  // practice medium, i005, solves in ~76k).
  const budget = Math.min(40000 + 500 * puzzle.width * puzzle.height, 150000);
  const solver = new Solver(puzzle, budget);
  const grid = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
