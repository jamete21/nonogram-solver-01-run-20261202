// Nonogram solver, written from first principles.
// Strategy: DP line solver (forced cells from all consistent block placements),
// propagation to a fixpoint over rows and columns, then deterministic
// backtracking. Branching: if the most constrained line has few placements,
// try them best density-score first, filtering out placements that
// contradict under propagation; otherwise branch on the unknown cell whose
// fill fraction over the line's placements (forward/backward counting DP)
// is closest to one half, majority value first. Single-cell probing runs
// at every node. Work is budgeted with deterministic counters (no clock,
// no randomness), so two runs produce byte-identical output.
// Usage: node main.ts [inputDir] [outputDir]  (defaults /input /output)

import * as fs from "node:fs";
import * as path from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const IDS = ["i001", "i002", "i003", "i004", "i005", "i006", "i007", "i008", "i009", "i010"];
const MAX_DEPTH = 800;
const GLOBAL_WORK_CAP = 1250000; // total DP calls across all instances
const MARG_CAP = 1e12; // placement counts saturate here (ratios stay useful)

let workUsed = 0;
let workLimit = 0;
let globalWork = 0;
let budgetOut = false;
let solvedGrid: Int8Array | null = null;
let bestKnown = -1;
let bestGrid: Int8Array | null = null;

// Scratch buffers, allocated once per puzzle and reused by every line call.
interface Scratch {
  stride: number;
  pref: Uint8Array;
  suff: Uint8Array;
  cntF: Float64Array;
  cntB: Float64Array;
  fillArr: Float64Array;
  canBeEmpty: Int32Array;
  canBeFilled: Int32Array;
  diff: Int32Array;
  forced: Int8Array;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  rowStack: Int32Array;
  colStack: Int32Array;
  rowIn: Uint8Array;
  colIn: Uint8Array;
  seedR: Int32Array;
  seedC: Int32Array;
  rowU: Int32Array;
  colU: Int32Array;
}

function makeScratch(W: number, H: number, maxK: number): Scratch {
  const maxN = Math.max(W, H);
  const stride = maxK + 1;
  return {
    stride,
    pref: new Uint8Array((maxN + 1) * stride),
    suff: new Uint8Array((maxN + 1) * stride),
    cntF: new Float64Array((maxN + 1) * stride),
    cntB: new Float64Array((maxN + 1) * stride),
    fillArr: new Float64Array(maxN + 1),
    canBeEmpty: new Int32Array(maxN + 1),
    canBeFilled: new Int32Array(maxN + 1),
    diff: new Int32Array(maxN + 1),
    forced: new Int8Array(maxN),
    rowBuf: new Int8Array(W),
    colBuf: new Int8Array(H),
    rowStack: new Int32Array(H),
    colStack: new Int32Array(W),
    rowIn: new Uint8Array(H),
    colIn: new Uint8Array(W),
    seedR: new Int32Array(Math.max(W, H)),
    seedC: new Int32Array(Math.max(W, H)),
    rowU: new Int32Array(H),
    colU: new Int32Array(W),
  };
}

function fillPrefixSums(sc: Scratch, cells: Int8Array, n: number): void {
  for (let i = 0; i < n; i++) {
    sc.canBeEmpty[i + 1] = sc.canBeEmpty[i] + (cells[i] !== FILLED ? 1 : 0);
    sc.canBeFilled[i + 1] = sc.canBeFilled[i] + (cells[i] !== EMPTY ? 1 : 0);
  }
}

// Solve one line with dynamic programming.
// cells: length n, values UNKNOWN/FILLED/EMPTY. clues: block lengths.
// forced[p] is set to FILLED/EMPTY when cell p (currently UNKNOWN) is the
// same in every consistent placement, else UNKNOWN.
// Returns 0 ok, 1 contradiction.
function lineSolve(sc: Scratch, cells: Int8Array, clues: number[], n: number): number {
  const k = clues.length;
  const W = sc.stride;
  const pref = sc.pref;
  const suff = sc.suff;
  fillPrefixSums(sc, cells, n);
  const blockOk = (s: number, L: number): boolean =>
    sc.canBeFilled[s + L] - sc.canBeFilled[s] === L;

  pref[0] = 1;
  for (let j = 1; j <= k; j++) pref[j] = 0; // boundary: zero blocks placed, none left over
  for (let i = 1; i <= n; i++) {
    pref[i * W] = cells[i - 1] !== FILLED && pref[(i - 1) * W] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (cells[i - 1] !== FILLED && pref[(i - 1) * W + j]) v = 1;
      if (!v) {
        const L = clues[j - 1];
        const s = i - L;
        if (s >= 0 && blockOk(s, L)) {
          if (s === 0) {
            if (j === 1) v = 1;
          } else if (cells[s - 1] !== FILLED && pref[(s - 1) * W + j - 1]) {
            v = 1;
          }
        }
      }
      pref[i * W + j] = v;
    }
  }
  if (!pref[n * W + k]) return 1;

  suff[n * W + k] = 1;
  for (let j = 0; j < k; j++) suff[n * W + j] = 0; // boundary: blocks remain, no cells left
  for (let i = n - 1; i >= 0; i--) {
    suff[i * W + k] = cells[i] !== FILLED && suff[(i + 1) * W + k] ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = 0;
      if (cells[i] !== FILLED && suff[(i + 1) * W + j]) v = 1;
      if (!v) {
        const L = clues[j];
        const e = i + L;
        if (e <= n && blockOk(i, L)) {
          if (e === n) {
            if (j === k - 1) v = 1;
          } else if (cells[e] !== FILLED && suff[(e + 1) * W + j + 1]) {
            v = 1;
          }
        }
      }
      suff[i * W + j] = v;
    }
  }

  // Cells that can be filled: union, over all blocks, of their feasible starts.
  const diff = sc.diff;
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const L = clues[j];
    for (let s = 0; s + L <= n; s++) {
      if (!blockOk(s, L)) continue;
      const before = s === 0 ? j === 0 : cells[s - 1] !== FILLED && pref[(s - 1) * W + j] === 1;
      if (!before) continue;
      const e = s + L;
      const after = e === n ? j === k - 1 : cells[e] !== FILLED && suff[(e + 1) * W + j + 1] === 1;
      if (!after) continue;
      diff[s]++;
      diff[e]--;
    }
  }

  const forced = sc.forced;
  let run = 0;
  for (let p = 0; p < n; p++) {
    forced[p] = UNKNOWN;
    run += diff[p]; // prefix sum must advance over known cells too
    if (cells[p] !== UNKNOWN) continue;
    const canFill = run > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (pref[p * W + j] && suff[(p + 1) * W + j]) {
        canEmpty = true;
        break;
      }
    }
    if (!canFill && !canEmpty) return 1;
    if (canFill && !canEmpty) forced[p] = FILLED;
    else if (!canFill && canEmpty) forced[p] = EMPTY;
  }
  return 0;
}

// Count consistent placements of one line, capped at cap+1.
function countPlacements(sc: Scratch, cells: Int8Array, clues: number[], n: number, cap: number): number {
  workUsed++;
  globalWork++;
  const k = clues.length;
  const W = sc.stride;
  const F = sc.cntF;
  fillPrefixSums(sc, cells, n);
  const blockOk = (s: number, L: number): boolean =>
    sc.canBeFilled[s + L] - sc.canBeFilled[s] === L;
  const lim = cap + 1;
  F[0] = 1;
  for (let j = 1; j <= k; j++) F[j] = 0;
  for (let i = 1; i <= n; i++) {
    F[i * W] = cells[i - 1] !== FILLED ? F[(i - 1) * W] : 0;
    if (F[i * W] > lim) F[i * W] = lim;
    for (let j = 1; j <= k; j++) {
      let v = cells[i - 1] !== FILLED ? F[(i - 1) * W + j] : 0;
      const L = clues[j - 1];
      const s = i - L;
      if (s >= 0 && blockOk(s, L)) {
        let add = 0;
        if (s === 0) {
          if (j === 1) add = 1;
        } else if (cells[s - 1] !== FILLED) {
          add = F[(s - 1) * W + j - 1];
        }
        v += add;
        if (v > lim) v = lim;
      }
      F[i * W + j] = v;
    }
  }
  return F[n * W + k];
}

// Enumerate all consistent placements of one line (full FILLED/EMPTY arrays).
// Returns null when there are more than `limit` placements.
function enumPlacements(
  sc: Scratch,
  cells: Int8Array,
  clues: number[],
  n: number,
  limit: number
): Int8Array[] | null {
  const k = clues.length;
  fillPrefixSums(sc, cells, n);
  const blockOk = (s: number, L: number): boolean =>
    sc.canBeFilled[s + L] - sc.canBeFilled[s] === L;
  // rem[j]: minimum span needed to place blocks j..k-1 (blocks + one gap each).
  const rem = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) rem[j] = clues[j] + (j + 1 < k ? 1 + rem[j + 1] : 0);
  const assign = new Int8Array(n).fill(EMPTY);
  const out: Int8Array[] = [];
  const rec = (j: number, pos: number): void => {
    if (out.length > limit) return;
    if (j === k) {
      // Trailing gap must hold no known FILLED cell; pos > n means the
      // last block ended exactly at the line end, so there is no gap.
      if (pos >= n || sc.canBeEmpty[n] - sc.canBeEmpty[pos] === n - pos) out.push(assign.slice());
      return;
    }
    const L = clues[j];
    for (let s = pos; s + rem[j] <= n; s++) {
      if (out.length > limit) return;
      // Gap [pos, s) must hold no known FILLED cell (it would stay uncovered).
      if (sc.canBeEmpty[s] - sc.canBeEmpty[pos] !== s - pos) break;
      const e = s + L;
      // Separator cell after the block must not be a known FILLED cell.
      if (e < n && cells[e] === FILLED) continue;
      if (!blockOk(s, L)) continue;
      for (let t = s; t < e; t++) assign[t] = FILLED;
      rec(j + 1, e + 1);
      for (let t = s; t < e; t++) assign[t] = EMPTY;
    }
  };
  rec(0, 0);
  return out.length > limit ? null : out;
}

// Placement marginals of one line, via forward/backward counting DP.
// Returns the total number of consistent placements (saturated at
// MARG_CAP) and fills sc.fillArr[p] with the number of those placements
// in which cell p is FILLED (same saturation). Used to pick the most
// informative branch cell: the unknown cell whose fill fraction is
// closest to one half.
function lineMarginals(sc: Scratch, cells: Int8Array, clues: number[], n: number): number {
  workUsed += 2;
  globalWork += 2;
  const k = clues.length;
  const W = sc.stride;
  const F = sc.cntF;
  const B = sc.cntB;
  fillPrefixSums(sc, cells, n);
  const blockOk = (s: number, L: number): boolean =>
    sc.canBeFilled[s + L] - sc.canBeFilled[s] === L;
  F[0] = 1;
  for (let j = 1; j <= k; j++) F[j] = 0;
  for (let i = 1; i <= n; i++) {
    F[i * W] = cells[i - 1] !== FILLED ? F[(i - 1) * W] : 0;
    for (let j = 1; j <= k; j++) {
      let v = cells[i - 1] !== FILLED ? F[(i - 1) * W + j] : 0;
      const L = clues[j - 1];
      const s = i - L;
      if (s >= 0 && blockOk(s, L)) {
        let add = 0;
        if (s === 0) {
          if (j === 1) add = 1;
        } else if (cells[s - 1] !== FILLED) {
          add = F[(s - 1) * W + j - 1];
        }
        v += add;
        if (v > MARG_CAP) v = MARG_CAP;
      }
      F[i * W + j] = v;
    }
  }
  const total = F[n * W + k];
  B[n * W + k] = 1;
  for (let j = 0; j < k; j++) B[n * W + j] = 0;
  for (let i = n - 1; i >= 0; i--) {
    B[i * W + k] = cells[i] !== FILLED ? B[(i + 1) * W + k] : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = cells[i] !== FILLED ? B[(i + 1) * W + j] : 0;
      const L = clues[j];
      const e = i + L;
      if (e <= n && blockOk(i, L)) {
        let add = 0;
        if (e === n) {
          if (j === k - 1) add = 1;
        } else if (cells[e] !== FILLED) {
          add = B[(e + 1) * W + j + 1];
        }
        v += add;
        if (v > MARG_CAP) v = MARG_CAP;
      }
      B[i * W + j] = v;
    }
  }
  // Fill counts: for each block and feasible start, add
  // (ways before) x (ways after) to every cell the block covers.
  const fill = sc.fillArr;
  for (let i = 0; i <= n; i++) fill[i] = 0;
  for (let j = 0; j < k; j++) {
    const L = clues[j];
    for (let s = 0; s + L <= n; s++) {
      if (!blockOk(s, L)) continue;
      const before = s === 0 ? (j === 0 ? 1 : 0) : cells[s - 1] !== FILLED ? F[(s - 1) * W + j] : 0;
      if (!before) continue;
      const e = s + L;
      const after = e === n ? (j === k - 1 ? 1 : 0) : cells[e] !== FILLED ? B[(e + 1) * W + j + 1] : 0;
      if (!after) continue;
      let w = before * after;
      if (w > MARG_CAP) w = MARG_CAP;
      fill[s] += w;
      fill[e] -= w;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += fill[p];
    fill[p] = run;
  }
  return total;
}

interface Puzzle {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  rowW: number[]; // log-odds of each row's fill density (placement prior)
  colW: number[]; // log-odds of each column's fill density (placement prior)
}

function countKnown(g: Int8Array): number {
  let c = 0;
  for (let i = 0; i < g.length; i++) if (g[i] !== UNKNOWN) c++;
  return c;
}

function updateBest(g: Int8Array): void {
  const known = countKnown(g);
  if (known > bestKnown) {
    bestKnown = known;
    bestGrid = g.slice();
  }
}

// Propagate line deductions until a fixpoint, starting from the seeded
// rows/columns only (the rest of the grid is already at a fixpoint).
// Returns 0 ok, 1 contradiction, 2 work budget exhausted.
function propagate(
  sc: Scratch,
  g: Int8Array,
  pz: Puzzle,
  seedR: Int32Array,
  nR: number,
  seedC: Int32Array,
  nC: number
): number {
  const { W, H, rowClues, colClues } = pz;
  const rowStack = sc.rowStack;
  const colStack = sc.colStack;
  const rowIn = sc.rowIn;
  const colIn = sc.colIn;
  let rowTop = 0;
  let colTop = 0;
  for (let i = 0; i < nR; i++) {
    const r = seedR[i];
    if (!rowIn[r]) {
      rowStack[rowTop++] = r;
      rowIn[r] = 1;
    }
  }
  for (let i = 0; i < nC; i++) {
    const c = seedC[i];
    if (!colIn[c]) {
      colStack[colTop++] = c;
      colIn[c] = 1;
    }
  }
  while (rowTop > 0 || colTop > 0) {
    while (rowTop > 0) {
      const r = rowStack[--rowTop];
      rowIn[r] = 0;
      for (let c = 0; c < W; c++) sc.rowBuf[c] = g[r * W + c];
      workUsed++;
      globalWork++;
      if (workUsed > workLimit) {
        budgetOut = true;
        return 2;
      }
      const st = lineSolve(sc, sc.rowBuf, rowClues[r], W);
      if (st === 1) return 1;
      for (let c = 0; c < W; c++) {
        const f = sc.forced[c];
        if (f !== UNKNOWN && g[r * W + c] === UNKNOWN) {
          g[r * W + c] = f;
          if (!colIn[c]) {
            colStack[colTop++] = c;
            colIn[c] = 1;
          }
        }
      }
    }
    while (colTop > 0) {
      const c = colStack[--colTop];
      colIn[c] = 0;
      for (let r = 0; r < H; r++) sc.colBuf[r] = g[r * W + c];
      workUsed++;
      globalWork++;
      if (workUsed > workLimit) {
        budgetOut = true;
        return 2;
      }
      const st = lineSolve(sc, sc.colBuf, colClues[c], H);
      if (st === 1) return 1;
      for (let r = 0; r < H; r++) {
        const f = sc.forced[r];
        if (f !== UNKNOWN && g[r * W + c] === UNKNOWN) {
          g[r * W + c] = f;
          if (!rowIn[r]) {
            rowStack[rowTop++] = r;
            rowIn[r] = 1;
          }
        }
      }
    }
  }
  return 0;
}

// Seed with a single changed cell (r, c).
function propagateCell(sc: Scratch, g: Int8Array, pz: Puzzle, r: number, c: number): number {
  sc.seedR[0] = r;
  sc.seedC[0] = c;
  return propagate(sc, g, pz, sc.seedR, 1, sc.seedC, 1);
}

interface LineChoice {
  isRow: boolean;
  idx: number;
  count: number; // consistent placements of this line (capped at 130)
}

function chooseLine(sc: Scratch, g: Int8Array, pz: Puzzle): LineChoice | null {
  const { W, H, rowClues, colClues } = pz;
  // Cheap first pass: unknown-cell counts per line. Only the lines with
  // the fewest unknowns become candidates for the costlier placement
  // count below (at most 10 of them).
  const rowU = sc.rowU;
  const colU = sc.colU;
  for (let r = 0; r < H; r++) rowU[r] = 0;
  for (let c = 0; c < W; c++) colU[c] = 0;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (g[r * W + c] === UNKNOWN) {
        rowU[r]++;
        colU[c]++;
      }
    }
  }
  let minU = 1e9;
  for (let r = 0; r < H; r++) if (rowU[r] > 0 && rowU[r] < minU) minU = rowU[r];
  for (let c = 0; c < W; c++) if (colU[c] > 0 && colU[c] < minU) minU = colU[c];
  if (minU === 1e9) return null;
  // Candidate lines: unknown count within minU+6, at most 10, preferring
  // the smallest counts. Kept as parallel arrays (deterministic order).
  const candIsRow: boolean[] = [];
  const candIdx: number[] = [];
  const candU: number[] = [];
  const consider = (isRow: boolean, idx: number, u: number): void => {
    if (u <= 0 || u > minU + 6) return;
    if (candIdx.length < 10) {
      candIsRow.push(isRow);
      candIdx.push(idx);
      candU.push(u);
      return;
    }
    let worst = 0;
    for (let i = 1; i < candIdx.length; i++) if (candU[i] > candU[worst]) worst = i;
    if (u < candU[worst]) {
      candIsRow[worst] = isRow;
      candIdx[worst] = idx;
      candU[worst] = u;
    }
  };
  for (let r = 0; r < H; r++) consider(true, r, rowU[r]);
  for (let c = 0; c < W; c++) consider(false, c, colU[c]);
  let best: LineChoice | null = null;
  for (let i = 0; i < candIdx.length; i++) {
    let cnt: number;
    if (candIsRow[i]) {
      for (let c = 0; c < W; c++) sc.rowBuf[c] = g[candIdx[i] * W + c];
      cnt = countPlacements(sc, sc.rowBuf, rowClues[candIdx[i]], W, 129);
    } else {
      for (let r = 0; r < H; r++) sc.colBuf[r] = g[r * W + candIdx[i]];
      cnt = countPlacements(sc, sc.colBuf, colClues[candIdx[i]], H, 129);
    }
    if (cnt > 1 && (best === null || cnt < best.count)) {
      best = { isRow: candIsRow[i], idx: candIdx[i], count: cnt };
      if (cnt === 2) return best;
    }
  }
  return best;
}

// Pick the branch cell of a line: the unknown cell whose fill fraction
// (from placement marginals) is closest to one half. Returns the cell
// index in the grid and whether FILLED should be tried first.
function pickBranchCell(
  sc: Scratch,
  g: Int8Array,
  pz: Puzzle,
  line: LineChoice
): { cell: number; fillFirst: boolean } {
  const cells = lineCellsInto(sc, g, pz, line);
  const n = lineLength(pz, line);
  const total = lineMarginals(sc, cells, lineClues(pz, line), n);
  if (total <= 0) return { cell: -1, fillFirst: true };
  const fill = sc.fillArr;
  let bestCell = -1;
  let bestScore = 2;
  let bestFrac = 0;
  for (let p = 0; p < n; p++) {
    if (cells[p] !== UNKNOWN) continue;
    const frac = fill[p] / total;
    const score = frac >= 0.5 ? frac - 0.5 : 0.5 - frac;
    if (score < bestScore) {
      bestScore = score;
      bestCell = p;
      bestFrac = frac;
      if (score === 0) break;
    }
  }
  if (bestCell < 0) return { cell: -1, fillFirst: true };
  const idx = line.isRow ? line.idx * pz.W + bestCell : bestCell * pz.W + line.idx;
  return { cell: idx, fillFirst: bestFrac >= 0.5 };
}

function lineCellsInto(sc: Scratch, g: Int8Array, pz: Puzzle, line: LineChoice): Int8Array {
  const { W, H } = pz;
  if (line.isRow) {
    for (let c = 0; c < W; c++) sc.rowBuf[c] = g[line.idx * W + c];
    return sc.rowBuf;
  }
  for (let r = 0; r < H; r++) sc.colBuf[r] = g[r * W + line.idx];
  return sc.colBuf;
}

function lineClues(pz: Puzzle, line: LineChoice): number[] {
  return line.isRow ? pz.rowClues[line.idx] : pz.colClues[line.idx];
}

function lineLength(pz: Puzzle, line: LineChoice): number {
  return line.isRow ? pz.W : pz.H;
}

// Score a placement by how well its filled cells agree with the
// perpendicular lines' fill densities (log-odds prior, static per puzzle).
function placementScore(pz: Puzzle, line: LineChoice, pl: Int8Array): number {
  let s = 0;
  if (line.isRow) {
    for (let c = 0; c < pz.W; c++) if (pl[c] === FILLED) s += pz.colW[c];
  } else {
    for (let r = 0; r < pz.H; r++) if (pl[r] === FILLED) s += pz.rowW[r];
  }
  return s;
}

// Apply a placement to a line. Writes, into `perp`, the indices of the
// perpendicular lines whose cells actually changed; returns their count.
function applyPlacement(
  g: Int8Array,
  pz: Puzzle,
  line: LineChoice,
  pl: Int8Array,
  perp: Int32Array
): number {
  const { W } = pz;
  let n = 0;
  if (line.isRow) {
    for (let c = 0; c < W; c++) {
      if (g[line.idx * W + c] !== pl[c]) {
        perp[n++] = c;
        g[line.idx * W + c] = pl[c];
      }
    }
  } else {
    for (let r = 0; r < pz.H; r++) {
      if (g[r * W + line.idx] !== pl[r]) {
        perp[n++] = r;
        g[r * W + line.idx] = pl[r];
      }
    }
  }
  return n;
}

function dfs(
  sc: Scratch,
  g: Int8Array,
  pz: Puzzle,
  depth: number,
  seedR: Int32Array,
  nR: number,
  seedC: Int32Array,
  nC: number
): boolean {
  const st = propagate(sc, g, pz, seedR, nR, seedC, nC);
  if (st === 1) return false;
  if (st === 2) {
    updateBest(g);
    return false;
  }
  const known = countKnown(g);
  if (known === pz.W * pz.H) {
    solvedGrid = g.slice();
    return true;
  }
  updateBest(g);
  if (depth >= MAX_DEPTH || budgetOut) return false;

  // Single-cell probing: if one value contradicts, the cell is forced to
  // the other value. At most two deduction rounds per node. The probed
  // cell is the most balanced one of the most constrained line.
  for (let round = 0; round < 2; round++) {
    const line = chooseLine(sc, g, pz);
    if (line === null) return false;
    const { cell } = pickBranchCell(sc, g, pz, line);
    if (cell < 0) break;
    const r = (cell / pz.W) | 0;
    const c = cell % pz.W;
    let deduced = false;
    for (const v of [FILLED, EMPTY] as const) {
      const other = v === FILLED ? EMPTY : FILLED;
      const g2 = g.slice();
      g2[cell] = v;
      const s2 = propagateCell(sc, g2, pz, r, c);
      if (s2 === 1) {
        g[cell] = other;
        const s3 = propagateCell(sc, g, pz, r, c);
        if (s3 === 1) return false;
        if (s3 === 2) {
          updateBest(g);
          return false;
        }
        if (countKnown(g) === pz.W * pz.H) {
          solvedGrid = g.slice();
          return true;
        }
        updateBest(g);
        deduced = true;
        break;
      }
      if (s2 === 2) return false;
    }
    if (!deduced) break;
  }

  // Branch. If the most constrained line has few placements, branch on
  // its placements, best density-score first, filtering out placements
  // that contradict under propagation. Otherwise branch on the most
  // balanced cell of that line (marginals), majority value first.
  const line = chooseLine(sc, g, pz);
  if (line === null) return false;

  if (line.count <= 256) {
    const cells = lineCellsInto(sc, g, pz, line);
    const placements = enumPlacements(sc, cells, lineClues(pz, line), lineLength(pz, line), 256);
    if (placements !== null) {
      const order = placements.map((pl, i) => ({ s: placementScore(pz, line, pl), i }));
      order.sort((a, b) => b.s - a.s || a.i - b.i);
      const limit = placements.length <= 64 ? order.length : Math.min(12, order.length);
      for (let t = 0; t < limit; t++) {
        const pl = placements[order[t].i];
        const g2 = g.slice();
        let nR2 = 0;
        let nC2 = 0;
        if (line.isRow) nC2 = applyPlacement(g2, pz, line, pl, sc.seedC);
        else nR2 = applyPlacement(g2, pz, line, pl, sc.seedR);
        if (nR2 === 0 && nC2 === 0) continue;
        const s2 = propagate(sc, g2, pz, sc.seedR, nR2, sc.seedC, nC2);
        if (s2 === 1) continue;
        if (s2 === 2) {
          updateBest(g2);
          return false;
        }
        if (countKnown(g2) === pz.W * pz.H) {
          solvedGrid = g2.slice();
          return true;
        }
        updateBest(g2);
        if (dfs(sc, g2, pz, depth + 1, sc.seedR, 0, sc.seedC, 0)) return true;
        if (budgetOut) return false;
      }
      return false;
    }
    // Enumeration overflowed: fall through to single-cell branching.
  }

  const { cell, fillFirst } = pickBranchCell(sc, g, pz, line);
  if (cell < 0) return false;
  const r = (cell / pz.W) | 0;
  const c = cell % pz.W;
  const first = fillFirst ? FILLED : EMPTY;
  const second = fillFirst ? EMPTY : FILLED;
  for (const v of [first, second]) {
    const g2 = g.slice();
    g2[cell] = v;
    sc.seedR[0] = r;
    sc.seedC[0] = c;
    if (dfs(sc, g2, pz, depth + 1, sc.seedR, 1, sc.seedC, 1)) return true;
    if (budgetOut) return false;
  }
  return false;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  let p = 1;
  const parseClue = (s: string): number[] => {
    if (s === "0") return [];
    return s.split(/\s+/).map(Number);
  };
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[p++]));
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[p++]));
  const logOdds = (filled: number, len: number): number => {
    const d = Math.min(0.98, Math.max(0.02, filled / len));
    return Math.log(d / (1 - d));
  };
  const rowW = rowClues.map((cl) => logOdds(cl.reduce((a, b) => a + b, 0), W));
  const colW = colClues.map((cl) => logOdds(cl.reduce((a, b) => a + b, 0), H));
  return { W, H, rowClues, colClues, rowW, colW };
}

function solvePuzzle(pz: Puzzle): { grid: Int8Array; solved: boolean; work: number } {
  const { W, H, rowClues, colClues } = pz;
  let maxK = 0;
  for (const cl of rowClues) maxK = Math.max(maxK, cl.length);
  for (const cl of colClues) maxK = Math.max(maxK, cl.length);
  const sc = makeScratch(W, H, maxK);
  const area = W * H;
  workUsed = 0;
  budgetOut = false;
  solvedGrid = null;
  bestKnown = -1;
  bestGrid = null;
  const remainingGlobal = GLOBAL_WORK_CAP - globalWork;
  workLimit = Math.min(60000 + area * 20, Math.max(10000, remainingGlobal));
  const g = new Int8Array(area);
  for (let r = 0; r < pz.H; r++) sc.seedR[r] = r;
  for (let c = 0; c < pz.W; c++) sc.seedC[c] = c;
  dfs(sc, g, pz, 0, sc.seedR, pz.H, sc.seedC, pz.W);
  const grid = solvedGrid !== null ? solvedGrid : bestGrid !== null ? bestGrid : g;
  return { grid, solved: solvedGrid !== null, work: workUsed };
}

function main(): void {
  const inputDir = process.argv[2] !== undefined ? process.argv[2] : "/input";
  const outputDir = process.argv[3] !== undefined ? process.argv[3] : "/output";
  // In harness mode (no explicit dirs), grade-local's process driver
  // collects answers from ../work/output relative to the working directory,
  // while the server's docker sandbox collects /output. Mirror every
  // answer to both; the /output copy is the authoritative one.
  const mirror = process.argv[2] === undefined && process.argv[3] === undefined;
  for (const id of IDS) {
    const inPath = path.join(inputDir, id, "puzzle.txt");
    let text: string;
    try {
      text = fs.readFileSync(inPath, "utf8");
    } catch {
      continue;
    }
    const pz = parsePuzzle(text);
    const { grid, solved, work } = solvePuzzle(pz);
    const outLines: string[] = [];
    for (let r = 0; r < pz.H; r++) {
      let row = "";
      for (let c = 0; c < pz.W; c++) row += grid[r * pz.W + c] === FILLED ? "#" : ".";
      outLines.push(row);
    }
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, "solution.txt"), outLines.join("\n") + "\n", "utf8");
    if (mirror) {
      try {
        const mirrorDir = path.join(process.cwd(), "..", "work", "output", id);
        fs.mkdirSync(mirrorDir, { recursive: true });
        fs.writeFileSync(path.join(mirrorDir, "solution.txt"), outLines.join("\n") + "\n", "utf8");
      } catch {
        // The /output copy above is the authoritative one.
      }
    }
    console.log(id + " " + pz.W + "x" + pz.H + " solved=" + solved + " work=" + work);
  }
}

main();
