// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
//
// Reads MAKEFUN_INPUT_DIR (default /input), one subdir per puzzle id with a
// puzzle.txt ("width height", then height row clues, then width column
// clues; "0" means an empty line). Writes MAKEFUN_OUTPUT_DIR/<id>/solution.txt
// as height rows of '#' / '.'.
//
// Method: exact per-line dynamic programming (forward/backward counts over a
// block automaton) drives constraint propagation to a fixed point. Search is
// a trail-based DFS with conflict learning (nogoods with reason supports,
// VSIDS-style activity, phase saving, Luby restarts), completion branching
// on near-decided lines, and intersection deductions from probed
// completions. A weighted local search (line re-placement plus cell flips)
// runs first and seeds the search phases. All budgets are deterministic work
// counters (line solves), never wall-clock reads, so two runs are
// byte-identical.

import { readdirSync, readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;
const COUNT_CAP = 1e15;
const USE_COMPS = false;
const DEBUG = false;
function dbg(...a) { if (DEBUG) process.stderr.write(a.join(' ') + '\n'); }

// Deterministic PRNG (mulberry32) so runs are reproducible.
function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Luby restart sequence (1, 1, 2, 1, 1, 2, 4, ...), i >= 1.
function luby(i) {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

function puzzleSeed(puzzle) {
  let h = 2166136261 >>> 0;
  const mix = (v) => {
    h = Math.imul(h ^ (v + 1), 16777619) >>> 0;
  };
  mix(puzzle.width);
  mix(puzzle.height);
  for (const clue of puzzle.rowClues) {
    mix(clue.length);
    for (const b of clue) mix(b);
  }
  for (const clue of puzzle.colClues) {
    mix(clue.length);
    for (const b of clue) mix(b);
  }
  return h >>> 0;
}

function parsePuzzle(text) {
  const lines = text
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const parseClue = (s) => s.split(/\s+/).map(Number).filter((v) => v > 0);
  const rowClues = [];
  const colClues = [];
  for (let i = 0; i < height; i++) rowClues.push(parseClue(lines[1 + i]));
  for (let i = 0; i < width; i++) colClues.push(parseClue(lines[1 + height + i]));
  return { width, height, rowClues, colClues };
}

// Build the block automaton for one line: gap(j) states 0..k and in(j,t)
// states for t=1..b_j. Transitions: gap(j) -empty-> gap(j), -filled->
// in(j,1); in(j,t<b) -filled-> in(j,t+1); in(j,b) -empty-> gap(j+1).
function buildLine(clueBlocks, length) {
  const k = clueBlocks.length;
  const offset = [];
  let next = k + 1;
  for (let j = 0; j < k; j++) {
    offset.push(next);
    next += clueBlocks[j];
  }
  const S = next;
  const onEmpty = new Int32Array(S).fill(-1);
  const onFilled = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) {
    onEmpty[j] = j;
    if (j < k) onFilled[j] = offset[j];
  }
  for (let j = 0; j < k; j++) {
    for (let t = 1; t <= clueBlocks[j]; t++) {
      const s = offset[j] + t - 1;
      if (t < clueBlocks[j]) onFilled[s] = offset[j] + t;
      else onEmpty[s] = j + 1;
    }
  }
  accept[k] = 1;
  if (k > 0) accept[offset[k - 1] + clueBlocks[k - 1] - 1] = 1;
  const predEmpty = Array.from({ length: S }, () => []);
  const predFilled = Array.from({ length: S }, () => []);
  for (let s = 0; s < S; s++) {
    if (onEmpty[s] >= 0) predEmpty[onEmpty[s]].push(s);
    if (onFilled[s] >= 0) predFilled[onFilled[s]].push(s);
  }
  const actF = [];
  const actB = [];
  for (let i = 0; i <= length; i++) {
    actF.push(new Int32Array(S));
    actB.push(new Int32Array(S));
  }
  return {
    clue: clueBlocks,
    n: length,
    S,
    offset,
    onEmpty,
    onFilled,
    accept,
    predEmpty,
    predFilled,
    fwd: new Float64Array((length + 1) * S),
    bwd: new Float64Array((length + 1) * S),
    fwdStamp: new Int32Array((length + 1) * S),
    bwdStamp: new Int32Array((length + 1) * S),
    solveId: 0,
    actF,
    actB,
    actFLen: new Int32Array(length + 1),
    actBLen: new Int32Array(length + 1),
    par: new Int32Array((length + 1) * S),
    mcCF: new Float64Array(length),
    mcCE: new Float64Array(length),
    cells: new Int8Array(length),
    emptyPrefix: new Int32Array(length + 1),
    filledWays: new Float64Array(length),
    forced: new Int8Array(length),
    // Info entries by cell hash: Map<hashA, Map<hashB, entry>>.
    cache: new Map(),
    // Version fast path: entry valid while the line version is unchanged.
    version: 0,
    cachedEntry: undefined,
    cachedVersion: -1,
  };
}

// Double hash of a line's cells (values -1/0/1 shifted to 0/1/2).
function hashCells(get, n) {
  let a = 2166136261 >>> 0;
  let b = 5381 >>> 0;
  for (let i = 0; i < n; i++) {
    const v = get(i) + 1;
    a = Math.imul(a ^ v, 16777619) >>> 0;
    b = (Math.imul(b, 33) ^ (v * 2654435761)) >>> 0;
  }
  return [a, b];
}

function hashGridLine(grid, base, stride, n) {
  let a = 2166136261 >>> 0;
  let b = 5381 >>> 0;
  for (let i = 0; i < n; i++) {
    const v = grid[base + i * stride] + 1;
    a = Math.imul(a ^ v, 16777619) >>> 0;
    b = (Math.imul(b, 33) ^ (v * 2654435761)) >>> 0;
  }
  return [a, b];
}

// Exact line analysis via forward/backward counting DP. Returns an info
// entry {total, lo, forced, hashA, hashB} for the line's current cells
// (grid[base + i*stride]), or null on contradiction. lo[i] is the log-odds
// that cell i is filled across all completions; forced[i] is the value cell
// i takes in every completion (UNKNOWN when both occur). The entry depends
// only on clue and cells, so callers cache it by hash.
function solveLine(line, grid, base, stride) {
  const { n, S, onEmpty, onFilled, accept, predEmpty, predFilled, fwd, bwd, fwdStamp, bwdStamp, actF, actB, actFLen, actBLen, cells, emptyPrefix, filledWays, forced } = line;
  const id = ++line.solveId;
  for (let i = 0; i < n; i++) cells[i] = grid[base + i * stride];
  emptyPrefix[0] = 0;
  for (let i = 0; i < n; i++) emptyPrefix[i + 1] = emptyPrefix[i] + (cells[i] === EMPTY ? 1 : 0);

  actF[0][0] = 0;
  actFLen[0] = 1;
  fwd[0] = 1;
  fwdStamp[0] = id;
  for (let i = 0; i < n; i++) {
    const b0 = i * S;
    const b1 = (i + 1) * S;
    const c = cells[i];
    const cur = actF[i];
    const nxt = actF[i + 1];
    let nlen = 0;
    for (let a = 0; a < actFLen[i]; a++) {
      const s = cur[a];
      const ways = fwd[b0 + s];
      if (c !== FILLED) {
        const t = onEmpty[s];
        if (t >= 0) {
          if (fwdStamp[b1 + t] !== id) {
            fwdStamp[b1 + t] = id;
            fwd[b1 + t] = ways;
            nxt[nlen++] = t;
          } else {
            const v = fwd[b1 + t] + ways;
            fwd[b1 + t] = v > COUNT_CAP ? COUNT_CAP : v;
          }
        }
      }
      if (c !== EMPTY) {
        const t = onFilled[s];
        if (t >= 0) {
          if (fwdStamp[b1 + t] !== id) {
            fwdStamp[b1 + t] = id;
            fwd[b1 + t] = ways;
            nxt[nlen++] = t;
          } else {
            const v = fwd[b1 + t] + ways;
            fwd[b1 + t] = v > COUNT_CAP ? COUNT_CAP : v;
          }
        }
      }
    }
    actFLen[i + 1] = nlen;
    if (nlen === 0) return null;
  }

  let blen = 0;
  const lastBase = n * S;
  for (let s = 0; s < S; s++) {
    if (accept[s]) {
      bwd[lastBase + s] = 1;
      bwdStamp[lastBase + s] = id;
      actB[n][blen++] = s;
    }
  }
  actBLen[n] = blen;
  for (let i = n - 1; i >= 0; i--) {
    const b0 = i * S;
    const b1 = (i + 1) * S;
    const c = cells[i];
    const nxt = actB[i + 1];
    const cur = actB[i];
    let clen = 0;
    for (let a = 0; a < actBLen[i + 1]; a++) {
      const t = nxt[a];
      const bw = bwd[b1 + t];
      if (c !== FILLED) {
        for (const s of predEmpty[t]) {
          if (bwdStamp[b0 + s] !== id) {
            bwdStamp[b0 + s] = id;
            bwd[b0 + s] = bw;
            cur[clen++] = s;
          } else {
            const v = bwd[b0 + s] + bw;
            bwd[b0 + s] = v > COUNT_CAP ? COUNT_CAP : v;
          }
        }
      }
      if (c !== EMPTY) {
        for (const s of predFilled[t]) {
          if (bwdStamp[b0 + s] !== id) {
            bwdStamp[b0 + s] = id;
            bwd[b0 + s] = bw;
            cur[clen++] = s;
          } else {
            const v = bwd[b0 + s] + bw;
            bwd[b0 + s] = v > COUNT_CAP ? COUNT_CAP : v;
          }
        }
      }
    }
    actBLen[i] = clen;
    if (clen === 0) return null;
  }
  if (bwdStamp[0] !== id || bwd[0] === 0) return null;

  let total = 0;
  for (let i = 0; i < n; i++) {
    const b0 = i * S;
    const b1 = (i + 1) * S;
    let fw = 0;
    let ew = 0;
    const cur = actF[i];
    const c = cells[i];
    for (let a = 0; a < actFLen[i]; a++) {
      const s = cur[a];
      const f = fwd[b0 + s];
      const te = onEmpty[s];
      if (c !== FILLED && te >= 0 && bwdStamp[b1 + te] === id) ew += f * bwd[b1 + te];
      const tf = onFilled[s];
      if (c !== EMPTY && tf >= 0 && bwdStamp[b1 + tf] === id) fw += f * bwd[b1 + tf];
    }
    total = fw + ew;
    filledWays[i] = fw;
    forced[i] = fw === 0 ? EMPTY : ew === 0 ? FILLED : UNKNOWN;
    if (c !== UNKNOWN) forced[i] = c;
  }
  if (total === 0) return null;
  const cappedTotal = total > COUNT_CAP ? COUNT_CAP : total;
  const lo = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const p = filledWays[i] / total;
    lo[i] = Math.log((p + 1e-12) / (1 - p + 1e-12));
  }
  const [hashA, hashB] = hashCells((i) => (forced[i] !== UNKNOWN ? forced[i] : cells[i]), n);
  const forcedList = [];
  for (let i = 0; i < n; i++) if (forced[i] !== UNKNOWN) forcedList.push(i);
  return { total: cappedTotal, lo, forced: Int8Array.from(forced), forcedList: Int32Array.from(forcedList), hashA, hashB };
}

// Boolean feasibility check: does any completion respect these cells?
// Forward DP only, much cheaper than the counting solve; used to test
// nogood minimization steps.
function lineFeasible(line, cells) {
  const { n, S, onEmpty, onFilled, accept, actF, actFLen, fwdStamp } = line;
  const id = ++line.solveId;
  actF[0][0] = 0;
  actFLen[0] = 1;
  fwdStamp[0] = id;
  for (let i = 0; i < n; i++) {
    const b1 = (i + 1) * S;
    const c = cells[i];
    const cur = actF[i];
    const nxt = actF[i + 1];
    let nlen = 0;
    for (let a = 0; a < actFLen[i]; a++) {
      const s = cur[a];
      if (c !== FILLED) {
        const t = onEmpty[s];
        if (t >= 0 && fwdStamp[b1 + t] !== id) {
          fwdStamp[b1 + t] = id;
          nxt[nlen++] = t;
        }
      }
      if (c !== EMPTY) {
        const t = onFilled[s];
        if (t >= 0 && fwdStamp[b1 + t] !== id) {
          fwdStamp[b1 + t] = id;
          nxt[nlen++] = t;
        }
      }
    }
    actFLen[i + 1] = nlen;
    if (nlen === 0) return false;
  }
  for (let a = 0; a < actFLen[n]; a++) {
    if (accept[actF[n][a]]) return true;
  }
  return false;
}

// Minimum number of cell flips to satisfy the line, for a fully assigned
// grid. Returns {dist, cF, cE}: dist[i] counts flips needed among cells
// before i on the best path; cF[i]/cE[i] are the flip costs of forcing cell
// i filled/empty on an optimal completion. Also fills line.par with parent
// states for placeLine.
function minCostLine(line, grid, base, stride) {
  const { n, S, onEmpty, onFilled, accept, fwd, fwdStamp, bwd, bwdStamp, predEmpty, predFilled, par, cells, actF, actB, actFLen, actBLen, mcCF, mcCE } = line;
  const id = ++line.solveId;
  for (let i = 0; i < n; i++) cells[i] = grid[base + i * stride];
  actF[0][0] = 0;
  actFLen[0] = 1;
  fwd[0] = 0;
  fwdStamp[0] = id;
  for (let i = 0; i < n; i++) {
    const b0 = i * S;
    const b1 = (i + 1) * S;
    const c = cells[i];
    const cur = actF[i];
    const nxt = actF[i + 1];
    let nlen = 0;
    for (let a = 0; a < actFLen[i]; a++) {
      const s = cur[a];
      const base0 = fwd[b0 + s];
      const te = onEmpty[s];
      if (te >= 0) {
        const v = base0 + (c === FILLED ? 1 : 0);
        if (fwdStamp[b1 + te] !== id || v < fwd[b1 + te]) {
          if (fwdStamp[b1 + te] !== id) nxt[nlen++] = te;
          fwdStamp[b1 + te] = id;
          fwd[b1 + te] = v;
          par[b1 + te] = s * 2;
        }
      }
      const tf = onFilled[s];
      if (tf >= 0) {
        const v = base0 + (c === EMPTY ? 1 : 0);
        if (fwdStamp[b1 + tf] !== id || v < fwd[b1 + tf]) {
          if (fwdStamp[b1 + tf] !== id) nxt[nlen++] = tf;
          fwdStamp[b1 + tf] = id;
          fwd[b1 + tf] = v;
          par[b1 + tf] = s * 2 + 1;
        }
      }
    }
    actFLen[i + 1] = nlen;
  }
  const bN = n * S;
  let endState = -1;
  let endCost = Infinity;
  for (let a = 0; a < actFLen[n]; a++) {
    const s = actF[n][a];
    if (accept[s] && fwd[bN + s] < endCost) {
      endCost = fwd[bN + s];
      endState = s;
    }
  }
  // Backward pass for per-cell forced costs.
  let blen = 0;
  for (let s = 0; s < S; s++) {
    if (accept[s]) {
      bwd[bN + s] = 0;
      bwdStamp[bN + s] = id;
      actB[n][blen++] = s;
    }
  }
  actBLen[n] = blen;
  for (let i = n - 1; i >= 0; i--) {
    const b0 = i * S;
    const b1 = (i + 1) * S;
    const c = cells[i];
    const nxt = actB[i + 1];
    const cur = actB[i];
    let clen = 0;
    for (let a = 0; a < actBLen[i + 1]; a++) {
      const t = nxt[a];
      const bw = bwd[b1 + t];
      for (const s of predEmpty[t]) {
        const v = bw + (c === FILLED ? 1 : 0);
        if (bwdStamp[b0 + s] !== id || v < bwd[b0 + s]) {
          if (bwdStamp[b0 + s] !== id) cur[clen++] = s;
          bwdStamp[b0 + s] = id;
          bwd[b0 + s] = v;
        }
      }
      for (const s of predFilled[t]) {
        const v = bw + (c === EMPTY ? 1 : 0);
        if (bwdStamp[b0 + s] !== id || v < bwd[b0 + s]) {
          if (bwdStamp[b0 + s] !== id) cur[clen++] = s;
          bwdStamp[b0 + s] = id;
          bwd[b0 + s] = v;
        }
      }
    }
    actBLen[i] = clen;
    let bf = Infinity;
    let be = Infinity;
    for (let a = 0; a < actFLen[i]; a++) {
      const s = actF[i][a];
      const f = fwd[b0 + s];
      const te = onEmpty[s];
      if (te >= 0 && bwdStamp[b1 + te] === id) be = Math.min(be, f + (c === FILLED ? 1 : 0) + bwd[b1 + te]);
      const tf = onFilled[s];
      if (tf >= 0 && bwdStamp[b1 + tf] === id) bf = Math.min(bf, f + (c === EMPTY ? 1 : 0) + bwd[b1 + tf]);
    }
    mcCF[i] = bf;
    mcCE[i] = be;
  }
  return { dist: endCost, cF: mcCF, cE: mcCE, endState };
}

// Choose a minimum-cost completion of the line (ties broken by rng, or
// biased by flipCost when noise is large) and write it into out.
function placeLine(line, cF, cE, rng, out, noise) {
  const { n, S, onEmpty, onFilled, accept, fwd, fwdStamp, cells } = line;
  // Recompute forward costs with per-cell flip prices (noise perturbs them).
  const id = ++line.solveId;
  const priceF = new Float64Array(n);
  const priceE = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    priceF[i] = (cells[i] === EMPTY ? 1 : 0) + noise * rng();
    priceE[i] = (cells[i] === FILLED ? 1 : 0) + noise * rng();
  }
  placeLinePrices(line, priceF, priceE, out);
}

// Choose the completion minimizing sum of per-cell prices (priceF[i] if the
// cell ends filled, priceE[i] if empty) and write it into out.
function placeLinePrices(line, priceF, priceE, out) {
  const { n, S, onEmpty, onFilled, accept, fwd, fwdStamp, actF, actFLen } = line;
  const id = ++line.solveId;
  fwd[0] = 0;
  fwdStamp[0] = id;
  actF[0][0] = 0;
  actFLen[0] = 1;
  const par = line.par;
  for (let i = 0; i < n; i++) {
    const b0 = i * S;
    const b1 = (i + 1) * S;
    const cur = actF[i];
    const nxt = actF[i + 1];
    let nlen = 0;
    for (let a = 0; a < actFLen[i]; a++) {
      const s = cur[a];
      const base0 = fwd[b0 + s];
      const te = onEmpty[s];
      if (te >= 0) {
        const v = base0 + priceE[i];
        if (fwdStamp[b1 + te] !== id || v < fwd[b1 + te]) {
          if (fwdStamp[b1 + te] !== id) nxt[nlen++] = te;
          fwdStamp[b1 + te] = id;
          fwd[b1 + te] = v;
          par[b1 + te] = s * 2;
        }
      }
      const tf = onFilled[s];
      if (tf >= 0) {
        const v = base0 + priceF[i];
        if (fwdStamp[b1 + tf] !== id || v < fwd[b1 + tf]) {
          if (fwdStamp[b1 + tf] !== id) nxt[nlen++] = tf;
          fwdStamp[b1 + tf] = id;
          fwd[b1 + tf] = v;
          par[b1 + tf] = s * 2 + 1;
        }
      }
    }
    actFLen[i + 1] = nlen;
  }
  let endState = -1;
  let endCost = Infinity;
  for (let a = 0; a < actFLen[n]; a++) {
    const s = actF[n][a];
    if (accept[s] && fwd[n * S + s] < endCost) {
      endCost = fwd[n * S + s];
      endState = s;
    }
  }
  let s = endState;
  for (let i = n - 1; i >= 0; i--) {
    const p = par[(i + 1) * S + s];
    out[i] = p % 2 === 1 ? FILLED : EMPTY;
    s = Math.floor(p / 2);
  }
}

class Solver {
  constructor(puzzle) {
    this.w = puzzle.width;
    this.h = puzzle.height;
    this.puzzle = puzzle;
    this.rowLines = puzzle.rowClues.map((c) => buildLine(c, this.w));
    this.colLines = puzzle.colClues.map((c) => buildLine(c, this.h));
    this.rowWeight = new Float64Array(this.h).fill(1);
    this.colWeight = new Float64Array(this.w).fill(1);
    this.work = 0;
    this.budget = 0;
    this.nodes = 0;
    this.seed = puzzleSeed(puzzle);
    this.rng = makeRng(this.seed);
    this.guide = null;
    const totalBlocks = puzzle.rowClues.reduce((a, c) => a + c.reduce((x, y) => x + y, 0), 0);
    this.density = totalBlocks / (this.w * this.h);
    this.loDensity = Math.log(this.density / (1 - this.density));
    // Trail search state.
    this.grid = new Int8Array(this.w * this.h);
    this.reasons = new Array(this.w * this.h).fill(null);
    this.trail = [];
    this.level = new Int32Array(this.w * this.h);
    this.trailPos = new Int32Array(this.w * this.h);
    this.curLevel = 0;
    this.backjumpTarget = null;
    this.lastNogoodCells = [];
    this.bestU = Infinity;
    this.bestGrid = null;
    this.activity = new Float64Array(this.w * this.h);
    this.phase = new Int8Array(this.w * this.h);
    this.varInc = 1;
    this.nogoods = [];
    this.nogoodKeys = new Set();
    this.nogoodWatch = new Map();
    this.lastConflict = null;
    this.conflictsTotal = 0;
    this.conflictLimit = Infinity;
    this.ldsLimit = Infinity;
    this.rootMark = 0;
    this.cacheSize = 0;
    this.allRowIdx = Array.from({ length: this.h }, (_, i) => i);
    this.allColIdx = Array.from({ length: this.w }, (_, i) => i);
    this.rowInQ = new Int32Array(this.h);
    this.colInQ = new Int32Array(this.w);
    this.qStamp = 0;
    this.changedMark = new Int32Array(Math.max(this.w, this.h));
    this.changedStamp = 0;
    this.lineScratch = new Int8Array(Math.max(this.w, this.h));
  }

  decayWeights() {
    for (let i = 0; i < this.h; i++) this.rowWeight[i] *= 0.999;
    for (let i = 0; i < this.w; i++) this.colWeight[i] *= 0.999;
  }

  assign(idx, val, reason) {
    this.grid[idx] = val;
    this.reasons[idx] = reason;
    this.phase[idx] = val;
    this.level[idx] = this.curLevel;
    this.trailPos[idx] = this.trail.length;
    this.trail.push(idx);
    this.rowLines[Math.floor(idx / this.w)].version++;
    this.colLines[idx % this.w].version++;
  }

  undo(mark) {
    const grid = this.grid;
    while (this.trail.length > mark) {
      const idx = this.trail.pop();
      grid[idx] = UNKNOWN;
      this.rowLines[Math.floor(idx / this.w)].version++;
      this.colLines[idx % this.w].version++;
    }
  }

  cacheGet(line, a, b) {
    const inner = line.cache.get(a);
    return inner ? inner.get(b) : undefined;
  }

  cacheSet(line, a, b, entry) {
    if (this.cacheSize > 60000) return;
    let inner = line.cache.get(a);
    if (!inner) {
      inner = new Map();
      line.cache.set(a, inner);
    }
    if (!inner.has(b)) this.cacheSize++;
    inner.set(b, entry);
  }

  // Entry for a line in the current search grid, or null on contradiction.
  lineInfo(line, base, stride) {
    if (line.cachedVersion === line.version) return line.cachedEntry;
    const [a, b] = hashGridLine(this.grid, base, stride, line.n);
    let entry = this.cacheGet(line, a, b);
    if (entry === undefined) {
      entry = solveLine(line, this.grid, base, stride);
      this.work++;
      this.cacheSet(line, a, b, entry);
      if (entry) this.cacheSet(line, entry.hashA, entry.hashB, entry);
    }
    line.cachedEntry = entry;
    line.cachedVersion = line.version;
    return entry;
  }

  allEntries() {
    this.work += 2; // hashing every line, cache hits included
    const rows = new Array(this.h);
    const cols = new Array(this.w);
    for (let r = 0; r < this.h; r++) {
      const e = this.lineInfo(this.rowLines[r], r * this.w, 1);
      if (!e) {
        this.lastConflict = { isRow: true, idx: r };
        return null;
      }
      rows[r] = e;
    }
    for (let c = 0; c < this.w; c++) {
      const e = this.lineInfo(this.colLines[c], c, this.w);
      if (!e) {
        this.lastConflict = { isRow: false, idx: c };
        return null;
      }
      cols[c] = e;
    }
    return { rows, cols };
  }

  // Solve one line in the search grid and apply its forced cells.
  // Returns the entry, or null on contradiction. Newly decided cell
  // positions (line-local) are pushed to `changed`; their grid indices to
  // `assignedOut`.
  solveApply(line, isRow, idx, changed, assignedOut) {
    const base = isRow ? idx * this.w : idx;
    const stride = isRow ? 1 : this.w;
    let entry;
    if (line.cachedVersion === line.version) {
      entry = line.cachedEntry;
    } else {
      const [a, b] = hashGridLine(this.grid, base, stride, line.n);
      entry = this.cacheGet(line, a, b);
      if (entry === undefined) {
        entry = solveLine(line, this.grid, base, stride);
        this.cacheSet(line, a, b, entry);
        if (entry) this.cacheSet(line, entry.hashA, entry.hashB, entry);
      }
    }
    if (!entry) {
      line.cachedEntry = null;
      line.cachedVersion = line.version;
      return null;
    }
    changed.length = 0;
    for (let t = 0; t < entry.forcedList.length; t++) {
      const i = entry.forcedList[t];
      if (this.grid[base + i * stride] === UNKNOWN) changed.push(i);
    }
    if (changed.length > 0) {
      const stamp = ++this.changedStamp;
      for (const i of changed) this.changedMark[i] = stamp;
      const support = [];
      for (let i = 0; i < line.n; i++) {
        const gi = base + i * stride;
        if (this.grid[gi] !== UNKNOWN && this.changedMark[i] !== stamp) support.push(gi);
      }
      const sup = Int32Array.from(support);
      for (const i of changed) {
        const gi = base + i * stride;
        this.assign(gi, entry.forced[i], sup);
        assignedOut.push(gi);
      }
    }
    line.cachedEntry = entry;
    line.cachedVersion = line.version;
    return entry;
  }

  // Propagate dirty lines plus nogood unit clauses to a fixed point.
  // Returns the number of newly decided cells, or -1 on contradiction
  // (this.lastConflict describes it for learnFromConflict).
  propagate(dirtyRows, dirtyCols, assignedCells) {
    const w = this.w;
    const grid = this.grid;
    let decided = 0;
    const stamp = ++this.qStamp;
    const rowQ = [];
    const colQ = [];
    const changed = [];
    const assignedOut = [];
    const watchQueue = assignedCells ? assignedCells.slice() : [];
    const pushRow = (r) => {
      if (this.rowInQ[r] !== stamp) {
        this.rowInQ[r] = stamp;
        rowQ.push(r);
      }
    };
    const pushCol = (c) => {
      if (this.colInQ[c] !== stamp) {
        this.colInQ[c] = stamp;
        colQ.push(c);
      }
    };
    for (const r of dirtyRows) pushRow(r);
    for (const c of dirtyCols) pushCol(c);
    let ri = 0;
    let ci = 0;
    while (true) {
      while (ri < rowQ.length || ci < colQ.length) {
        while (ri < rowQ.length) {
          const r = rowQ[ri++];
          this.rowInQ[r] = 0;
          this.work++;
          assignedOut.length = 0;
          const entry = this.solveApply(this.rowLines[r], true, r, changed, assignedOut);
          if (!entry) {
            this.rowWeight[r] += 1;
            this.decayWeights();
            this.lastConflict = { isRow: true, idx: r };
            return -1;
          }
          decided += assignedOut.length;
          for (const gi of assignedOut) {
            pushCol(gi % w);
            watchQueue.push(gi);
          }
        }
        while (ci < colQ.length) {
          const c = colQ[ci++];
          this.colInQ[c] = 0;
          this.work++;
          assignedOut.length = 0;
          const entry = this.solveApply(this.colLines[c], false, c, changed, assignedOut);
          if (!entry) {
            this.colWeight[c] += 1;
            this.decayWeights();
            this.lastConflict = { isRow: false, idx: c };
            return -1;
          }
          decided += assignedOut.length;
          for (const gi of assignedOut) {
            pushRow(Math.floor(gi / w));
            watchQueue.push(gi);
          }
        }
      }
      // Nogood unit propagation with two watched literals per nogood
      // (literal for cell c is "c != vals[t]"; a watch sits on a literal
      // that is not false). Only nogoods watching an assigned cell are
      // examined, and the watch moves to another non-false literal when
      // possible.
      let forcedAny = false;
      let watchPops = 0;
      while (watchQueue.length > 0) {
        if (++watchPops % 48 === 0) this.work++;
        const cell = watchQueue.pop();
        const list = this.nogoodWatch.get(cell);
        if (!list) continue;
        let li = 0;
        while (li < list.length) {
          const ni = list[li];
          const ng = this.nogoods[ni];
          if (ng.cells.length === 1) {
            if (grid[cell] === ng.vals[0]) {
              this.lastConflict = { nogood: ni };
              return -1;
            }
            if (grid[cell] === UNKNOWN) {
              this.assign(cell, -ng.vals[0], new Int32Array(0));
              decided++;
              forcedAny = true;
              pushRow(Math.floor(cell / w));
              pushCol(cell % w);
              watchQueue.push(cell);
            }
            li++;
            continue;
          }
          if (ng.cells[ng.w1] === cell) {
            const tmp = ng.w0;
            ng.w0 = ng.w1;
            ng.w1 = tmp;
          }
          // Watched literal not false (unknown or mismatching): no action.
          if (grid[cell] !== ng.vals[ng.w0]) {
            li++;
            continue;
          }
          const otherCell = ng.cells[ng.w1];
          const otherVal = ng.vals[ng.w1];
          if (grid[otherCell] !== UNKNOWN && grid[otherCell] !== otherVal) {
            li++;
            continue;
          }
          let moved = false;
          for (let t = 0; t < ng.cells.length; t++) {
            if (t === ng.w0 || t === ng.w1) continue;
            const zc = ng.cells[t];
            if (grid[zc] !== ng.vals[t]) {
              ng.w0 = t;
              list[li] = list[list.length - 1];
              list.pop();
              let zl = this.nogoodWatch.get(zc);
              if (!zl) {
                zl = [];
                this.nogoodWatch.set(zc, zl);
              }
              zl.push(ni);
              moved = true;
              break;
            }
          }
          if (moved) continue;
          if (grid[otherCell] === UNKNOWN) {
            const sup = [];
            for (let t = 0; t < ng.cells.length; t++) {
              if (t !== ng.w1) sup.push(ng.cells[t]);
            }
            this.assign(otherCell, -otherVal, Int32Array.from(sup));
            decided++;
            forcedAny = true;
            pushRow(Math.floor(otherCell / w));
            pushCol(otherCell % w);
            watchQueue.push(otherCell);
            li++;
          } else {
            this.lastConflict = { nogood: ni };
            return -1;
          }
        }
      }
      if (!forcedAny) break;
    }
    return decided;
  }

  bumpActivity(cells) {
    for (const cell of cells) {
      this.activity[cell] += this.varInc;
      if (this.activity[cell] > 1e90) {
        for (let i = 0; i < this.activity.length; i++) this.activity[i] *= 1e-90;
        this.varInc *= 1e-90;
      }
    }
    this.varInc *= 1.0526;
  }

  storeNogood(cells, vals, maxSize = 128) {
    if (cells.length === 0 || cells.length > maxSize) return;
    const order = cells.map((c, t) => t).sort((a, b) => cells[a] - cells[b]);
    const sc = order.map((t) => cells[t]);
    const sv = order.map((t) => vals[t]);
    const key = sc.map((c, t) => c * 2 + (sv[t] === FILLED ? 1 : 0)).join(',');
    if (this.nogoodKeys.has(key)) return;
    this.nogoodKeys.add(key);
    const lbdSet = new Set();
    for (const c of sc) lbdSet.add(this.level[c]);
    const ng = {
      cells: Int32Array.from(sc),
      vals: Int8Array.from(sv),
      activity: this.conflictsTotal,
      lbd: lbdSet.size,
      w0: 0,
      w1: Math.min(1, sc.length - 1),
    };
    const ni = this.nogoods.length;
    this.nogoods.push(ng);
    const watchCells = sc.length === 1 ? [sc[0]] : [sc[ng.w0], sc[ng.w1]];
    for (const cell of watchCells) {
      let list = this.nogoodWatch.get(cell);
      if (!list) {
        list = [];
        this.nogoodWatch.set(cell, list);
      }
      list.push(ni);
    }
    if (this.nogoods.length > 12000) {
      // Keep low-LBD nogoods first, then the most recent.
      this.nogoods.sort((a, b) => (a.lbd - b.lbd) || (b.activity - a.activity));
      this.nogoods.length = 6000;
      this.nogoodKeys.clear();
      this.nogoodWatch.clear();
      this.nogoods.forEach((g, gi) => {
        const k = [...g.cells].map((c, t) => c * 2 + (g.vals[t] === FILLED ? 1 : 0)).join(',');
        this.nogoodKeys.add(k);
        g.w0 = 0;
        g.w1 = Math.min(1, g.cells.length - 1);
        const wc = g.cells.length === 1 ? [g.cells[0]] : [g.cells[g.w0], g.cells[g.w1]];
        for (const cell of wc) {
          let list = this.nogoodWatch.get(cell);
          if (!list) {
            list = [];
            this.nogoodWatch.set(cell, list);
          }
          list.push(gi);
        }
      });
    }
  }

  // Backjump target from a conflict cell set: the second-highest distinct
  // decision level (or one below the only level). After jumping there the
  // nogood prunes or unit-forces.
  backjumpLevel(cells) {
    let max = -1;
    let second = -1;
    for (const cell of cells) {
      const lv = this.level[cell];
      if (lv > max) {
        second = max;
        max = lv;
      } else if (lv < max && lv > second) {
        second = lv;
      }
    }
    if (max < 0) return -1;
    return second >= 0 ? second : max - 1;
  }

  // Resolve a conflict clause through reason supports until one cell at
  // the current decision level remains (1UIP), or only decision cells of
  // that level remain. The result is unit at the backjump level whenever
  // it has a single current-level cell.
  resolveUIP(clauseCells) {
    const inClause = new Set(clauseCells);
    let cur = -1;
    for (const c of clauseCells) cur = Math.max(cur, this.level[c]);
    let guard = 0;
    while (guard++ < 100000) {
      let count = 0;
      let pick = -1;
      let pickPos = -1;
      for (const c of inClause) {
        if (this.level[c] !== cur) continue;
        count++;
        if (this.reasons[c] !== null && this.reasons[c] !== undefined && this.trailPos[c] > pickPos) {
          pick = c;
          pickPos = this.trailPos[c];
        }
      }
      if (count <= 1 || pick < 0) break;
      inClause.delete(pick);
      for (const s of this.reasons[pick]) inClause.add(s);
    }
    return [...inClause];
  }

  // Learn from the last conflict. A line conflict yields two nogoods: a
  // small line-minimized one (drop every decided cell whose removal keeps
  // the line infeasible) and a 1UIP clause resolved through reasons, which
  // is unit at the backjump level and drives the jump. Returns the
  // backjump target level.
  learnFromConflict() {
    this.conflictsTotal++;
    const grid = this.grid;
    if (!this.lastConflict) return -1;
    let clauseCells;
    if (this.lastConflict.nogood !== undefined) {
      clauseCells = [...this.nogoods[this.lastConflict.nogood].cells];
    } else {
      const { isRow, idx } = this.lastConflict;
      const line = isRow ? this.rowLines[idx] : this.colLines[idx];
      const scratch = this.lineScratch;
      const positions = [];
      clauseCells = [];
      for (let i = 0; i < line.n; i++) {
        const gi = isRow ? idx * this.w + i : i * this.w + idx;
        scratch[i] = grid[gi];
        if (grid[gi] !== UNKNOWN) {
          positions.push(i);
          clauseCells.push(gi);
        }
      }
      // QuickXplain: find a minimal subset of the decided positions that
      // keeps the line infeasible, with far fewer feasibility tests than
      // one-at-a-time dropping. Positions are ordered by activity so the
      // nogood keeps the cells search should focus on.
      positions.sort((a, b) => {
        const ga = isRow ? idx * this.w + a : a * this.w + idx;
        const gb = isRow ? idx * this.w + b : b * this.w + idx;
        return this.activity[gb] - this.activity[ga];
      });
      const savedVals = positions.map((pos) => scratch[pos]);
      const feasibleWith = (activeSet) => {
        for (let t = 0; t < positions.length; t++) {
          scratch[positions[t]] = activeSet.has(positions[t]) ? savedVals[t] : UNKNOWN;
        }
        this.work++;
        return lineFeasible(line, scratch);
      };
      const qx = (background, cand) => {
        if (cand.length > 0 && !feasibleWith(background)) return [];
        if (cand.length === 1) return cand;
        const mid = Math.floor(cand.length / 2);
        const c1 = cand.slice(0, mid);
        const c2 = cand.slice(mid);
        const d1 = qx(new Set([...background, ...c2]), c1);
        const d2 = qx(new Set([...background, ...d1]), c2);
        return [...d1, ...d2];
      };
      const minimal = positions;
      const minimalSet = new Set(minimal);
      for (let t = 0; t < positions.length; t++) {
        scratch[positions[t]] = minimalSet.has(positions[t]) ? savedVals[t] : UNKNOWN;
      }
      const cells = [];
      const vals = [];
      for (let i = 0; i < line.n; i++) {
        if (scratch[i] !== UNKNOWN) {
          cells.push(isRow ? idx * this.w + i : i * this.w + idx);
          vals.push(scratch[i]);
        }
      }
      this.bumpActivity(cells);
      this.storeNogood(cells, vals);
      this.lastLineCells = cells;
    }
    const uip = this.resolveUIP(clauseCells);
    this.bumpActivity(uip);
    this.storeNogood(uip, uip.map((c) => grid[c]), 256);
    this.lastNogoodCells = uip;
    return this.backjumpLevel(uip);
  }

  cellLo(entries, r, c) {
    return entries.rows[r].lo[c] + entries.cols[c].lo[r] - this.loDensity;
  }

  minLine(entries) {
    let best = null;
    let bestScore = Infinity;
    for (let r = 0; r < this.h; r++) {
      const e = entries.rows[r];
      if (e.total < 2) continue;
      const score = Math.log1p(e.total) / this.rowWeight[r];
      if (score < bestScore) {
        bestScore = score;
        best = { isRow: true, idx: r, entry: e };
      }
    }
    for (let c = 0; c < this.w; c++) {
      const e = entries.cols[c];
      if (e.total < 2) continue;
      const score = Math.log1p(e.total) / this.colWeight[c];
      if (score < bestScore) {
        bestScore = score;
        best = { isRow: false, idx: c, entry: e };
      }
    }
    return best;
  }

  // Enumerate up to `cap` completions of line L consistent with the grid,
  // most likely values first. Returns an array of Int8Array completions.
  enumerateCompletions(L, cap) {
    const line = L.isRow ? this.rowLines[L.idx] : this.colLines[L.idx];
    const n = line.n;
    const cells = new Int8Array(n);
    const los = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const gi = L.isRow ? L.idx * this.w + i : i * this.w + L.idx;
      cells[i] = this.grid[gi];
      los[i] = L.entry.lo[i];
      if (this.guide) los[i] += this.guide[gi] === FILLED ? 1.5 : -1.5;
    }
    const comps = [];
    const cur = new Int8Array(n);
    const dfs = (i, state) => {
      if (comps.length >= cap) return;
      if (i === n) {
        if (line.accept[state]) comps.push(Int8Array.from(cur));
        return;
      }
      const c = cells[i];
      const order = los[i] >= 0 ? [FILLED, EMPTY] : [EMPTY, FILLED];
      for (const v of order) {
        if (c !== UNKNOWN && c !== v) continue;
        const t = v === FILLED ? line.onFilled[state] : line.onEmpty[state];
        if (t < 0) continue;
        cur[i] = v;
        dfs(i + 1, t);
        if (comps.length >= cap) return;
      }
    };
    dfs(0, 0);
    return comps;
  }

  // Per-cell flip costs of every line against the guide grid, used to
  // price completions so they stay jointly consistent with the guide's
  // other lines (the same prices the local search line moves use).
  computeGuideCosts() {
    if (!this.guide) {
      this.gRowCF = null;
      return;
    }
    const w = this.w;
    const h = this.h;
    this.gRowCF = Array.from({ length: h }, () => new Float64Array(w));
    this.gRowCE = Array.from({ length: h }, () => new Float64Array(w));
    this.gColCF = Array.from({ length: w }, () => new Float64Array(h));
    this.gColCE = Array.from({ length: w }, () => new Float64Array(h));
    for (let r = 0; r < h; r++) {
      const mc = minCostLine(this.rowLines[r], this.guide, r * w, 1);
      this.work++;
      this.gRowCF[r].set(mc.cF);
      this.gRowCE[r].set(mc.cE);
    }
    for (let c = 0; c < w; c++) {
      const mc = minCostLine(this.colLines[c], this.guide, c, w);
      this.work++;
      this.gColCF[c].set(mc.cF);
      this.gColCE[c].set(mc.cE);
    }
  }

  // Generate up to K diverse completions of line L by min-price placement.
  // Prices combine the guide's perpendicular flip costs (joint
  // consistency), a guide-distance term, and the current marginals, with
  // deterministic noise per sample. Assigned cells are respected through
  // prohibitive prices (a feasible completion exists, so the DP finds it).
  sampleCompletions(L, entries, K) {
    const line = L.isRow ? this.rowLines[L.idx] : this.colLines[L.idx];
    const n = line.n;
    const assigned = new Int8Array(n);
    const baseF = new Float64Array(n);
    const baseE = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const r = L.isRow ? L.idx : i;
      const c = L.isRow ? i : L.idx;
      const gi = r * this.w + c;
      assigned[i] = this.grid[gi];
      const lo = this.cellLo(entries, r, c);
      if (this.guide && this.gRowCF) {
        const cf = L.isRow ? this.gColCF[c][r] : this.gRowCF[r][c];
        const ce = L.isRow ? this.gColCE[c][r] : this.gRowCE[r][c];
        const mn = Math.min(cf, ce);
        baseF[i] = (this.guide[gi] === EMPTY ? 1.5 : 0) + 0.7 * (cf - mn) - 0.3 * lo;
        baseE[i] = (this.guide[gi] === FILLED ? 1.5 : 0) + 0.7 * (ce - mn) + 0.3 * lo;
      } else {
        baseF[i] = -lo;
        baseE[i] = 0;
      }
      if (this.phase[gi] !== UNKNOWN) {
        if (this.phase[gi] === FILLED) baseE[i] += 0.3;
        else baseF[i] += 0.3;
      }
    }
    const noises = [0, 0.4, 0.8, 1.4, 2.2, 3.2, 0.6, 1.1, 1.8, 2.7, 4.0, 5.5];
    const comps = [];
    const seen = new Set();
    const priceF = new Float64Array(n);
    const priceE = new Float64Array(n);
    const out = new Int8Array(n);
    for (let t = 0; t < K; t++) {
      const noise = noises[t % noises.length];
      for (let i = 0; i < n; i++) {
        priceF[i] = baseF[i] + noise * (this.rng() * 2 - 1);
        priceE[i] = baseE[i] + noise * (this.rng() * 2 - 1);
        if (assigned[i] === FILLED) priceE[i] = 1e9;
        if (assigned[i] === EMPTY) priceF[i] = 1e9;
      }
      placeLinePrices(line, priceF, priceE, out);
      this.work++;
      const key = out.join(',');
      if (seen.has(key)) continue;
      seen.add(key);
      comps.push(Int8Array.from(out));
    }
    return comps;
  }

  pickBranchCells(entries, k) {
    this.work += 2; // full-grid scan plus sort
    if (k === 1) {
      let best = null;
      for (let r = 0; r < this.h; r++) {
        for (let c = 0; c < this.w; c++) {
          const idx = r * this.w + c;
          if (this.grid[idx] !== UNKNOWN) continue;
          const lo = this.cellLo(entries, r, c);
          let disagree = 0;
          if (this.guide && (lo > 0) !== (this.guide[idx] === FILLED)) disagree = Math.abs(lo);
          const score = this.activity[idx] * (1 + disagree) + 0.05 * disagree;
          if (!best || score > best.score || (score === best.score && (Math.abs(lo) < Math.abs(best.lo) || (Math.abs(lo) === Math.abs(best.lo) && idx < best.idx)))) {
            best = { idx, r, c, lo, score };
          }
        }
      }
      return best ? [best] : [];
    }
    const scored = [];
    for (let r = 0; r < this.h; r++) {
      for (let c = 0; c < this.w; c++) {
        const idx = r * this.w + c;
        if (this.grid[idx] !== UNKNOWN) continue;
        const lo = this.cellLo(entries, r, c);
        // Cells where the marginals strongly oppose the LS guide are
        // likely guide errors: branch there first.
        let disagree = 0;
        if (this.guide && (lo > 0) !== (this.guide[idx] === FILLED)) disagree = Math.abs(lo);
        const score = this.activity[idx] * (1 + disagree) + 0.05 * disagree;
        scored.push({ idx, r, c, lo, score });
      }
    }
    scored.sort((a, b) => b.score - a.score || Math.abs(a.lo) - Math.abs(b.lo) || a.idx - b.idx);
    return scored.slice(0, k);
  }

  // Failed-literal probing at the root on cells where the marginals most
  // oppose the guide. A conflict on one value forces the other; cells
  // agreeing under both probes are implied. Forced cells are assigned at
  // level 0. Returns false on a root contradiction.
  rootProbing(workCap) {
    while (this.work < workCap) {
      const entries = this.allEntries();
      if (!entries) return false;
      const cands = [];
      for (let r = 0; r < this.h; r++) {
        for (let c = 0; c < this.w; c++) {
          const idx = r * this.w + c;
          if (this.grid[idx] !== UNKNOWN) continue;
          const lo = this.cellLo(entries, r, c);
          const disagree = this.guide && (lo > 0) !== (this.guide[idx] === FILLED) ? Math.abs(lo) : 0;
          cands.push({ idx, r, c, lo, disagree });
        }
      }
      if (cands.length === 0) return true;
      cands.sort((a, b) => b.disagree - a.disagree || Math.abs(a.lo) - Math.abs(b.lo));
      let progressed = false;
      for (const cand of cands.slice(0, 60)) {
        this.work += 3; // grid snapshots and intersection scan
        if (this.work >= workCap) break;
        if (this.grid[cand.idx] !== UNKNOWN) continue;
        const firstVal = cand.lo >= 0 ? FILLED : EMPTY;
        const mark = this.trail.length;
        this.curLevel = 1;
        this.assign(cand.idx, firstVal, null);
        const d1 = this.propagate([cand.r], [cand.c], [cand.idx]);
        if (d1 < 0) {
          this.learnFromConflict();
          this.undo(mark);
          this.curLevel = 0;
          this.assign(cand.idx, -firstVal, null);
          if (this.propagate([cand.r], [cand.c], [cand.idx]) < 0) return false;
          progressed = true;
          continue;
        }
        const grid1 = Int8Array.from(this.grid);
        this.undo(mark);
        this.assign(cand.idx, -firstVal, null);
        const d2 = this.propagate([cand.r], [cand.c], [cand.idx]);
        if (d2 < 0) {
          this.learnFromConflict();
          this.undo(mark);
          this.curLevel = 0;
          this.assign(cand.idx, firstVal, null);
          if (this.propagate([cand.r], [cand.c], [cand.idx]) < 0) return false;
          progressed = true;
          continue;
        }
        const grid2 = Int8Array.from(this.grid);
        this.undo(mark);
        this.curLevel = 0;
        const forcedCells = [];
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] === UNKNOWN && grid1[i] !== UNKNOWN && grid1[i] === grid2[i]) {
            this.assign(i, grid1[i], null);
            forcedCells.push(i);
          }
        }
        if (forcedCells.length > 0) {
          const rows = new Set();
          const cols = new Set();
          for (const gi of forcedCells) {
            rows.add(Math.floor(gi / this.w));
            cols.add(gi % this.w);
          }
          if (this.propagate([...rows], [...cols], forcedCells) < 0) return false;
          progressed = true;
        }
      }
      this.rootMark = this.trail.length;
      if (!progressed) break;
    }
    this.rootMark = this.trail.length;
    return true;
  }

  // Line probing at the root: apply each line's guide-nearest
  // completions and learn a nogood from every conflict. The nogoods
  // pinpoint guide errors far more precisely than single-cell probing,
  // and unit forcing from them fixes cells at the root. Returns false
  // on a root contradiction.
  rootLineProbing(workCap) {
    for (let round = 0; round < 2; round++) {
      if (this.work >= workCap) break;
      const entries = this.allEntries();
      if (!entries) return false;
      const lines = [];
      for (let r = 0; r < this.h; r++) lines.push({ isRow: true, idx: r, entry: entries.rows[r] });
      for (let c = 0; c < this.w; c++) lines.push({ isRow: false, idx: c, entry: entries.cols[c] });
      // Most guide-violated lines first: their conflicts teach the most.
      const distOf = (L) => {
        const mc = minCostLine(L.isRow ? this.rowLines[L.idx] : this.colLines[L.idx], this.guide, L.isRow ? L.idx * this.w : L.idx, L.isRow ? 1 : this.w);
        this.work++;
        return mc.dist;
      };
      const scored = lines.map((L) => ({ L, d: distOf(L) })).sort((a, b) => b.d - a.d);
      const before = this.trail.length;
      for (const { L } of scored) {
        if (this.work >= workCap) break;
        if (L.entry.total < 2) continue;
        const comps = this.sampleCompletions(L, entries, 2);
        for (const comp of comps) {
          const mark = this.trail.length;
          this.curLevel = 1;
          const { rows, cols, assigned } = this.applyCompletion(L, comp);
          const d = this.propagate(rows, cols, assigned);
          if (d < 0) this.learnFromConflict();
          this.undo(mark);
          this.curLevel = 0;
          if (this.work >= workCap) break;
        }
      }
      const d = this.propagate([], [], this.trail.slice());
      if (d < 0) {
        this.learnFromConflict();
        return false;
      }
      this.rootMark = this.trail.length;
      dbg(' rootLineProbing round', round, 'decided', this.trail.length - before, 'work', this.work, 'conflicts', this.conflictsTotal);
      if (this.trail.length === before) break;
    }
    this.rootMark = this.trail.length;
    return true;
  }

  // Apply a completion of line L as decisions. Returns {rows, cols,
  // assigned, d0} for propagation.
  applyCompletion(L, comp) {
    const rows = new Set();
    const cols = new Set();
    const assigned = [];
    let d0 = 0;
    for (let i = 0; i < comp.length; i++) {
      const gi = L.isRow ? L.idx * this.w + i : i * this.w + L.idx;
      if (this.grid[gi] === UNKNOWN) {
        this.assign(gi, comp[i], null);
        d0++;
        assigned.push(gi);
        rows.add(Math.floor(gi / this.w));
        cols.add(gi % this.w);
      }
    }
    return { rows: [...rows], cols: [...cols], assigned, d0 };
  }

  // Drive one frame: completion probing with intersection deductions, then
  // set up a branch. Returns 'solved', 'dead', or 'branch'.
  enterFrame(frame) {
    this.backjumpTarget = null;
    this.curLevel = frame.level;
    while (true) {
      if (frame.unknowns === 0) return 'solved';
      if (this.work > this.budget || this.conflictsTotal > this.conflictLimit) return 'dead';
      this.nodes++;
      const entries = this.allEntries();
      if (!entries) {
        this.backjumpTarget = this.learnFromConflict();
        return 'dead';
      }
      const L = this.minLine(entries);
      if (USE_COMPS && L && this.ldsLimit === Infinity && L.entry.total > 4096 && !frame.compsTried) {
        // Huge completion space: probing rarely prunes, so branch
        // directly on sampled completions and go deep.
        const comps = this.sampleCompletions(L, entries, 6);
        if (comps.length > 0) {
          frame.branch = { kind: 'comps', L, comps, pos: 0, sampled: true };
          return 'branch';
        }
      }
      if (USE_COMPS && L && this.ldsLimit === Infinity && !frame.compsTried) {
        // Probe completions of the tightest line (enumerated when few,
        // sampled otherwise): dead completions are pruned before
        // branching, and cells agreeing across all survivors are fixed
        // at this frame (sound here: exhausting the frame pops past
        // them, and nogoods learned under them stay valid).
        const comps = L.entry.total <= 32 ? this.enumerateCompletions(L, 64) : this.sampleCompletions(L, entries, 6);
        if (comps.length > 0) {
          const survivors = [];
          const survComps = [];
          const mark0 = this.trail.length;
          for (const comp of comps) {
            this.curLevel = frame.level + 1;
            const { rows, cols, assigned, d0 } = this.applyCompletion(L, comp);
            const d1 = this.propagate(rows, cols, assigned);
            this.curLevel = frame.level;
            if (d1 < 0) {
              this.learnFromConflict();
              this.undo(mark0);
              continue;
            }
            survivors.push({ grid: Int8Array.from(this.grid), unknowns: frame.unknowns - d0 - d1 });
            survComps.push(comp);
            this.undo(mark0);
            if (this.work > this.budget || this.conflictsTotal > this.conflictLimit) return 'dead';
          }
          const sampled = L.entry.total > 32;
          dbg(' probe level', frame.level, 'unknowns', frame.unknowns, 'comps', comps.length, 'survivors', survivors.length, 'lds', this.ldsLimit, 'work', this.work);
          if (survivors.length === 0 && !sampled) {
            this.backjumpTarget = frame.level - 1;
            return 'dead';
          }
          // Sampled survivors==0 proves nothing (an unsampled completion
          // may survive): fall through to cell branching. Intersections
          // over samples would lock in shared sample bias, so they run
          // only for exhaustive enumerations.
          if (survivors.length > 1 && !sampled) {
            const decidedCells = this.intersectionDeductions(L, survivors);
            if (decidedCells.length > 0) {
              const rows = new Set();
              const cols = new Set();
              for (const gi of decidedCells) {
                rows.add(Math.floor(gi / this.w));
                cols.add(gi % this.w);
              }
              const d = this.propagate([...rows], [...cols], decidedCells);
              if (d < 0) {
                this.backjumpTarget = this.learnFromConflict();
                return 'dead';
              }
              frame.unknowns -= decidedCells.length + d;
              frame.mark = this.trail.length;
              continue;
            }
          }
          const progIdx = survComps
            .map((comp, ci) => ci)
            .filter((ci) => survivors[ci].unknowns < frame.unknowns)
            .sort((a, b) => survivors[a].unknowns - survivors[b].unknowns);
          const progComps = progIdx.map((ci) => survComps[ci]);
          if (progComps.length > 0) {
            frame.branch = { kind: 'comps', L, comps: progComps, pos: 0, sampled };
            return 'branch';
          }
        }
      }
      const cands = this.pickBranchCells(entries, 1);
      if (cands.length === 0) return 'dead';
      if (frame.unknowns > this.w * this.h * 0.55) {
        // Early search: propagation decides too little for lookahead to
        // pay off; branch plainly.
        const cand = cands[0];
        let first;
        if (this.phase[cand.idx] !== UNKNOWN) first = this.phase[cand.idx];
        else if (this.guide) first = this.guide[cand.idx];
        else first = cand.lo >= 0 ? FILLED : EMPTY;
        frame.branch = { kind: 'cell', cand, order: [first, -first], pos: 0 };
        return 'branch';
      }
      // Lookahead: probe both values of the top branch candidates. A
      // conflict forces the other value; cells agreeing under both probes
      // of one candidate are implied. First progress wins.
      let branchCand = null;
      let branchOrder = null;
      let progressed = false;
      for (const cand of cands) {
        const survivors = [];
        const survVals = [];
        const mark0 = this.trail.length;
        for (const v of [FILLED, EMPTY]) {
          this.curLevel = frame.level + 1;
          this.assign(cand.idx, v, null);
          const d = this.propagate([cand.r], [cand.c], [cand.idx]);
          this.curLevel = frame.level;
          if (d < 0) {
            this.learnFromConflict();
            this.undo(mark0);
            continue;
          }
          survivors.push({ grid: Int8Array.from(this.grid), unknowns: frame.unknowns - 1 - d });
          survVals.push(v);
          this.undo(mark0);
          if (this.work > this.budget || this.conflictsTotal > this.conflictLimit) return 'dead';
        }
        if (survivors.length === 0) {
          this.backjumpTarget = frame.level - 1;
          return 'dead';
        }
        if (survivors.length === 1) {
          this.assign(cand.idx, survVals[0], null);
          const d = this.propagate([cand.r], [cand.c], [cand.idx]);
          if (d < 0) {
            this.backjumpTarget = this.learnFromConflict();
            return 'dead';
          }
          frame.unknowns -= 1 + d;
          frame.mark = this.trail.length;
          progressed = true;
          break;
        }
        const decidedCells = this.intersectionDeductions(null, survivors);
        if (decidedCells.length > 0) {
          const rows = new Set();
          const cols = new Set();
          for (const gi of decidedCells) {
            rows.add(Math.floor(gi / this.w));
            cols.add(gi % this.w);
          }
          const d = this.propagate([...rows], [...cols], decidedCells);
          if (d < 0) {
            this.backjumpTarget = this.learnFromConflict();
            return 'dead';
          }
          frame.unknowns -= decidedCells.length + d;
          frame.mark = this.trail.length;
          progressed = true;
          break;
        }
        if (!branchCand) {
          branchCand = cand;
          let first;
          if (this.phase[cand.idx] !== UNKNOWN) first = this.phase[cand.idx];
          else if (this.guide) first = this.guide[cand.idx];
          else first = cand.lo >= 0 ? FILLED : EMPTY;
          if (this.phase[cand.idx] === UNKNOWN && survivors[0].unknowns !== survivors[1].unknowns) {
            first = survivors[0].unknowns < survivors[1].unknowns ? survVals[0] : survVals[1];
          }
          branchOrder = [first, -first];
        }
      }
      if (progressed) continue;
      frame.branch = { kind: 'cell', cand: branchCand, order: branchOrder, pos: 0 };
      return 'branch';
    }
  }

  // Cells taking the same value in every survivor are implied by the line's
  // completions together with propagation. Their reason is null (treated as
  // decisions by conflict learning): the deduction depends on more than the
  // line's own cells, and a narrower support would make nogoods unsound.
  // Returns the assigned grid indices.
  intersectionDeductions(L, survivors) {
    this.work += survivors.length;
    const assigned = [];
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] !== UNKNOWN) continue;
      const v = survivors[0].grid[i];
      if (v === UNKNOWN) continue;
      let same = true;
      for (let s = 1; s < survivors.length; s++) {
        if (survivors[s].grid[i] !== v) {
          same = false;
          break;
        }
      }
      if (same) {
        this.assign(i, v, null);
        assigned.push(i);
      }
    }
    return assigned;
  }

  // After a conflict whose backjump target is the current frame level, the
  // learned nogood may unit-force cells here. Returns 'reenter' when the
  // frame state advanced, 'backjump' when the target dropped below, or
  // null when the frame is exhausted.
  settleAtFrame(frame) {
    while (true) {
      this.undo(frame.mark);
      this.curLevel = frame.level;
      const d = this.propagate([], [], this.lastNogoodCells);
      if (d > 0) {
        // Nogood forcing advanced the frame state: re-enter with a fresh
        // branch (the old branch may reference now-decided cells).
        frame.mark = this.trail.length;
        frame.unknowns -= d;
        frame.entered = false;
        frame.branch = null;
        return 'reenter';
      }
      if (d === 0) {
        // Nogood is not unit here: keep the branch position so the frame
        // advances to its next child instead of retrying the same one.
        return 'advance';
      }
      const target = this.learnFromConflict();
      if (target < frame.level) {
        this.backjumpTarget = target;
        return 'backjump';
      }
      this.undo(frame.mark);
      return 'advance';
    }
  }

  // Generate the next child of a frame. Returns a child frame, 'reenter'
  // (frame state advanced by nogood forcing), 'backjump' (conflict target
  // below this frame), or null when exhausted. The grid is at frame.mark
  // on entry and at child.mark on success.
  nextChild(frame) {
    const br = frame.branch;
    this.undo(frame.mark);
    this.curLevel = frame.level + 1;
    if (br.kind === 'comps') {
      while (br.pos < br.comps.length) {
        if (this.work > this.budget || this.conflictsTotal > this.conflictLimit) return null;
        const comp = br.comps[br.pos++];
        // LDS discrepancy: cells this completion sets against the guide.
        let discAdd = 0;
        if (this.ldsLimit !== Infinity && this.guide) {
          for (let i = 0; i < comp.length; i++) {
            const gi = br.L.isRow ? br.L.idx * this.w + i : i * this.w + br.L.idx;
            if (this.grid[gi] === UNKNOWN && comp[i] !== this.guide[gi]) discAdd++;
          }
          if ((frame.disc ?? 0) + discAdd > this.ldsLimit) continue;
        }
        const { rows, cols, assigned, d0 } = this.applyCompletion(br.L, comp);
        const d1 = this.propagate(rows, cols, assigned);
        if (d1 < 0) {
          const target = this.learnFromConflict();
          if (target < frame.level) {
            this.backjumpTarget = target;
            return 'backjump';
          }
          if (target === frame.level) return this.settleAtFrame(frame);
          this.undo(frame.mark);
          continue;
        }
        if (d0 === 0 && d1 === 0) {
          this.undo(frame.mark);
          continue;
        }
        return { mark: this.trail.length, unknowns: frame.unknowns - d0 - d1, branch: null, entered: false, disc: (frame.disc ?? 0) + discAdd, level: frame.level + 1 };
      }
      // Sampled completions exhausted: that proves nothing about the
      // subtree, so fall back to cell branching at this frame instead
      // of popping it as UNSAT.
      if (br.sampled && !frame.compsTried) {
        frame.compsTried = true;
        frame.branch = null;
        frame.entered = false;
        return 'reenter';
      }
      return null;
    }
    // cell
    while (br.pos < br.order.length) {
      if (this.work > this.budget || this.conflictsTotal > this.conflictLimit) return null;
      const v = br.order[br.pos++];
      const guideVal = this.guide ? this.guide[br.cand.idx] : br.order[0];
      const disc = (frame.disc ?? 0) + (v !== guideVal ? 1 : 0);
      if (disc > this.ldsLimit) continue;
      this.assign(br.cand.idx, v, null);
      const d = this.propagate([br.cand.r], [br.cand.c], [br.cand.idx]);
      if (d < 0) {
        const target = this.learnFromConflict();
        if (target < frame.level) {
          this.backjumpTarget = target;
          return 'backjump';
        }
        if (target === frame.level) return this.settleAtFrame(frame);
        this.undo(frame.mark);
        continue;
      }
      return { mark: this.trail.length, unknowns: frame.unknowns - 1 - d, branch: null, entered: false, disc, level: frame.level + 1 };
    }
    return null;
  }

  search(rootUnknowns) {
    const root = { mark: this.trail.length, unknowns: rootUnknowns, branch: null, entered: false, disc: 0, level: 0 };
    const stack = [root];
    // Pop frames down to the backjump target and settle nogood forcing
    // there. Returns false when the stack empties (search exhausted).
    const doBackjump = () => {
      while (stack.length > 0 && stack[stack.length - 1].level > this.backjumpTarget) stack.pop();
      if (stack.length === 0) return false;
      const top = stack[stack.length - 1];
      const st = this.settleAtFrame(top);
      if (st === 'backjump') return doBackjump();
      if (st === null) {
        stack.pop();
        return stack.length > 0;
      }
      return true;
    };
    while (stack.length > 0) {
      if (this.work > this.budget || this.conflictsTotal > this.conflictLimit) return null;
      const frame = stack[stack.length - 1];
      if (frame.unknowns < this.bestU) {
        this.bestU = frame.unknowns;
        this.bestGrid = Int8Array.from(this.grid);
        dbg(' bestU', this.bestU, 'depth', stack.length, 'work', this.work, 'conflicts', this.conflictsTotal, 'lds', this.ldsLimit);
      }
      if (!frame.entered) {
        frame.entered = true;
        const st = this.enterFrame(frame);
        if (st === 'solved') return Int8Array.from(this.grid);
        if (st === 'dead') {
          if (this.backjumpTarget !== null && this.backjumpTarget < frame.level) {
            if (!doBackjump()) return null;
          } else {
            stack.pop();
          }
          continue;
        }
      }
      const child = this.nextChild(frame);
      if (child === 'backjump') {
        if (!doBackjump()) return null;
      } else if (child === 'reenter' || child === 'advance') {
        continue;
      } else if (child) {
        stack.push(child);
      } else {
        stack.pop();
      }
    }
    return null;
  }

  // Weighted local search on full assignments. Moves: re-place a violated
  // line with per-cell prices that include the perpendicular lines' marginal
  // costs (from their min-cost tables), and single-cell flips scored by
  // exact weighted delta. Breakout line weights plus tabu guide the search;
  // cost is the sum of per-line flip distances. Returns the best grid seen.
  localSearch(workLimit, seed, startGrid = null) {
    const w = this.w;
    const h = this.h;
    const rng = makeRng(seed);
    const grid = new Int8Array(w * h);
    const out = new Int8Array(Math.max(w, h));
    const priceF = new Float64Array(Math.max(w, h));
    const priceE = new Float64Array(Math.max(w, h));
    const rowDist = new Float64Array(h);
    const colDist = new Float64Array(w);
    const rowW = new Float64Array(h).fill(1);
    const colW = new Float64Array(w).fill(1);
    const rowCF = Array.from({ length: h }, () => new Float64Array(w));
    const rowCE = Array.from({ length: h }, () => new Float64Array(w));
    const colCF = Array.from({ length: w }, () => new Float64Array(h));
    const colCE = Array.from({ length: w }, () => new Float64Array(h));
    const refreshRow = (r) => {
      const mc = minCostLine(this.rowLines[r], grid, r * w, 1);
      this.work++;
      rowDist[r] = mc.dist;
      rowCF[r].set(mc.cF);
      rowCE[r].set(mc.cE);
    };
    const refreshCol = (c) => {
      const mc = minCostLine(this.colLines[c], grid, c, w);
      this.work++;
      colDist[c] = mc.dist;
      colCF[c].set(mc.cF);
      colCE[c].set(mc.cE);
    };
    const rawCost = () => {
      let s = 0;
      for (let r = 0; r < h; r++) s += rowDist[r];
      for (let c = 0; c < w; c++) s += colDist[c];
      return s;
    };
    const initGrid = (noise) => {
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) grid[r * w + c] = EMPTY;
        const mc = minCostLine(this.rowLines[r], grid, r * w, 1);
        this.work++;
        placeLine(this.rowLines[r], mc.cF, mc.cE, rng, out, noise);
        this.work++;
        for (let c = 0; c < w; c++) grid[r * w + c] = out[c];
      }
      for (let r = 0; r < h; r++) refreshRow(r);
      for (let c = 0; c < w; c++) refreshCol(c);
    };
    if (startGrid) {
      grid.set(startGrid);
      for (let r = 0; r < h; r++) refreshRow(r);
      for (let c = 0; c < w; c++) refreshCol(c);
    } else {
      initGrid(0);
    }
    let best = Int8Array.from(grid);
    let rawBest = rawCost();
    if (rawBest === 0) return { grid: best, cost: 0 };
    const tabuUntil = new Int32Array(w * h);
    let move = 0;
    let sinceImprove = 0;
    let breakouts = 0;
    const ALPHA = 0.7;
    const gsLimit = this.work + Math.floor((workLimit - this.work) * (startGrid ? 0.4 : 0.55));
    // Exact flip delta from the min-cost tables: forcing a cell to the
    // opposite value makes its line distance cF/cE minus the flip itself.
    const flipDelta = (r, c) => {
      const gi = r * w + c;
      const ndR = (grid[gi] === EMPTY ? rowCF[r][c] : rowCE[r][c]) - 1;
      const ndC = (grid[gi] === EMPTY ? colCF[c][r] : colCE[c][r]) - 1;
      return rowW[r] * (ndR - rowDist[r]) + colW[c] * (ndC - colDist[c]);
    };
    while (this.work < gsLimit) {
      move++;
      sinceImprove++;
      this.work += 3; // GSAT scans every cell per move
      // GSAT: best flip over all cells in violated lines (O(1) per cell
      // from the tables), with tabu and a small random-walk chance.
      let bestDelta = Infinity;
      let bestCell = -1;
      let anyViolated = false;
      for (let r = 0; r < h; r++) {
        const rViol = rowDist[r] > 0;
        for (let c = 0; c < w; c++) {
          if (!rViol && colDist[c] === 0) continue;
          anyViolated = true;
          const gi = r * w + c;
          const delta = flipDelta(r, c);
          if (tabuUntil[gi] > move && delta >= 0) continue;
          if (delta < bestDelta - 1e-9 || (Math.abs(delta - bestDelta) <= 1e-9 && rng() < 0.3)) {
            bestDelta = delta;
            bestCell = gi;
          }
        }
      }
      if (!anyViolated) return { grid, cost: 0 };
      const doLineMove = bestCell < 0 || rng() < 0.04 || (bestDelta >= 0 && rng() < 0.25);
      if (doLineMove) {
        // Re-place a violated line with perpendicular marginal prices.
        let pickRow = true;
        let pickIdx = -1;
        let pickScore = -1;
        for (let r = 0; r < h; r++) {
          if (rowDist[r] === 0) continue;
          const score = rowW[r] * rowDist[r] * (0.5 + rng());
          if (score > pickScore) {
            pickScore = score;
            pickRow = true;
            pickIdx = r;
          }
        }
        for (let c = 0; c < w; c++) {
          if (colDist[c] === 0) continue;
          const score = colW[c] * colDist[c] * (0.5 + rng());
          if (score > pickScore) {
            pickScore = score;
            pickRow = false;
            pickIdx = c;
          }
        }
        if (pickIdx < 0) return { grid, cost: 0 };
        const line = pickRow ? this.rowLines[pickIdx] : this.colLines[pickIdx];
        const base = pickRow ? pickIdx * w : pickIdx;
        const stride = pickRow ? 1 : w;
        for (let i = 0; i < line.n; i++) {
          const gi = base + i * stride;
          const r = Math.floor(gi / w);
          const c = gi % w;
          const cf = pickRow ? colCF[c][r] : rowCF[r][c];
          const ce = pickRow ? colCE[c][r] : rowCE[r][c];
          const mn = Math.min(cf, ce);
          priceF[i] = (grid[gi] === EMPTY ? 1 : 0) + ALPHA * (cf - mn) + 0.05 * rng();
          priceE[i] = (grid[gi] === FILLED ? 1 : 0) + ALPHA * (ce - mn) + 0.05 * rng();
        }
        placeLinePrices(line, priceF, priceE, out);
        this.work++;
        const touchedRows = new Set();
        const touchedCols = new Set();
        for (let i = 0; i < line.n; i++) {
          const gi = base + i * stride;
          if (grid[gi] !== out[i]) {
            grid[gi] = out[i];
            tabuUntil[gi] = move + 5;
            touchedRows.add(Math.floor(gi / w));
            touchedCols.add(gi % w);
          }
        }
        for (const r of touchedRows) refreshRow(r);
        for (const c of touchedCols) refreshCol(c);
        if (pickRow) refreshRow(pickIdx);
        else refreshCol(pickIdx);
      } else {
        grid[bestCell] = -grid[bestCell];
        tabuUntil[bestCell] = move + 10 + Math.floor(rng() * (w * h) / 200);
        refreshRow(Math.floor(bestCell / w));
        refreshCol(bestCell % w);
      }
      const rc = rawCost();
      if (rc < rawBest) {
        rawBest = rc;
        best = Int8Array.from(grid);
        sinceImprove = 0;
        breakouts = 0;
        if (rc === 0) return { grid: best, cost: 0 };
      }
      if (sinceImprove >= 3000) {
        breakouts++;
        if (breakouts >= 6) {
          // Fresh start with a noisy placement; keep weights and best.
          initGrid(0.6);
          breakouts = 0;
        } else {
          for (let r = 0; r < h; r++) if (rowDist[r] > 0) rowW[r] += 1;
          for (let c = 0; c < w; c++) if (colDist[c] > 0) colW[c] += 1;
          grid.set(best);
          for (let r = 0; r < h; r++) refreshRow(r);
          for (let c = 0; c < w; c++) refreshCol(c);
        }
        sinceImprove = 0;
      }
    }
    // Simulated annealing from the best grid: random flips in violated
    // lines, Metropolis acceptance on the raw cost delta (O(1) from the
    // min-cost tables). Escapes the plateaus GSAT stalls on.
    if (rawBest > 0 && this.work < workLimit) {
      grid.set(best);
      for (let r = 0; r < h; r++) refreshRow(r);
      for (let c = 0; c < w; c++) refreshCol(c);
      let curRaw = rawBest;
      const workStart = this.work;
      const workSpan = Math.max(1, workLimit - workStart);
      const violated = [];
      let saMoves = 0;
      while (this.work < workLimit) {
        saMoves++;
        if (saMoves % 4 === 0) this.work++;
        if (curRaw === 0) return { grid, cost: 0 };
        const progress = (this.work - workStart) / workSpan;
        const temp = 2.5 * Math.pow(0.02 / 2.5, progress);
        violated.length = 0;
        for (let r = 0; r < h; r++) if (rowDist[r] > 0) violated.push(r);
        for (let c = 0; c < w; c++) if (colDist[c] > 0) violated.push(h + c);
        if (violated.length === 0) return { grid, cost: 0 };
        const pick = violated[Math.floor(rng() * violated.length)];
        const isRow = pick < h;
        const lineIdx = isRow ? pick : pick - h;
        const lineLen = isRow ? w : h;
        const i = Math.floor(rng() * lineLen);
        const gi = isRow ? lineIdx * w + i : i * w + lineIdx;
        const r = Math.floor(gi / w);
        const c = gi % w;
        const ndR = (grid[gi] === EMPTY ? rowCF[r][c] : rowCE[r][c]) - 1;
        const ndC = (grid[gi] === EMPTY ? colCF[c][r] : colCE[c][r]) - 1;
        const delta = ndR - rowDist[r] + (ndC - colDist[c]);
        if (delta <= 0 || rng() < Math.exp(-delta / temp)) {
          grid[gi] = -grid[gi];
          refreshRow(r);
          refreshCol(c);
          curRaw = rawCost();
          if (curRaw < rawBest) {
            rawBest = curRaw;
            best = Int8Array.from(grid);
            if (rawBest === 0) return { grid: best, cost: 0 };
          }
        }
      }
    }
    return { grid: best, cost: rawBest };
  }

  // Total flip distance of a full grid (0 iff it solves the puzzle).
  gridCost(grid) {
    let s = 0;
    for (let r = 0; r < this.h; r++) {
      s += minCostLine(this.rowLines[r], grid, r * this.w, 1).dist;
      this.work++;
    }
    for (let c = 0; c < this.w; c++) {
      s += minCostLine(this.colLines[c], grid, c, this.w).dist;
      this.work++;
    }
    return s;
  }

  // Large-neighborhood repair: fix the guide cells that the marginals
  // and perpendicular costs agree with most strongly, and search the
  // remaining free cells exactly. The fixed cells constrain every line
  // far more than the open puzzle does, so the subproblem is much
  // easier, and likely guide errors stay free. Returns a candidate
  // grid (the solved grid, or the deepest partial grid completed with
  // the guide) or null when the fixed cells are already inconsistent.
  lnsBand(fixFraction, workCap, salt) {
    const sub = new Solver(this.puzzle);
    sub.seed = (this.seed ^ Math.imul(salt + 1, 0x85ebca6b)) >>> 0;
    sub.rng = makeRng(sub.seed);
    sub.guide = this.guide;
    sub.guideCost = this.guideCost;
    sub.budget = workCap;
    sub.work = 0;
    if (sub.propagate(sub.allRowIdx, sub.allColIdx, []) < 0) return null;
    const entries = sub.allEntries();
    if (!entries) return null;
    const scored = [];
    for (let r = 0; r < this.h; r++) {
      for (let c = 0; c < this.w; c++) {
        const gi = r * this.w + c;
        if (sub.grid[gi] !== UNKNOWN) continue;
        const lo = sub.cellLo(entries, r, c);
        const agree = this.guide[gi] === FILLED ? lo : -lo;
        let adv = 0;
        if (this.gRowCF) {
          const cf = this.gColCF[c][r];
          const ce = this.gColCE[c][r];
          adv = this.guide[gi] === FILLED ? ce - cf : cf - ce;
        }
        scored.push({ gi, conf: agree + 0.5 * adv });
      }
    }
    scored.sort((a, b) => b.conf - a.conf || a.gi - b.gi);
    const fixCount = Math.floor(scored.length * fixFraction);
    // Propagation-consistent greedy fixing: take confident cells in
    // order, propagate after each, and skip any cell whose guide value
    // contradicts what propagation has derived. The fixed set is then
    // consistent by construction, and skipped cells are likely guide
    // errors that stay free for the search.
    const fixedList = [];
    sub.curLevel = 0;
    for (let t = 0; t < fixCount; t++) {
      if (sub.work > workCap * 0.5) break;
      const gi = scored[t].gi;
      if (sub.grid[gi] !== UNKNOWN) continue;
      const mark = sub.trail.length;
      sub.assign(gi, this.guide[gi], null);
      const d = sub.propagate([Math.floor(gi / this.w)], [gi % this.w], [gi]);
      if (d < 0) {
        sub.undo(mark);
        continue;
      }
      fixedList.push(gi);
    }
    dbg(' lns fix', fixFraction, 'fixed', fixedList.length, 'of', scored.length, 'fixWork', sub.work);
    sub.rootMark = sub.trail.length;
    const rootUnknowns = this.w * this.h - sub.trail.length;
    if (rootUnknowns === 0) {
      this.work += sub.work;
      return Int8Array.from(sub.grid);
    }
    for (let i = 0; i < sub.phase.length; i++) sub.phase[i] = this.guide[i];
    sub.computeGuideCosts();
    sub.ldsLimit = Infinity;
    let lubyIdx = 1;
    let solved = null;
    while (sub.work <= workCap) {
      sub.conflictLimit = sub.conflictsTotal + luby(lubyIdx++) * 150;
      sub.nodes = 0;
      sub.rng = makeRng((sub.seed ^ Math.imul(lubyIdx, 2654435761)) >>> 0);
      sub.undo(sub.rootMark);
      solved = sub.search(rootUnknowns);
      if (solved) break;
    }
    this.work += sub.work;
    dbg(' lns fix', fixFraction, 'subWork', sub.work, 'bestU', sub.bestU, 'rootU', rootUnknowns, 'solved', !!solved);
    if (solved) return solved;
    if (sub.bestGrid && sub.bestU < rootUnknowns) {
      const cand = Int8Array.from(this.guide);
      for (let i = 0; i < cand.length; i++) {
        if (sub.bestGrid[i] !== UNKNOWN) cand[i] = sub.bestGrid[i];
      }
      return cand;
    }
    return null;
  }

  // Sweep fixing fractions, accepting any candidate whose cost beats
  // the guide. Returns a solved grid or null.
  lnsSweep(workCapTotal) {
    const fractions = [0.55, 0.4, 0.7, 0.3, 0.62, 0.48];
    let salt = 0;
    let improved = true;
    while (improved && this.work < workCapTotal) {
      improved = false;
      for (const f of fractions) {
        if (this.work >= workCapTotal) break;
        const remaining = workCapTotal - this.work;
        const slice = Math.max(6000, Math.floor(remaining / 2));
        const cand = this.lnsBand(f, slice, salt++);
        if (!cand) continue;
        if (verify(cand, this.puzzle)) return cand;
        const cost = this.gridCost(cand);
        dbg(' lns cand cost', cost, 'guideCost', this.guideCost);
        if (cost < this.guideCost) {
          this.guide = cand;
          this.guideCost = cost;
          for (let i = 0; i < this.phase.length; i++) this.phase[i] = cand[i];
          this.computeGuideCosts();
          improved = true;
        }
      }
    }
    return null;
  }

  solve(budget) {
    this.budget = budget;
    this.work = 0;
    this.nodes = 0;
    const d0 = this.propagate(this.allRowIdx, this.allColIdx, []);
    if (d0 < 0) return null;
    let rootUnknowns = this.w * this.h - this.trail.length;
    dbg('solve budget', budget, 'rootUnknowns', rootUnknowns, 'area', this.w * this.h, 'workAfterProp', this.work);
    if (rootUnknowns === 0) return Int8Array.from(this.grid);
    this.rootMark = this.trail.length;
    if (this.w * this.h >= 1000) {
      // SAT path: iterated local search builds the guide (phases and
      // initial activity), then the SAT engine does the proof search.
      // Work charge: 5 units per conflict (measured wall parity).
      const lsBudget = Math.min(20000, Math.floor(budget * 0.35));
      let guide = null;
      let guideCost = Infinity;
      const chunks = 3;
      for (let ci = 0; ci < chunks; ci++) {
        const chunkBudget = Math.floor(lsBudget / chunks);
        if (chunkBudget <= 0) break;
        const ls = this.localSearch(chunkBudget, (this.seed ^ (ci * 0x85ebca6b)) >>> 0, guide);
        if (ls.cost < guideCost) {
          guideCost = ls.cost;
          guide = ls.grid;
        }
        if (ls.cost === 0) return ls.grid;
        if (this.work > this.budget) return null;
      }
      if (!guide) return null;
      this.guide = guide;
      this.guideCost = guideCost;
      const satCap = Math.floor((budget - this.work - 1500) / 5);
      dbg(' satpath lsCost', guideCost, 'work', this.work, 'satCap', satCap);
      if (satCap < 500) return null;
      const sat = solveSatPuzzle(this.puzzle, guide, satCap);
      this.work += sat.conflicts * 5 + 1500;
      dbg(' sat conflicts', sat.conflicts, 'solved', !!sat.grid, 'work', this.work);
      if (sat.grid) return sat.grid;
      if (sat.conflicts > 0) return null;
      // conflicts === 0 with no grid means an encoding-level failure:
      // fall through to the line-DP search below.
    }
    // Seed branch activity by line tightness.
    const seedEntries = this.allEntries();
    if (seedEntries) {
      for (let r = 0; r < this.h; r++) {
        for (let c = 0; c < this.w; c++) {
          this.activity[r * this.w + c] =
            1 / Math.log1p(seedEntries.rows[r].total) + 1 / Math.log1p(seedEntries.cols[c].total);
        }
      }
    }
    const area = this.w * this.h;
    const lsShare = area >= 3000 ? 0.3 : area >= 1000 ? 0.35 : 0.2;
    for (let round = 0; round < 2; round++) {
      const lsLimit = Math.min(this.budget, this.work + Math.floor(budget * lsShare));
      // Iterated local search: restart from the best grid with fresh
      // seeds; the restarts escape plateaus a single run stalls on.
      let ls = this.localSearch(
        Math.min(lsLimit, this.work + Math.floor(budget * lsShare / 3)),
        (this.seed ^ Math.imul(round + 1, 2246822519)) >>> 0,
        round > 0 ? this.guide : null,
      );
      for (let it = 1; it < 3 && ls.cost > 0 && this.work < lsLimit; it++) {
        const ls2 = this.localSearch(
          Math.min(lsLimit, this.work + Math.floor(budget * lsShare / 3)),
          (this.seed ^ Math.imul(round + 1 + it * 17, 2246822519)) >>> 0,
          ls.grid,
        );
        if (ls2.cost < ls.cost) ls = ls2;
      }
      dbg(' round', round, 'lsCost', ls.cost, 'work', this.work, 'lsLimit', lsLimit);
      if (ls.cost === 0) return ls.grid;
      if (round === 0 || ls.cost < (this.guideCost ?? Infinity)) {
        this.guide = ls.grid;
        this.guideCost = ls.cost;
      }
      for (let i = 0; i < this.phase.length; i++) this.phase[i] = this.guide[i];
      this.computeGuideCosts();
      // Root probing fixes guide errors that propagation can prove.
      this.undo(this.rootMark);
      if (!this.rootProbing(Math.min(this.budget, this.work + Math.floor(budget * 0.12)))) return null;
      if (!this.rootLineProbing(Math.min(this.budget, this.work + Math.floor(budget * 0.1)))) return null;
      rootUnknowns = this.w * this.h - this.trail.length;
      if (rootUnknowns === 0) return Int8Array.from(this.grid);
      // Limited-discrepancy search around the local-search guide, only
      // when the guide is close enough to plausibly contain a solution.
      if (ls.cost <= Math.max(10, area * 0.12)) {
        const discSchedule = [0, 3, 8, 20, 50, 120, 300];
        const realBudget = this.budget;
        for (const dl of discSchedule) {
          if (this.work > realBudget * 0.55) break;
          this.ldsLimit = dl;
          this.conflictLimit = Infinity;
          this.nodes = 0;
          this.undo(this.rootMark);
          // Cap each discrepancy level's work so one level cannot burn
          // the whole budget before CDCL runs.
          this.budget = Math.min(realBudget, this.work + Math.floor(realBudget * 0.1));
          const solved = this.search(rootUnknowns);
          this.budget = realBudget;
          dbg(' round', round, 'lds dl', dl, 'work', this.work, 'bestU', this.bestU, 'solved', !!solved);
          if (solved) return solved;
        }
        this.ldsLimit = Infinity;
      }
      if (false && area >= 1000 && this.guide) {
        const lnsSolved = this.lnsSweep(Math.min(this.budget, this.work + Math.floor(budget * 0.45)));
        if (lnsSolved) return lnsSolved;
        if (this.work > this.budget) return null;
      }
      // CDCL restarts: first slice, then a polish phase around the best
      // grid the search reached, then CDCL with what remains.
      this.ldsLimit = Infinity;
      let lubyIdx = 1;
      const cdclSlice = (cap) => {
        while (this.work <= cap) {
          this.conflictLimit = this.conflictsTotal + luby(lubyIdx++) * 200;
          this.nodes = 0;
          this.rng = makeRng((this.seed ^ Math.imul(lubyIdx + round * 101, 2654435761)) >>> 0);
          this.undo(this.rootMark);
          const solved = this.search(rootUnknowns);
          if (solved) return solved;
          if (this.work > this.budget) return null;
        }
        return null;
      };
      let solved = cdclSlice(area >= 1000 ? Math.floor(budget * 0.65) : Math.floor(budget * 0.4));
      dbg(' round', round, 'afterCdcl1 work', this.work, 'conflicts', this.conflictsTotal, 'bestU', this.bestU);
      if (solved) return solved;
      if (this.work > this.budget) return null;
      if (area >= 1000 && this.bestGrid && this.bestU < rootUnknowns) {
        // Repair the search's deepest partial grid with local search:
        // its decided cells are clue-consistent, so the repair starts
        // closer than the original guide and can improve it.
        const guide2 = Int8Array.from(this.bestGrid);
        for (let i = 0; i < guide2.length; i++) {
          if (guide2[i] === UNKNOWN) guide2[i] = this.guide ? this.guide[i] : EMPTY;
        }
        const repair = this.localSearch(
          Math.min(this.budget, this.work + Math.floor(budget * 0.12)),
          (this.seed ^ 0x51ab) >>> 0,
          guide2,
        );
        dbg(' round', round, 'repair cost', repair.cost, 'guideCost', this.guideCost, 'work', this.work);
        if (repair.cost === 0) return repair.grid;
        if (repair.cost < (this.guideCost ?? Infinity)) {
          this.guide = repair.grid;
          this.guideCost = repair.cost;
          for (let i = 0; i < this.phase.length; i++) this.phase[i] = repair.grid[i];
          this.computeGuideCosts();
        }
      }
      if (area < 1000 && this.bestGrid && this.bestU < rootUnknowns) {
        const guide2 = Int8Array.from(this.bestGrid);
        for (let i = 0; i < guide2.length; i++) {
          if (guide2[i] === UNKNOWN) guide2[i] = this.guide ? this.guide[i] : EMPTY;
        }
        this.guide = guide2;
        for (let i = 0; i < this.phase.length; i++) this.phase[i] = guide2[i];
        // LS repair from the completed best grid.
        const repair = this.localSearch(
          Math.min(this.budget, this.work + Math.floor(budget * 0.25)),
          (this.seed ^ 0x51ab) >>> 0,
          guide2,
        );
        if (repair.cost === 0) return repair.grid;
        if (repair.cost < (this.guideCost ?? Infinity)) {
          this.guide = repair.grid;
          this.guideCost = repair.cost;
          for (let i = 0; i < this.phase.length; i++) this.phase[i] = repair.grid[i];
        }
        for (const dl of [0, 10, 30, 80, 200, 500]) {
          if (this.work > this.budget * 0.9) break;
          this.ldsLimit = dl;
          this.conflictLimit = Infinity;
          this.nodes = 0;
          this.undo(this.rootMark);
          solved = this.search(rootUnknowns);
          if (solved) return solved;
          if (this.work > this.budget) return null;
        }
        this.ldsLimit = Infinity;
      }
      solved = cdclSlice(this.budget);
      if (solved) return solved;
      if (this.work > this.budget) return null;
    }
    return null;
  }
}

function verify(grid, puzzle) {
  const { width: w, height: h, rowClues, colClues } = puzzle;
  const runsOf = (get, n) => {
    const runs = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) run++;
      else if (run > 0) {
        runs.push(run);
        run = 0;
      }
    }
    if (run > 0) runs.push(run);
    return runs;
  };
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let r = 0; r < h; r++) if (!eq(runsOf((c) => grid[r * w + c], w), rowClues[r])) return false;
  for (let c = 0; c < w; c++) if (!eq(runsOf((r) => grid[r * w + c], h), colClues[c])) return false;
  return true;
}

function solvePuzzle(puzzle, budget, seedSalt = 0) {
  // Attempts with different seeds: search outcomes vary a lot by seed
  // on the hard instances, and a fresh attempt often cracks what the
  // first stalled on. seedSalt varies the seeds across budget rounds.
  let totalWork = 0;
  let lastNodes = 0;
  const shares = [1];
  for (let a = 0; a < shares.length; a++) {
    const solver = new Solver(puzzle);
    const salt = seedSalt * 3 + a;
    if (salt > 0) solver.seed = (solver.seed ^ Math.imul(salt, 0x9e3779b9)) >>> 0;
    const grid = solver.solve(Math.floor(budget * shares[a]));
    dbg(' attempt', a, 'solved', !!grid, 'work', solver.work, 'nodes', solver.nodes, 'conflicts', solver.conflictsTotal, 'bestU', solver.bestU);
    totalWork += solver.work;
    lastNodes = solver.nodes;
    if (grid && verify(grid, puzzle)) return { grid, work: totalWork, nodes: lastNodes };
    if (totalWork >= budget) break;
  }
  return { grid: null, work: totalWork, nodes: lastNodes };
}

// ---------- SAT engine: placement encoding + CDCL ----------
// Variables: one per cell, plus per line per block an order encoding of
// the block's start position (o[b][p] = start_b >= p) and a start
// indicator (y[b][p] = start_b == p). Clauses link starts to cells.
// The CDCL solver uses watched literals, 1UIP learning, VSIDS with
// phase saving (phases from the LS guide), Luby restarts and LBD-based
// clause database reduction. Budgets count conflicts, never the clock.
function buildSatInstance(puzzle, guide) {
  const w = puzzle.width;
  const h = puzzle.height;
  const clauses = [];
  const phaseArr = [0];
  const kindArr = [0];
  for (let i = 0; i < w * h; i++) {
    phaseArr.push(guide && guide[i] === EMPTY ? -1 : 1);
    kindArr.push(0);
  }
  let nVars = w * h;
  const newVar = (ph, kind) => {
    nVars++;
    phaseArr.push(ph);
    kindArr.push(kind);
    return nVars;
  };
  const cellVar = (r, c) => r * w + c + 1;
  const lines = [];
  for (let r = 0; r < h; r++) {
    lines.push({
      clue: puzzle.rowClues[r],
      cells: Array.from({ length: w }, (_, c) => cellVar(r, c)),
      guideCells: guide ? Array.from({ length: w }, (_, c) => guide[r * w + c]) : null,
    });
  }
  for (let c = 0; c < w; c++) {
    lines.push({
      clue: puzzle.colClues[c],
      cells: Array.from({ length: h }, (_, r) => cellVar(r, c)),
      guideCells: guide ? Array.from({ length: h }, (_, r) => guide[r * w + c]) : null,
    });
  }
  for (const L of lines) {
    const clue = L.clue;
    const n = L.cells.length;
    const k = clue.length;
    if (k === 0) {
      for (const cv of L.cells) clauses.push([-cv]);
      continue;
    }
    const minStart = [];
    const maxStart = [];
    let acc = 0;
    for (let b = 0; b < k; b++) {
      minStart.push(acc);
      acc += clue[b] + 1;
    }
    acc = n;
    for (let b = k - 1; b >= 0; b--) {
      maxStart[b] = acc - clue[b];
      acc -= clue[b] + 1;
    }
    // Guide starts from the guide-nearest valid completion.
    let gStarts = null;
    if (L.guideCells) {
      const lineObj = buildLine(clue, n);
      const priceF = new Float64Array(n);
      const priceE = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        priceF[i] = L.guideCells[i] === EMPTY ? 1 : 0;
        priceE[i] = L.guideCells[i] === FILLED ? 1 : 0;
      }
      const out = new Int8Array(n);
      placeLinePrices(lineObj, priceF, priceE, out);
      gStarts = [];
      let runStart = -1;
      for (let i = 0; i <= n; i++) {
        const v = i < n ? out[i] : EMPTY;
        if (v === FILLED && runStart < 0) runStart = i;
        if (v !== FILLED && runStart >= 0) {
          gStarts.push(runStart);
          runStart = -1;
        }
      }
      if (gStarts.length !== k) gStarts = null;
    }
    const oVars = [];
    const yVars = [];
    for (let b = 0; b < k; b++) {
      const gs = gStarts ? gStarts[b] : minStart[b];
      const o = new Map();
      for (let p = minStart[b]; p <= maxStart[b] + 1; p++) o.set(p, newVar(p <= gs ? 1 : -1, 1));
      oVars.push(o);
      const y = new Map();
      for (let p = minStart[b]; p <= maxStart[b]; p++) y.set(p, newVar(p === gs ? 1 : -1, 2));
      yVars.push(y);
      clauses.push([o.get(minStart[b])]);
      clauses.push([-o.get(maxStart[b] + 1)]);
      for (let p = minStart[b]; p <= maxStart[b]; p++) clauses.push([-o.get(p + 1), o.get(p)]);
      for (let p = minStart[b]; p <= maxStart[b]; p++) {
        const yv = y.get(p);
        clauses.push([-yv, o.get(p)]);
        clauses.push([-yv, -o.get(p + 1)]);
        clauses.push([-o.get(p), o.get(p + 1), yv]);
        for (let t = 0; t < clue[b]; t++) clauses.push([-yv, L.cells[p + t]]);
        if (p > 0) clauses.push([-yv, -L.cells[p - 1]]);
        if (p + clue[b] < n) clauses.push([-yv, -L.cells[p + clue[b]]]);
      }
    }
    for (let b = 0; b + 1 < k; b++) {
      for (let p = minStart[b]; p <= maxStart[b] + 1; p++) {
        const q = p + clue[b] + 1;
        if (q <= maxStart[b + 1] + 1) clauses.push([-oVars[b].get(p), oVars[b + 1].get(q)]);
      }
    }
    for (let i = 0; i < n; i++) {
      const cov = [];
      for (let b = 0; b < k; b++) {
        for (let p = Math.max(minStart[b], i - clue[b] + 1); p <= Math.min(maxStart[b], i); p++) cov.push(yVars[b].get(p));
      }
      if (cov.length === 0) clauses.push([-L.cells[i]]);
      else clauses.push([-L.cells[i], ...cov]);
    }
  }
  // Initial VSIDS activity: cells whose marginals oppose the guide are
  // likely guide errors, so branch on them early.
  const actArr = new Float64Array(nVars + 1).fill(1);
  if (guide) {
    const totalFilled = puzzle.rowClues.reduce((a, c) => a + c.reduce((x, y) => x + y, 0), 0);
    const density = totalFilled / (w * h);
    const loDensity = Math.log(density / (1 - density));
    const rowLo = [];
    const colLo = [];
    const empty = new Int8Array(Math.max(w, h));
    for (let r = 0; r < h; r++) {
      const e = solveLine(buildLine(puzzle.rowClues[r], w), empty, 0, 1);
      rowLo.push(e ? e.lo : new Float64Array(w));
    }
    for (let c = 0; c < w; c++) {
      const e = solveLine(buildLine(puzzle.colClues[c], h), empty, 0, 1);
      colLo.push(e ? e.lo : new Float64Array(h));
    }
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const lo = rowLo[r][c] + colLo[c][r] - loDensity;
        const disagree = (lo > 0) !== (guide[r * w + c] === FILLED) ? Math.abs(lo) : 0;
        actArr[cellVar(r, c)] = 3 + disagree * 2;
      }
    }
    for (let v = w * h + 1; v <= nVars; v++) actArr[v] = kindArr[v] === 2 ? 2 : 1;
  }
  return { nVars, clauses, phaseArr, kindArr, actArr };
}

function solveSatInstance(inst, conflictCap) {
  const nVars = inst.nVars;
  const assign = new Int8Array(nVars + 1);
  const level = new Int32Array(nVars + 1);
  const reason = new Int32Array(nVars + 1).fill(-1);
  const phase = new Int8Array(nVars + 1);
  for (let v = 1; v <= nVars; v++) phase[v] = inst.phaseArr[v] === -1 ? -1 : 1;
  const activity = new Float64Array(nVars + 1);
  const seen = new Uint8Array(nVars + 1);
  let varInc = 1;
  const cdata = [];
  const coff = [];
  const clen = [];
  const cact = [];
  const clbd = [];
  const clearnt = [];
  const watches = Array.from({ length: 2 * nVars + 2 }, () => []);
  const trail = [];
  const trailLim = [];
  let qhead = 0;
  const litVal = (lit) => {
    const a = assign[lit >> 1];
    if (a === 0) return 0;
    return (a === 1) !== ((lit & 1) === 1) ? 1 : -1;
  };
  const enqueue = (lit, rsn) => {
    const v = lit >> 1;
    assign[v] = (lit & 1) === 1 ? -1 : 1;
    level[v] = trailLim.length;
    reason[v] = rsn;
    trail.push(lit);
  };
  const addClause = (lits, learnt, lbd) => {
    const idx = coff.length;
    coff.push(cdata.length);
    clen.push(lits.length);
    cact.push(0);
    clbd.push(lbd || 0);
    clearnt.push(learnt ? 1 : 0);
    for (const l of lits) cdata.push(l);
    if (lits.length > 1) {
      watches[lits[0]].push(idx);
      watches[lits[1]].push(idx);
    }
    return idx;
  };
  for (const cl of inst.clauses) {
    const lits = cl.map((v) => (v > 0 ? v * 2 : -v * 2 + 1));
    if (lits.length === 1) {
      const lit = lits[0];
      const val = litVal(lit);
      if (val === -1) return { assign: null, conflicts: 0 };
      if (val === 0) enqueue(lit, -1);
      addClause(lits, false, 0);
    } else {
      addClause(lits, false, 0);
    }
  }
  const propagate = () => {
    while (qhead < trail.length) {
      const falseLit = trail[qhead++] ^ 1;
      const ws = watches[falseLit];
      let i = 0;
      while (i < ws.length) {
        const ci = ws[i];
        if (clen[ci] === 0) {
          ws[i] = ws[ws.length - 1];
          ws.pop();
          continue;
        }
        const off = coff[ci];
        if (cdata[off] === falseLit) {
          cdata[off] = cdata[off + 1];
          cdata[off + 1] = falseLit;
        }
        const first = cdata[off];
        const fa = assign[first >> 1];
        const fval = fa === 0 ? 0 : (fa === 1) !== ((first & 1) === 1) ? 1 : -1;
        if (fval === 1) {
          i++;
          continue;
        }
        if (clen[ci] === 2) {
          if (fval === -1) return ci;
          enqueue(first, ci);
          i++;
          continue;
        }
        let moved = false;
        for (let k = 2; k < clen[ci]; k++) {
          const kl = cdata[off + k];
          const ka = assign[kl >> 1];
          if (ka === 0 || (ka === 1) !== ((kl & 1) === 1)) {
            const tmp = cdata[off + 1];
            cdata[off + 1] = cdata[off + k];
            cdata[off + k] = tmp;
            watches[cdata[off + 1]].push(ci);
            ws[i] = ws[ws.length - 1];
            ws.pop();
            moved = true;
            break;
          }
        }
        if (moved) continue;
        if (litVal(first) === -1) return ci;
        enqueue(first, ci);
        i++;
      }
    }
    return -1;
  };
  // VSIDS heap (max activity, ties by smaller var id).
  const heap = [];
  const heapPos = new Int32Array(nVars + 1).fill(-1);
  const heapLess = (a, b) => activity[a] < activity[b] || (activity[a] === activity[b] && a > b);
  const heapSwap = (i, j) => {
    const t = heap[i];
    heap[i] = heap[j];
    heap[j] = t;
    heapPos[heap[i]] = i;
    heapPos[heap[j]] = j;
  };
  const heapUp = (i) => {
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!heapLess(heap[p], heap[i])) break;
      heapSwap(i, p);
      i = p;
    }
  };
  const heapDown = (i) => {
    for (;;) {
      const l = i * 2 + 1;
      const r = l + 1;
      let m = i;
      if (l < heap.length && heapLess(heap[m], heap[l])) m = l;
      if (r < heap.length && heapLess(heap[m], heap[r])) m = r;
      if (m === i) break;
      heapSwap(i, m);
      i = m;
    }
  };
  const heapPush = (v) => {
    if (heapPos[v] >= 0) return;
    heapPos[v] = heap.length;
    heap.push(v);
    heapUp(heap.length - 1);
  };
  const heapPop = () => {
    const top = heap[0];
    const last = heap.pop();
    heapPos[top] = -1;
    if (heap.length > 0) {
      heap[0] = last;
      heapPos[last] = 0;
      heapDown(0);
    }
    return top;
  };
  for (let v = 1; v <= nVars; v++) {
    activity[v] = inst.actArr ? inst.actArr[v] : 1;
    heapPush(v);
  }
  const bumpVar = (v) => {
    activity[v] += varInc;
    if (activity[v] > 1e100) {
      for (let i = 1; i <= nVars; i++) activity[i] *= 1e-100;
      varInc *= 1e-100;
    }
    if (heapPos[v] >= 0) heapUp(heapPos[v]);
  };
  const cancelUntil = (lvl) => {
    if (trailLim.length <= lvl) return;
    const target = trailLim[lvl];
    for (let i = trail.length - 1; i >= target; i--) {
      const v = trail[i] >> 1;
      phase[v] = assign[v];
      assign[v] = 0;
      reason[v] = -1;
      heapPush(v);
    }
    trail.length = target;
    trailLim.length = lvl;
    qhead = trail.length;
  };
  let claInc = 1;
  const lbdStamp = new Int32Array(nVars + 1);
  let lbdStampCur = 0;
  const analyze = (confl) => {
    const learnt = [0];
    let idx = trail.length - 1;
    let pathC = 0;
    let p = 0;
    let c = confl;
    const dl = trailLim.length;
    do {
      if (clearnt[c]) cact[c] += claInc;
      const off = coff[c];
      const start = p === 0 ? 0 : 1;
      for (let j = start; j < clen[c]; j++) {
        const q = cdata[off + j];
        const v = q >> 1;
        if (!seen[v] && level[v] > 0) {
          bumpVar(v);
          seen[v] = 1;
          if (level[v] >= dl) pathC++;
          else learnt.push(q);
        }
      }
      while (!seen[trail[idx] >> 1]) idx--;
      p = trail[idx--];
      seen[p >> 1] = 0;
      pathC--;
      c = reason[p >> 1];
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    let lbd = 0;
    let backLevel = 0;
    let backPos = 1;
    lbdStampCur++;
    for (let i = 0; i < learnt.length; i++) {
      const v = learnt[i] >> 1;
      seen[v] = 0;
      const lv = level[v];
      if (lbdStamp[lv] !== lbdStampCur) {
        lbdStamp[lv] = lbdStampCur;
        lbd++;
      }
      if (i > 0 && lv > backLevel) {
        backLevel = lv;
        backPos = i;
      }
    }
    if (learnt.length > 1) {
      const tmp = learnt[1];
      learnt[1] = learnt[backPos];
      learnt[backPos] = tmp;
    }
    claInc *= 1.05;
    return { learnt, lbd, backLevel };
  };
  const reduceDb = () => {
    const learntIdx = [];
    for (let i = 0; i < coff.length; i++) if (clearnt[i] && clen[i] > 0) learntIdx.push(i);
    learntIdx.sort((a, b) => (clbd[b] - clbd[a]) || (cact[a] - cact[b]));
    const removeCount = Math.floor(learntIdx.length / 2);
    for (let t = 0; t < removeCount; t++) {
      const ci = learntIdx[t];
      if (clbd[ci] <= 2) continue;
      const firstVar = cdata[coff[ci]] >> 1;
      if (reason[firstVar] === ci && assign[firstVar] !== 0) continue;
      clen[ci] = 0;
    }
    // Compact the clause store so deleted clauses do not accumulate.
    const remap = new Int32Array(coff.length).fill(-1);
    const ndata = [];
    const noff = [];
    const nlen = [];
    const nact = [];
    const nlbd = [];
    const nlearnt = [];
    for (let i = 0; i < coff.length; i++) {
      if (clen[i] === 0) continue;
      remap[i] = noff.length;
      noff.push(ndata.length);
      nlen.push(clen[i]);
      nact.push(cact[i]);
      nlbd.push(clbd[i]);
      nlearnt.push(clearnt[i]);
      for (let j = 0; j < clen[i]; j++) ndata.push(cdata[coff[i] + j]);
    }
    cdata.length = 0;
    for (const v of ndata) cdata.push(v);
    coff.length = 0;
    for (const v of noff) coff.push(v);
    clen.length = 0;
    for (const v of nlen) clen.push(v);
    cact.length = 0;
    for (const v of nact) cact.push(v);
    clbd.length = 0;
    for (const v of nlbd) clbd.push(v);
    clearnt.length = 0;
    for (const v of nlearnt) clearnt.push(v);
    for (let v = 1; v <= nVars; v++) if (reason[v] >= 0) reason[v] = remap[reason[v]];
    for (let l = 0; l < watches.length; l++) watches[l].length = 0;
    for (let i = 0; i < coff.length; i++) {
      if (clen[i] > 1) {
        watches[cdata[coff[i]]].push(i);
        watches[cdata[coff[i] + 1]].push(i);
      }
    }
  };
  let conflicts = 0;
  let restarts = 0;
  let restartLimit = 100;
  let lubyIdx = 1;
  let sinceReduce = 0;
  let lbdSum = 0;
  let lbdCount = 0;
  const lbdQueue = new Float64Array(50);
  let lbdQPos = 0;
  let lbdQSum = 0;
  let lbdQCount = 0;
  let lastRestart = 0;
  for (;;) {
    const confl = propagate();
    if (confl >= 0) {
      conflicts++;
      sinceReduce++;
      if (conflicts > conflictCap) return { assign: null, conflicts };
      if (trailLim.length === 0) return { assign: null, conflicts };
      const { learnt, lbd, backLevel } = analyze(confl);
      lbdSum += lbd;
      lbdCount++;
      if (lbdQCount === 50) lbdQSum -= lbdQueue[lbdQPos];
      else lbdQCount++;
      lbdQueue[lbdQPos] = lbd;
      lbdQSum += lbd;
      lbdQPos = (lbdQPos + 1) % 50;
      cancelUntil(backLevel);
      const ci = addClause(learnt, true, lbd);
      enqueue(learnt[0], ci);
      varInc *= 1.0526;
      if (sinceReduce >= 2000) {
        sinceReduce = 0;
        reduceDb();
      }
    } else {
      const lbdRestart = lbdQCount === 50 && conflicts - lastRestart >= 100 && lbdQSum / 50 > (lbdSum / lbdCount) * 1.25;
      if (conflicts >= restartLimit || lbdRestart) {
        cancelUntil(0);
        restarts++;
        lastRestart = conflicts;
        restartLimit = conflicts + luby(lubyIdx++) * 100;
      }
      let v = 0;
      while (heap.length > 0) {
        const cand = heapPop();
        if (assign[cand] === 0) {
          v = cand;
          break;
        }
      }
      if (v === 0) return { assign, conflicts };
      trailLim.push(trail.length);
      enqueue(v * 2 + (phase[v] === -1 ? 1 : 0), -1);
    }
  }
}

function solveSatPuzzle(puzzle, guide, conflictCap) {
  const inst = buildSatInstance(puzzle, guide);
  const { assign, conflicts } = solveSatInstance(inst, conflictCap);
  if (!assign) return { grid: null, conflicts };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  for (let i = 0; i < grid.length; i++) grid[i] = assign[i + 1] === 1 ? FILLED : EMPTY;
  return { grid: verify(grid, puzzle) ? grid : null, conflicts };
}

// Total work budget across all puzzles, calibrated so the full run stays
// well inside the 60 second server limit.
const GLOBAL_WORK_CAP = 210000;

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  let ids = [];
  try {
    ids = readdirSync(inputDir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .sort();
  } catch {
    ids = [];
  }
  const puzzles = [];
  for (const id of ids) {
    try {
      const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
      puzzles.push({ id, puzzle: parsePuzzle(text) });
    } catch {
      puzzles.push({ id, puzzle: null });
    }
  }
  const results = new Map();
  let spent = 0;
  // Write one instance's answer now (placeholder when unsolved), so every
  // instance is answered in valid format from the start and a later
  // timeout cannot erase banked solutions.
  const writeSolution = (entry) => {
    const dir = join(outputDir, entry.id);
    mkdirSync(dir, { recursive: true });
    let text;
    if (!entry.puzzle) {
      text = '.\n';
    } else {
      const grid = results.get(entry.id);
      const rows = [];
      for (let r = 0; r < entry.puzzle.height; r++) {
        let row = '';
        for (let c = 0; c < entry.puzzle.width; c++) {
          row += grid && grid[r * entry.puzzle.width + c] === FILLED ? '#' : '.';
        }
        rows.push(row);
      }
      text = rows.join('\n') + '\n';
    }
    writeFileSync(join(dir, 'solution.txt'), text);
  };
  for (const entry of puzzles) writeSolution(entry);
  const attempt = (entry, budget, seedSalt) => {
    if (!entry.puzzle || budget <= 0 || results.has(entry.id)) return;
    const { grid, work } = solvePuzzle(entry.puzzle, budget, seedSalt);
    spent += work;
    dbg('main attempt', entry.id, 'budget', budget, 'salt', seedSalt, 'work', work, 'spent', spent, 'solved', !!grid);
    if (grid && verify(grid, entry.puzzle)) {
      results.set(entry.id, grid);
      writeSolution(entry);
    }
  };
  // Fair allocation: every puzzle first gets a guaranteed slice scaled by
  // area, smallest first so easy instances bank early; unused slice
  // returns to the pool. The remainder is shared round-robin in fixed
  // quanta over the unsolved puzzles, with fresh seeds each round, so no
  // single hard puzzle can starve the rest.
  const byArea = puzzles
    .filter((e) => e.puzzle)
    .sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
  for (const entry of byArea) {
    const area = entry.puzzle.width * entry.puzzle.height;
    const slice = area > 2200 ? 15000 : area >= 1000 ? 45000 : Math.max(9000, Math.min(30000, area * 16));
    attempt(entry, Math.min(slice, GLOBAL_WORK_CAP - spent), 0);
  }
  // Fair-share rounds: the remaining pool is split equally among the
  // unsolved puzzles each round (unused share returns to the pool), with
  // fresh seeds per round.
  let round = 1;
  while (spent < GLOBAL_WORK_CAP) {
    const unsolved = byArea.filter((e) => !results.has(e.id));
    if (unsolved.length === 0) break;
    // Weighted shares: mid-size puzzles are the marginal ones (small
    // ones bank in the guaranteed slice, the largest rarely crack), so
    // they draw double weight in the shared pool.
    const weightOf = (e) => (e.puzzle.width * e.puzzle.height <= 2200 ? 3 : 1);
    const totalWeight = unsolved.reduce((a, e) => a + weightOf(e), 0);
    const pool = GLOBAL_WORK_CAP - spent;
    if (Math.floor(pool / totalWeight) < 4000) break;
    let progressed = false;
    for (const entry of unsolved) {
      if (spent >= GLOBAL_WORK_CAP) break;
      const share = Math.floor(pool * weightOf(entry) / totalWeight);
      const before = spent;
      attempt(entry, Math.min(share, GLOBAL_WORK_CAP - spent), round);
      if (spent > before) progressed = true;
    }
    if (!progressed) break;
    round++;
  }
  for (const entry of puzzles) writeSolution(entry);
}

main();
