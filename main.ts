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
      this.cacheSet(line, a, b, entry);
      if (entry) this.cacheSet(line, entry.hashA, entry.hashB, entry);
    }
    line.cachedEntry = entry;
    line.cachedVersion = line.version;
    return entry;
  }

  allEntries() {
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
      while (watchQueue.length > 0) {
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

  storeNogood(cells, vals, maxSize = 64) {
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
    if (this.nogoods.length > 6000) {
      // Keep low-LBD nogoods first, then the most recent.
      this.nogoods.sort((a, b) => (a.lbd - b.lbd) || (b.activity - a.activity));
      this.nogoods.length = 3000;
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
      const minimal = qx(new Set(), positions);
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
    this.storeNogood(uip, uip.map((c) => grid[c]), 128);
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

  pickBranchCells(entries, k) {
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
      if (L && L.entry.total <= 32 && this.ldsLimit === Infinity) {
        const comps = this.enumerateCompletions(L, 64);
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
          if (survivors.length === 0) {
            this.backjumpTarget = frame.level - 1;
            return 'dead';
          }
          if (survivors.length > 1) {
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
          const progComps = survComps.filter((comp, ci) => survivors[ci].unknowns < frame.unknowns);
          if (progComps.length > 0) {
            frame.branch = { kind: 'comps', L, comps: progComps, pos: 0 };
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
        return { mark: this.trail.length, unknowns: frame.unknowns - d0 - d1, branch: null, entered: false, disc: frame.disc ?? 0, level: frame.level + 1 };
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
        if (saMoves % 20 === 0) this.work++;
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

  solve(budget) {
    this.budget = budget;
    this.work = 0;
    this.nodes = 0;
    const d0 = this.propagate(this.allRowIdx, this.allColIdx, []);
    if (d0 < 0) return null;
    let rootUnknowns = this.w * this.h - this.trail.length;
    if (rootUnknowns === 0) return Int8Array.from(this.grid);
    this.rootMark = this.trail.length;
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
    const lsShare = area >= 3000 ? 0.15 : area >= 1000 ? 0.25 : 0.2;
    for (let round = 0; round < 2; round++) {
      const lsLimit = Math.min(this.budget, this.work + Math.floor(budget * lsShare));
      const ls = this.localSearch(lsLimit, (this.seed ^ Math.imul(round + 1, 2246822519)) >>> 0, round > 0 ? this.guide : null);
      if (ls.cost === 0) return ls.grid;
      if (round === 0 || ls.cost < (this.guideCost ?? Infinity)) {
        this.guide = ls.grid;
        this.guideCost = ls.cost;
      }
      for (let i = 0; i < this.phase.length; i++) this.phase[i] = this.guide[i];
      // Root probing fixes guide errors that propagation can prove.
      this.undo(this.rootMark);
      if (!this.rootProbing(Math.min(this.budget, this.work + Math.floor(budget * 0.12)))) return null;
      rootUnknowns = this.w * this.h - this.trail.length;
      if (rootUnknowns === 0) return Int8Array.from(this.grid);
      // Limited-discrepancy search around the local-search guide, only
      // when the guide is close enough to plausibly contain a solution.
      if (ls.cost <= Math.max(10, area * 0.02)) {
        const discSchedule = [0, 2, 5, 10, 20, 40];
        for (const dl of discSchedule) {
          if (this.work > this.budget * 0.6) break;
          this.ldsLimit = dl;
          this.conflictLimit = Infinity;
          this.nodes = 0;
          this.undo(this.rootMark);
          const solved = this.search(rootUnknowns);
          if (solved) return solved;
          if (this.work > this.budget) return null;
        }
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
      let solved = cdclSlice(Math.floor(budget * 0.4));
      if (solved) return solved;
      if (this.work > this.budget) return null;
      if (this.bestGrid && this.bestU < rootUnknowns) {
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

function solvePuzzle(puzzle, budget) {
  // Two attempts with different seeds: search outcomes vary a lot by seed
  // on the hard instances, and a fresh attempt often cracks what the
  // first stalled on.
  let totalWork = 0;
  let lastNodes = 0;
  const shares = [0.55, 0.45];
  for (let a = 0; a < shares.length; a++) {
    const solver = new Solver(puzzle);
    if (a > 0) solver.seed = (solver.seed ^ Math.imul(a, 0x9e3779b9)) >>> 0;
    const grid = solver.solve(Math.floor(budget * shares[a]));
    totalWork += solver.work;
    lastNodes = solver.nodes;
    if (grid && verify(grid, puzzle)) return { grid, work: totalWork, nodes: lastNodes };
    if (totalWork >= budget) break;
  }
  return { grid: null, work: totalWork, nodes: lastNodes };
}

// Total work budget across all puzzles, calibrated so the full run stays
// well inside the 60 second server limit (local rate ~20k work/s).
const GLOBAL_WORK_CAP = 240000;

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
  const attempt = (entry, budget) => {
    if (!entry.puzzle || budget <= 0) return;
    const { grid, work } = solvePuzzle(entry.puzzle, budget);
    spent += work;
    if (grid && verify(grid, entry.puzzle)) results.set(entry.id, grid);
  };
  // Easiest first: bank the solvable instances before spending on hard
  // ones. Pass 1 budgets scale with area by tier; pass 2 gives the
  // remainder to unsolved puzzles, smallest first.
  const byArea = puzzles
    .filter((e) => e.puzzle)
    .sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
  for (const entry of byArea) {
    const area = entry.puzzle.width * entry.puzzle.height;
    const factor = area <= 800 ? 60 : area <= 2200 ? 55 : 16;
    attempt(entry, Math.min(factor * area, GLOBAL_WORK_CAP - spent));
  }
  for (const entry of byArea) {
    if (results.has(entry.id)) continue;
    attempt(entry, GLOBAL_WORK_CAP - spent);
  }
  for (const entry of puzzles) {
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
  }
}

main();
