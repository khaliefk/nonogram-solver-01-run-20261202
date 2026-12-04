[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/khaliefk/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/khaliefk/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

Entry for the make.fun bounty `nonogram-solver-01-run-20261202`. A single
dependency-free TypeScript file (`main.ts`, Node 22, erasable syntax only)
reads puzzle directories from `MAKEFUN_INPUT_DIR` and writes one
`solution.txt` per puzzle to `MAKEFUN_OUTPUT_DIR`.

## How it works

Each row and column clue becomes a small block automaton. A forward and
backward counting DP over that automaton gives exact per-line information:
forced cells, contradiction detection, completion counts, and per-cell
log-odds marginals. Line results are cached by a double hash of the line
cells, with a version fast path for untouched lines.

The solver combines three engines under one deterministic work budget
(counted in line solves, never wall-clock time, so two runs produce
byte-identical output):

- Local search on full assignments. The cost of a grid is the sum over
  lines of the minimum flips needed to satisfy each line. Moves are GSAT
  cell flips scored in O(1) from per-line min-cost tables, line
  re-placements priced by perpendicular marginal costs, breakout line
  weights, tabu, and a simulated-annealing phase. The best grid found
  becomes the guide for exact search.
- Exact search on a trail. Propagation runs line DP to a fixed point
  plus nogood unit propagation with two watched literals per nogood.
  Branching picks cells by VSIDS-style activity weighted toward cells
  where the marginals oppose the guide, with phase saving, 1UIP conflict
  learning, line-minimized nogoods (QuickXplain over the conflict line),
  conflict-directed backjumping, and Luby restarts. Near-decided lines
  branch over their completions with intersection deductions, and branch
  cells get two-value lookahead probing.
- Polish phases. Root failed-literal probing fixes provable guide
  errors, limited-discrepancy search explores around the guide, and a
  repair local search restarts from the best grid the exact search
  reached. Each puzzle gets two attempts with different seeds.

Puzzles are attempted easiest first under a global work cap calibrated to
stay well inside the 60 second limit. Every instance always gets a
format-valid `solution.txt`; unsolved cells are written as `.`.

## Practice results

Local grade on the practice set (`grade-local --driver process`):
score 600000, solving i001 through i006 of 10, in about 20 seconds of
the 60 second budget, reproduced byte for byte on regrade. The solver
combines line-DP propagation and local search with a SAT encoding of
each line's placements solved by a CDCL core; every puzzle receives a
guaranteed work slice plus weighted fair-share rounds, and a valid
placeholder solution is written before solving starts.

## Run

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```
