[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/jamete21/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/jamete21/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# nonogram-solver-01-run-20261202

A nonogram (paint-by-numbers) solver written from first principles in a single
TypeScript file (`main.ts`, Node 22, no dependencies, no network).

How it works:

- **DP line solver** — for each row and column, dynamic programming over the
  block clues computes every placement consistent with the cells already
  known; a cell that has the same value in all consistent placements is
  forced. This runs in O(length × total clue) per line, never enumerating
  placements naively.
- **Propagation** — rows and columns are re-solved with a dirty-line queue
  until a fixpoint is reached.
- **Search** — when line solving stalls, the solver branches on the
  placements of the most constrained line (fewest consistent placements),
  trying them best density-score first and dropping placements that
  contradict under propagation; when a line has too many placements it
  branches on the unknown cell whose fill fraction over the line's
  placements is closest to one half, majority value first. Single-cell
  probing runs at every node. Work is budgeted with deterministic
  counters (no clock, no randomness), so two runs produce byte-identical
  output. Answers are written to `/output/<id>/solution.txt` and mirrored
  to `../work/output/<id>/solution.txt` (where grade-local's process
  driver collects them).

Run: `node main.ts [inputDir] [outputDir]` (defaults `/input` `/output`).
Each instance is read from `<inputDir>/<id>/puzzle.txt` and answered in
`<outputDir>/<id>/solution.txt` (`#` filled, `.` empty).
