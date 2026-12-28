# Sliding 15-Puzzle Blitz — Fastest Solver

[![make.fun bounty](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/himiiiuuu/sliding-15-puzzle-06/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/himiiiuuu/sliding-15-puzzle-06/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Exact solver for the sliding 15-puzzle: flat-bucket A* (f ascending,
g descending) guided by Manhattan distance plus the best of four
additive 5-5-5 disjoint pattern-database partitions. Each group
table stores how far the exact abstract cost of its five tiles
exceeds their Manhattan sum, so Manhattan plus any one partition's
three table values is an admissible bound and the first goal popped
is the proven optimum.

The twelve group tables ship precomputed in `tables.txt` as twelve
raw-deflate streams (one per group) written in base64; each stream
inflates straight into its 1 MiB table. Easy files never load them:
when every board's Manhattan distance is at most 24, a plain
Manhattan A* runs first under a shared 8,000-expansion budget, and
only boards it cannot finish fall back to the tables. Per-blank
child rows are precomputed without the undo move, and search nodes
carry Manhattan separately from the four partition sums so a child
updates each sum with one table difference.

Reads every `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`),
each board of 16 numbers in order, and writes one optimal move
count per line to `MAKEFUN_OUTPUT_DIR/<name>.out` (default
`/output`). Python standard library only.

Local check: all 7 public kit files match the reference exactly
(73 boards, 311,572 expansions), BFS-exact samples to depth 14 and
300 walked boards agree, exit 0.
