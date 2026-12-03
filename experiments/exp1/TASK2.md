# Task: Tanec Experiment 1, Unit 2 — fault injection + Monte Carlo measurement

Work in this repository (tanep3/Tanec), building on Unit 1 in `experiments/exp1/` (tanec_core.py, already merged to main). Read `docs/spec-v0.2.md` section 8 (Experiment 1) first.

Add to `experiments/exp1/`:

1. `tanec_cells.py`: cell-level bridge.
   - block value (rank) <-> 8x8 boolean cell pattern via Unit 1 rank/unrank.
   - Grid of blocks <-> full cell grid (list of rows of bool).
   - A simulated "reader": given a degraded cell grid, produce block values + erasure set, deriving confidence ONLY from the observed pattern (never from ground truth): use the deviation of the observed black count from 32; blocks whose deviation exceeds a parameter are erasures; otherwise snap the observed pattern to a valid weight-32 pattern (keep the 32 cells with strongest claim — for this simulation, cells are binary, so resolve ties by cell index order and document it) and rank it. Document the rule you implement.

2. `faults.py`: degradation models operating on cell grids (seeded RNG):
   - random cell flips with probability p
   - same-count swaps inside random blocks (black<->white pairs, preserves weight 32)
   - rectangular stain (cells in a rectangle forced to one value with probability q)
   - circular stain
   - vertical/horizontal scratch lines
   - block-region dropout (a rectangle of whole blocks treated as unreadable -> erasures)
   Each returns the degraded grid plus metadata (which blocks were hit).

3. `interleave.py`: SplitMix64-based Fisher-Yates permutation of block positions, seed derived from grid dimensions (document the derivation), with inverse permutation.

4. `measure.py`: Monte Carlo harness (CLI: python -m measure --trials N --seed S --out result.json):
   Configurations: (a) balanced code only (no product check; CRC is the only judge), (b) balanced + product check (Unit 1 decoder), each with interleave = none and interleave = the SplitMix64 permutation.
   For each fault type and level, record: trials, successes, explicit failures, FALSE ACCEPTS (decoder returned wrong bytes as success — must be reported loudly), cell error rate, block error rate, erasure rate. Always print denominators.
   Also compute rank-bias statistics: over many random payloads, position-wise black probability of the 64 cell positions and mean adjacent-pair correlation; report min/max deviation from 0.5.

5. `tests/test_measure.py`: smoke tests — each fault runs, harness produces all counters, interleave round-trips, bias stats are within sane bounds for a small sample.

Constraints: Python 3 standard library only. Reuse Unit 1 code; do not rewrite tanec_core.py except for small additive helpers if needed. Keep run times modest (a default harness run finishes in a couple of minutes). Commit on branch `exp1-unit2` if git allows; if commit/branch creation fails in your sandbox, leave the files in the workspace and state that clearly in your summary. Print a summary with a small results table when done.
