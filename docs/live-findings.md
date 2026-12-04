# Live test findings

Scripts live in `scripts/live/` and are not collected by pytest: `fuzz.py` (differential fuzzing, no quota), `api_smoke.py` (real API, 37 requests), `perf.py` and `opt_bench.py` (measurement). Failures would be saved under `scratch/live/failures/` (git-ignored).

## Real API (API Ninjas)

- **Box orientation is as assumed.** For 2x2, 3x2, 2x3, 4x2, 4x3, 3x4 and 4x4 boxes the returned `solution` was valid with `width` = box columns and `height` = box rows. No loud failure was triggered.
- **Difficulty is a fixed number of givens**: easy = 61, medium = 41, hard = 21 on every 9x9 puzzle fetched (10 each).
- **Medium and hard puzzles are often not unique** (counted with dancing links): easy 10/10 unique; medium 5/10 have 2+ solutions; hard 10/10 have 2+. So `matches_api_solution: false` with `correct: true` is common and is logged as a warning, as the spec describes. 20 of the 37 sampled puzzles had several solutions.
- Latency was 190-600 ms per request (922 ms for 16x16). No errors, no 429s; 37 requests used.
- All three solvers solved all 37 puzzles; 30 of them (10 per difficulty) are saved in `tests/fixtures/` and replayed by `tests/test_fixtures.py`.
- One extra request was made earlier, by accident, while smoke-testing the CLI from a scratch folder (a `.env` with the key sat in the project folder). It cost one unit of quota and left no files in the repo.

## Fuzzing (about 6,000 puzzles over three runs, 0 failures)

Sizes 4x4 to 16x16 including 3x2, 2x3, 4x2, 4x3, 3x4 boxes, clue ratios 10-70%, near-complete grids, the empty grid, Inkala's puzzle, and 300 deliberately corrupted puzzles per run. Checked: all solvers agree on solvability and return valid grids; `tensor_naive` and `tensor_incr` reach the same first-fixed-point tensor and agree on contradiction; the fixed point never removes the true value of the solution the puzzle was cut from (R1-R3 are sound); with no guesses `candidates_eliminated == N^3 - candidates_after_first_fixpoint` (each candidate removed once); `guesses == 0` iff `solved_by_propagation`; naive passes stay within N^3 - N^2 + 1.

Two fuzz-script false alarms (not solver bugs): a contradiction found while loading givens gives 0 passes, and candidate counts at a *contradictory* state can differ by processing order. Both checks now apply to consistent puzzles only.

## Algorithm results on the real puzzles

| difficulty | solved by R1-R3 alone | mean guesses | mean candidates left at first fixed point |
| --- | --- | --- | --- |
| easy | 10/10 | 0 | 81 (solved) |
| medium | 5/10 | 0.8 | 86 |
| hard | 0/10 | 15.3 | 294 |

Hard API puzzles (21 givens, several solutions) need about 15 guesses but never a backtrack: the search simply walks down to one of the solutions. Rule R3 alone seldom fires on easy puzzles (0 applications on the textbook puzzle for `tensor_naive`).

## Optimization (tensor_incr, same fixed point, all tests and fuzz green after each step)

| change | effect on opt_bench corpus (130 puzzles) |
| --- | --- |
| baseline | 139 ms (dlx 74 ms on the same run) |
| unroll `eliminate`, precomputed unit offsets | 108 ms |
| queue an R3 (box, value) check only when box support is still >= 2 | about 88 ms |
| skip `place` for cells already pushed out to their peers | about 73-83 ms |

Median per-puzzle times before -> after: hard fixtures 1.62 -> 0.74 ms, 16x16 random 9.3 -> 4.9 ms, Inkala 8.6 -> 5.5 ms (dlx: 11 ms). `tensor_incr` is now faster than `dlx` on Inkala's puzzle but still about 1.2-1.7x slower on typical 9x9 and larger puzzles; `tensor_naive` is 10-50x slower than `tensor_incr`, as expected from its Theta(N^3) pass.

## Ideas not adopted

- Changing the guess rule (tie-breaking by peer degree): the spec fixes "fewest candidates, then lowest row, then column", and the hard API puzzles never backtrack, so depth rather than choice dominates.
- Extra rules (naked pairs, X-wing): they would change the fixed point and the headline solved-by-propagation metric, so they would need your decision.
- Vectorizing `tensor_naive`'s R1 scan: it would stop being the faithful per-check reference.

## Rules beyond R1-R3

The original JavaScript project uses candidate cleaning, naked single and hidden single only; Sudokube adds R3 (pointing). The `tensor_naive_adv` / `tensor_incr_adv` solvers add **R4** naked pairs/triples/quadruples, **R5** hidden pairs/triples/quadruples and **R6** X-wing (`solvers/advanced.py`). Claiming (box-line reduction) and larger fish (swordfish) are not included. They are opt-in so the spec's R1-R3 fixed point and headline metric stay the default.

Verification: unit tests for each rule on hand-built boards (exact eliminated candidates), naive vs incr reaching the same advanced fixed point on 40 puzzles, the true solution always surviving, never weaker than R1-R3, plus the fuzz script (1,674 puzzles, all five solvers, 0 failures). `scripts/live/adv_compare.py`:

| corpus | solver | solved by propagation | mean guesses | median time |
| --- | --- | --- | --- | --- |
| 60 minimal unique 9x9 | tensor_incr | 45/60 | 1.42 | 0.61 ms |
| | tensor_incr_adv | 47/60 | 1.15 | 0.80 ms |
| Inkala | tensor_incr | 0/1 | 82 | 6.6 ms |
| | tensor_incr_adv | 0/1 | 31 | 22.9 ms |
| API medium (10) | either | 5/10 | 0.8 | 0.5 / 0.8 ms |
| API hard (10) | either | 0/10 | 15.3 / 15.4 | 0.8 / 7.9 ms |

So the extra rules cut guesses on genuinely hard unique puzzles and turn 2 of 60 minimal puzzles into guess-free solves, but cost more time than they save in the fallback search because the pass reruns at every guess. They did not help the real API hard puzzles at all: those have several solutions, which no deduction rule can resolve (an earlier prototype that also had claiming got 48/60).
