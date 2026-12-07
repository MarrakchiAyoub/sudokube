# Sudokube

Sudokube solves Sudoku with a **3D candidate tensor**: a binary cube `C[r, c, v]` that says whether value `v` is still possible at cell `(r, c)`. Three elimination rules run until nothing changes; a small backtracking search finishes the puzzles the rules cannot. The CLI fetches puzzles from [API Ninjas](https://api-ninjas.com/api/sudoku), solves each one with three solvers, and writes one benchmark file per solve.

> The API Ninjas free tier does not permit commercial use.

## Origin: a continuation of Sudoku-Resolver

Sudokube continues [Sudoku-Resolver](https://github.com/MarrakchiAyoub/Sudoku-Resolver), a small JavaScript solver by Ayoub Marrakchi. That version keeps a list of possible values per cell and repeatedly (a) fills a cell with one possibility left, which is rule R2 here, and (b) fills a cell holding a value no other cell of its row, column or box can take, which is rule R1 here. It has no stopping test and no search, so it solves only medium grids (fewer than 48 blanks) and loops forever on a hard one.

What Sudokube adds: the candidate tensor, rule R3 (pointing), a fixed-point loop that stops when nothing changes, contradiction detection, a backtracking fallback so every valid puzzle is solved, an incremental O(N^3) version, any box shape and size, a DLX baseline, and benchmarks on puzzles from API Ninjas.

## Origins

Sudokube is the continuation of [Sudoku-Resolver](https://github.com/MarrakchiAyoub/Sudoku-Resolver), a 2019 JavaScript mini program by the same author. That version is 9x9 only and applies three ideas in a loop: remove the values already placed in a cell's row, column and box (candidate cleaning), fill a cell that has a single candidate (here R2), and fill a cell holding the only candidate for a value in its row, column or square (here R1). It has no pointing rule and no search, so, as its README warns, it can loop forever on hard grids.

What this project adds: the candidate tensor `C[r, c, v]`, rule **R3** (pointing), the backtracking fallback so every valid puzzle is solved, any box shape and size, an incremental O(N^3) implementation, a dancing-links baseline, API Ninjas input and per-solve benchmark files.

## Install and set the API key

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env        # then put your key after API_NINJAS_KEY=
```

The key is read from the `API_NINJAS_KEY` environment variable or from `.env`. It is never logged and never written to `benchmarks/` or `data/`; `.env` is git-ignored.

```bash
sudokube solve --difficulty hard                      # fetch, solve, validate, record
sudokube solve --solver all --from-cache <id>         # all three solvers on a cached puzzle
sudokube bench --count 20 --difficulty easy,medium,hard
sudokube bench --from-cache                           # replay cached puzzles, zero HTTP, zero quota
sudokube report                                       # benchmarks/report.md
sudokube verify                                       # re-validate every stored file
pytest                                                # offline, no network
```

Exit codes: `0` ok, `1` a solve failed validation, `2` configuration or API error. Common flags: `--repeat K` (default 5), `--delay S` (default 0.2 s between API calls), `--bench-dir`, `-v`. Any size works, including non-square boxes (`--width 3 --height 2` is a 6x6 grid).

## The algorithm

Let `N = box_w * box_h`. Rows, columns and values run over `0..N-1`. `C` starts all ones, and each given `(r, c, v)` is applied with **`place`**: clear every other candidate of the cell, clear `v` from the cell's row, column and box, keep `C[r, c, v] = 1`. Candidates are only ever removed.

Each pass applies three rules in order, every placement taking effect immediately:

1. **R1, hidden single.** If value `v` has exactly one candidate cell in a row, column or box, `place` it there.
2. **R2, naked single.** If a cell has exactly one candidate, `place` it.
3. **R3, pointing.** If, inside a box, all candidates for `v` (at least two) lie on one row (or column), remove `v` from that line outside the box.

The loop repeats until a pass changes nothing: the **fixed point**. Because the rules only remove candidates, the fixed point does not depend on processing order. A state is **contradictory** if any cell has no candidate or any (unit, value) pair has no support; this is reported at once. The puzzle is solved when every cell has one candidate.

**Fallback.** When the loop stalls on an unsolved state, pick the unsolved cell with the fewest candidates (ties: lowest row, then column), copy the tensor, `place` its smallest candidate and propagate again. A contradiction restores the copy and tries the next candidate; running out of candidates backtracks one level. A solve with **zero guesses** is *solved by propagation alone*, the headline metric.

### Optional rules R4-R6

Beyond R1-R3, the `*_adv` solvers also apply, after each R1-R3 fixed point, until nothing changes: **R4 naked subsets** (k cells of a unit whose candidates are only k values own them, so those values leave the unit's other cells), **R5 hidden subsets** (k values that fit only in the same k cells own those cells, so other values leave them), both for k = 2, 3, 4, and **R6 X-wing** (a value confined to the same two columns in two rows, or the reverse, leaves the rest of those columns or rows). They are shared code (`solvers/advanced.py`), only remove candidates and never a value that belongs to a solution. They reduce guesses (Inkala's puzzle: 82 to 31) at a time cost, so they are off by default: `--solver tensor_incr_adv`.

### Solvers

| name | what it is |
| --- | --- |
| `tensor_naive` | numpy boolean array, pass-based, support counts recomputed on each check: Theta(N^3) per pass |
| `tensor_incr` | same rules and fixed point with per-cell bitmasks, 4N^2 counters and a work queue; each candidate is removed once, so propagation is O(N^3) |
| `tensor_naive_adv`, `tensor_incr_adv` | the two tensor solvers plus the optional rules R4-R6 below (not part of `--solver all`) |
| `dlx` | Knuth's Algorithm X with dancing links on the exact-cover matrix; external baseline with no R3 |

Both tensor solvers share one backtracking fallback (`solvers/search.py`) and one geometry module, and are tested to reach the identical candidate tensor at the first fixed point. All solvers are pure; timing is taken by the caller with `perf_counter_ns` and GC disabled, excluding fetch, validation and file writes.

Counters: `guesses` = placements tried in the search; `backtracks` = guesses undone after a contradiction; `max_depth` = deepest nesting of guesses. `passes` is a full rule sweep for `tensor_naive` and one wave of the work queue for `tensor_incr`.

## Reading a benchmark file

Each solve writes `benchmarks/<UTC timestamp>_<puzzle id>_<solver>.json` (a `_2`, `_3` suffix is added rather than overwriting) and appends a row to `benchmarks/index.csv`. `puzzle id` is the first 10 hex characters of the SHA-1 of the puzzle's JSON, the same id as the cache file `data/puzzles/<id>.json`.

| section | meaning |
| --- | --- |
| `puzzle` | id, difficulty, box size, seed, `fetch_ms` (never counted in solve time), givens, the grid (0 = empty) and the API's solution |
| `result` | `solved`; `correct` = passes `validate_solution`; `matches_api_solution` (false with `correct: true` means the puzzle has several solutions); `solved_by_propagation` (null for `dlx`); the grid |
| `timing` | `elapsed_ns` min / median / max over `repeats` timed runs after one untimed warm-up; `first_fixpoint_ns` |
| `stats` | counters from the first run, deterministic. Fields that do not apply to a solver are `null`, not 0 (`nodes` and `link_updates` are `dlx` only) |
| `environment` | Python, platform, CPU, numpy, git commit |

A failed or contradictory solve is still recorded, with `solved: false` and an `error` string. `sudokube report` groups all files by solver and difficulty (solves, success rate, solved-by-propagation rate, median and p95 time, mean guesses, mean candidates after the first fixed point) and compares each solver against `dlx` on puzzles they share.

## Visual comparison

`docs/sudoku-race.html` (open it in any browser, no server needed) replays, side by side, the numbers that plain backtracking, Algorithm X, Norvig's solver and Sudokube write into the same grid, including guesses that are taken back. The steps are recorded from the real solver code by `scripts/viz/traces.py`; rebuild the page with `.venv/bin/python scripts/viz/build.py`.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24942135.svg)](https://doi.org/10.5281/zenodo.24942135)

Cite this work: Ayoub Marrakchi, *Sudokube*, v0.1.0, https://doi.org/10.5281/zenodo.24942135 (see `CITATION.cff`).

## Paper

The paper is in this repository (`docs/paper/sudokube.tex`, built PDF `docs/paper/sudokube.pdf`) and cites the code at https://github.com/MarrakchiAyoub/sudokube. It compares Sudokube with backtracking, Algorithm X and Norvig's solver.

`docs/paper/sudokube.tex` is a mathematical write-up of the algorithm: definitions, the three rules, proofs of soundness, termination, order independence and completeness, the link to exact cover (Algorithm X), complexity, and the measured comparison (with its limits). Build it with `pdflatex sudokube.tex` (run twice) in `docs/paper/`, or paste it into Overleaf. The numbers come from `scripts/live/paper_experiments.py`.

## Layout

```
src/sudokube/  geometry.py models.py api_client.py cli.py
               solvers/ {base, tensor_naive, tensor_incr, dlx, search}.py
               bench/   {recorder, report}.py
scripts/live/  live API, fuzz and profiling scripts (not run by pytest)
docs/          build-spec.md, live-findings.md
```

## Benchmark

`docs/benchmark.md` (from `scripts/live/benchmark_full.py`) tests the paper's claims: 2,000 relabelings of Inkala's puzzle, 3,000 random minimal puzzles with two hard subsets, and wall-clock against a dict-style transcription of Norvig's solver. `docs/benchmark-external.md` (from `scripts/live/external_bench.py`) adds the published sets top1465, forum hardest and 17-clue, plus JSolve and tdoku's portable solver (the downloaded data is not committed; the script says how to point it at a copy). Result in short: Sudokube writes fewer digits than Algorithm X and Norvig on all of them, but JSolve guesses far less. Not run: tdoku's SIMD solvers (x86 only) and a SAT solver.

## License

[MIT](LICENSE). The puzzles in `tests/fixtures/` come from API Ninjas and stay subject to their terms.
