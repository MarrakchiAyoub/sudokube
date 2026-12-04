# Sudoku Solver: Claude Code Build Spec

Dec 4, 2026 · @Ayoub Marrakchi

Build a Python 3.11+ command-line app that fetches Sudoku grids from the API Ninjas generator, solves each one with the candidate-tensor propagation algorithm described below, and writes one benchmark file per solve into a `benchmarks/` folder.

## Goal and scope

**Deliverables**

1. A solver package implementing the 3D candidate-tensor algorithm (rules R1, R2, R3, run to a fixed point), with a backtracking fallback so that every valid puzzle gets solved.
2. A client for `GET /v1/sudokugenerate` with caching, retries and error handling.
3. A benchmark recorder: one JSON file per solve, plus an append-only `benchmarks/index.csv` and an aggregate report command.
4. Two comparison solvers on the same puzzles: the naive pass-based tensor solver (as originally described) and Knuth's Algorithm X with dancing links (DLX) as an external baseline.
5. A pytest suite that never touches the network.

**Out of scope:** a GUI, a web server, and the API's `sudokusolve` endpoint (the app solves locally; the API's `solution` field is used only to verify results).

**Stack:** standard library plus `httpx` (or `requests`), `numpy` (for the naive tensor solver only), `pytest`, `python-dotenv`. Use type hints, `dataclasses`, and `argparse` or `typer` for the CLI. No other runtime dependencies.

## API Ninjas contract

The client calls one endpoint, per the [API Ninjas Sudoku page](https://api-ninjas.com/api/sudoku) (checked 2026-12-04):

| Item | Value |
| --- | --- |
| Request | `GET https://api.api-ninjas.com/v1/sudokugenerate` |
| Auth | header `X-Api-Key: <key>`, required |
| `width` | int, default 3, range 2 to 4, width of each box |
| `height` | int, default 3, range 2 to 4, height of each box |
| `difficulty` | `easy`, `medium` (default) or `hard` |
| `seed` | optional, for reproducible generation; type not documented, so send it as an integer |
| Response | `{"puzzle": [[int or null, ...], ...], "solution": [[int, ...], ...]}`; empty cells are `null` |

Grid size is N = width x height (3 x 3 gives a 9x9 grid). Non-square boxes (for example 3 x 2, giving a 6x6 grid) must work: the code takes `box_w` and `box_h` and never assumes square boxes. On the first live run, assert that the returned `solution` is a valid grid under the box orientation the code assumes, and fail loudly if it is not.

**Client requirements (`api_client.py`)**

- Read the key from the `API_NINJAS_KEY` environment variable or a `.env` file. Never log it, never write it to a benchmark file, and add `.env` to `.gitignore`.
- Timeout of 10 s. Retry up to 3 times with exponential backoff on network errors, HTTP 429 and 5xx. Do not retry 400, 401 or 403: raise a typed error with the status code and the JSON error message.
- The page lists no per-second rate limit but does enforce a monthly quota, so sleep 0.2 s between requests by default (`--delay`), and stop cleanly with a clear message when the quota error comes back.
- Convert `null` to `0` internally. Validate shape (N x N), value range (0..N), and that the givens are consistent. Reject malformed responses.
- Record `fetch_ms` for each request. It is stored in the benchmark file but never counted in solve time.
- Cache every fetched puzzle as `data/puzzles/<sha1 of puzzle JSON, first 10 chars>.json` with its metadata (difficulty, box size, seed, fetch time). A `--from-cache` flag replays cached puzzles, so all solvers can be compared on identical inputs without spending quota.
- Note for the README: the free tier does not permit commercial use.

## Algorithm specification

The solver keeps a binary candidate tensor and applies three elimination rules until nothing changes. This section is the source of truth; where an implementation detail is open, keep these semantics.

**State and notation.** N = box\_w x box\_h. Rows r, columns c and values v all run over 0..N-1 (value v is shown to the user as v+1). The state is a tensor C in {0,1}^(N x N x N), where C\[r,c,v\] = 1 means "v is still possible at (r,c)". Layer v is the N x N matrix M\_v = C\[:,:,v\]. The box of a cell is:

```latex
b(r,c) = \left\lfloor \frac{r}{box\_h} \right\rfloor \cdot \frac{N}{box\_w} + \left\lfloor \frac{c}{box\_w} \right\rfloor
```

There are 3N units (N rows, N columns, N boxes). For a unit U and value v, the support count is:

```latex
S_U(v) = \sum_{(r,c) \in U} C[r,c,v]
```

**Operator `place(r,c,v)`**

```text
C[r,c,*]       <- 0     # cell takes only v
C[r,*,v]       <- 0     # row
C[*,c,v]       <- 0     # column
C[box(r,c),v]  <- 0     # box
C[r,c,v]       <- 1     # keep the placed value
```

**Rules** (applied in this order inside one pass; every placement is applied immediately, not batched):

1. **R1, hidden single.** For every unit U and value v with S\_U(v) = 1, `place` v in the one cell that still has it.
2. **R2, naked single.** For every cell with exactly one candidate value, `place` it.
3. **R3, pointing (box to line).** For every box B and value v, let supp = the cells of B with C = 1 for v. If supp has at least 2 cells and all lie in one row r, set C\[r,c',v\] = 0 for every c' outside B. The same applies to a single column.

**Contradiction.** The state is contradictory if any cell has zero candidates, or any (unit, value) pair has S\_U(v) = 0 and v is not already placed in U. Report it immediately.

**Fixed point.**

```text
init:   C <- all ones; place(r,c,v) for every given
loop:   changed <- R1 | R2 | R3     # each returns True if it removed a candidate or placed a value
        if contradiction: fail
        until not changed
```

The operator only removes candidates, so it terminates after at most N^3 - N^2 passes (648 for 9x9). Solved means every cell has exactly one candidate.

**Fallback search.** The three rules do not solve every puzzle. When the loop stalls on an unsolved state:

1. Pick the unsolved cell with the fewest candidates (ties: lowest row, then column).
2. Copy the tensor, `place` the smallest candidate, and run the fixed-point loop again.
3. On contradiction, restore the copy and try the next candidate. If candidates run out, backtrack one level.

Record `guesses`, `backtracks` and `max_depth`. A solve with `guesses == 0` counts as **solved by propagation alone**, which is the headline metric of this algorithm.

**Three solver implementations**, all behind one interface `solve(grid, box_w, box_h) -> SolveResult`:

| Name | What it is | Purpose |
| --- | --- | --- |
| `tensor_naive` | `numpy` bool array `C`, pass-based exactly as above, support counts recomputed each check. Cost is Theta(N^3) per pass | faithful reference of the original idea |
| `tensor_incr` | same semantics, but with per-cell candidate bitmasks, 4N^2 support counters and a work queue; each candidate is removed at most once, and a (box, value) pair is re-checked for R3 only when it changes. Total propagation cost is O(N^3) | the fast version of the same algorithm |
| `dlx` | Algorithm X with dancing links on the exact-cover matrix: N^3 rows, 4N^2 columns, 4 ones per row. Picks the smallest column and covers/uncovers rows | external baseline, no R3 |

`tensor_naive` and `tensor_incr` must reach the **same candidate tensor at the first fixed point** and the same final grid on every puzzle: the rules only remove candidates, so the fixed point does not depend on processing order. This is a required test. Per-rule placement counts may differ between the two because they process work in a different order, so compare totals only. `dlx` returns the first solution found.

## Project structure

```text
sudoku-bench/
  pyproject.toml
  README.md
  .env.example            # API_NINJAS_KEY=
  .gitignore              # .env, data/, __pycache__
  src/sudoku_bench/
    __init__.py
    models.py             # Puzzle, SolveResult, SolveStats dataclasses
    geometry.py           # box index, units, peers for any box_w x box_h
    api_client.py         # fetch + cache (see API section)
    solvers/
      base.py             # Solver protocol, validate_solution()
      tensor_naive.py     # numpy, pass-based
      tensor_incr.py      # bitmasks + counters + queue
      dlx.py              # Algorithm X, dancing links
      search.py           # shared backtracking fallback for the tensor solvers
    bench/
      recorder.py         # writes one file per solve, appends index.csv
      report.py           # aggregates benchmarks/ into a summary
    cli.py                # entry point: sudoku-bench
  data/puzzles/           # cached API puzzles (git-ignored)
  benchmarks/             # one JSON file per solve + index.csv
  tests/
```

**Module requirements**

- `geometry.py` builds, once per (box\_w, box\_h), the lists of rows, columns and boxes, the box index of each cell, and each cell's peers. Every solver uses it, so there is exactly one definition of a box.
- `models.py` defines `SolveStats` with these fields, all integers unless noted: `passes`, `r1_placements`, `r2_placements`, `r3_applications`, `r3_eliminations`, `candidates_eliminated`, `givens`, `initial_candidates`, `candidates_after_first_fixpoint`, `first_fixpoint_ns`, `guesses`, `backtracks`, `max_depth`, `solved_by_propagation` (bool), and for `dlx` only `nodes` and `link_updates`. Fields that do not apply to a solver are `null`, not 0.
- `SolveResult` carries `grid` (the solved grid, or `None`), `solved` (bool), `stats`, and `elapsed_ns`.
- Solvers are pure: no I/O, no globals, no printing. Timing is taken by the caller around `solve()` with `time.perf_counter_ns()`, excluding fetch, validation and file writes. Disable the garbage collector during the timed call (`gc.disable()` / `gc.enable()`).
- `validate_solution(grid, box_w, box_h)` checks every row, column and box for the digits 1..N exactly once, and that the givens are untouched. It is used by the recorder and the tests, and never inside a timed section.
- All solvers use 0-based values internally and convert to 1-based values only at the API and file boundary.

## Benchmark tracking

Every solve, by every solver, produces its own file in `benchmarks/`. Nothing is overwritten.

**File name:** `benchmarks/<UTC timestamp>_<puzzle_id>_<solver>.json`, for example `20261204T142530Z_a3f9c1d2e4_tensor_incr.json`. `puzzle_id` is the first 10 hex characters of the SHA-1 of the puzzle's canonical JSON (the same id as the cache file). If a name already exists, append `_2`, `_3`, and so on.

**File content:**

```json
{
  "schema_version": 1,
  "run_id": "20261204T142530Z_a3f9c1d2e4_tensor_incr",
  "timestamp_utc": "2026-12-04T14:25:30Z",
  "solver": "tensor_incr",
  "solver_version": "0.1.0",
  "puzzle": {
    "id": "a3f9c1d2e4",
    "source": "api-ninjas",
    "difficulty": "hard",
    "box_w": 3, "box_h": 3, "size": 9,
    "seed": null,
    "fetch_ms": 182.4,
    "givens": 24,
    "grid": [[4, 0, 8, "..."]],
    "api_solution": [[4, 1, 8, "..."]]
  },
  "result": {
    "solved": true,
    "correct": true,
    "matches_api_solution": true,
    "solved_by_propagation": false,
    "grid": [[4, 1, 8, "..."]]
  },
  "timing": {
    "repeats": 5,
    "elapsed_ns_min": 412000,
    "elapsed_ns_median": 431000,
    "elapsed_ns_max": 520000,
    "first_fixpoint_ns": 188000
  },
  "stats": {
    "passes": 14, "r1_placements": 21, "r2_placements": 12,
    "r3_applications": 9, "r3_eliminations": 17,
    "candidates_eliminated": 536, "initial_candidates": 729,
    "candidates_after_first_fixpoint": 143,
    "guesses": 3, "backtracks": 1, "max_depth": 2,
    "nodes": null, "link_updates": null
  },
  "environment": {
    "python": "3.12.4", "platform": "Linux-6.8-x86_64",
    "cpu": "model string", "numpy": "2.1.0",
    "git_commit": "abc1234 or null"
  }
}
```

The numbers above are placeholders to show the shape. The code must record real measurements.

**Rules for the recorder**

- `correct` = `validate_solution` passed. `matches_api_solution` = the grid equals the API's `solution`. A valid solution that differs from the API's means the puzzle has several solutions: record `correct: true`, `matches_api_solution: false`, and log a warning.
- With `--repeat K` (default 5), solve K times on a fresh copy of the puzzle, and store min, median and max of `elapsed_ns`. Stats are taken from the first run (they are deterministic). Do one untimed warm-up run first.
- A failed or contradictory solve is still recorded, with `solved: false` and an `error` string. A failed API fetch writes nothing, since there is no puzzle to benchmark.
- Write each file atomically: write to a temp file in the same folder, then `os.replace`.
- Also append one row per solve to `benchmarks/index.csv` (create the header if the file is new): `run_id, timestamp_utc, solver, puzzle_id, difficulty, size, givens, solved, correct, solved_by_propagation, elapsed_ns_median, passes, guesses, backtracks, candidates_after_first_fixpoint`.

**Report command.** `sudoku-bench report` reads `benchmarks/*.json` and prints, and also saves as `benchmarks/report.md`, a table grouped by solver and difficulty with: number of solves, success rate, solved-by-propagation rate, median and p95 of `elapsed_ns_median`, mean `guesses`, and mean `candidates_after_first_fixpoint`. It also prints a per-puzzle comparison for puzzles that were run by more than one solver: speed ratio of each solver against `dlx`.

## CLI, tests and acceptance

**Commands** (entry point `sudoku-bench`, also runnable as `python -m sudoku_bench`):

| Command | What it does |
| --- | --- |
| `solve` | fetch one puzzle (`--difficulty`, `--width`, `--height`, `--seed`) or load one (`--from-cache <id>`, `--file path.json`), solve it with `--solver tensor_naive\|tensor_incr\|dlx\|all` (default `tensor_incr`), print the grid and stats, and record a benchmark file |
| `bench` | fetch `--count M` puzzles per `--difficulty` (default `easy,medium,hard`), run every chosen solver on each one, record every solve. `--from-cache` reuses cached puzzles and uses no quota |
| `report` | aggregate `benchmarks/` into `report.md` and print it |
| `verify` | re-validate every stored benchmark file against its stored puzzle |

Common flags: `--repeat K` (default 5), `--delay S` between API calls (default 0.2), `--bench-dir` (default `benchmarks`), `-v` for logging. Exit code 0 on success, 1 if any solve failed validation, 2 on configuration or API errors.

**Tests** (`pytest`, no network access; mock HTTP with `respx` or `responses`)

- **Geometry:** for 9x9, 6x6 (3x2 boxes) and 16x16 (4x4 boxes), every cell belongs to exactly one row, column and box, and every box has N cells.
- **Solver correctness:** all three solvers solve the fixtures below and return a grid that passes `validate_solution`.
- **Equivalence:** `tensor_naive` and `tensor_incr` reach the same candidate tensor at the first fixed point on 50 puzzles, including ones where the fixed point is not a full solution.
- **Rule isolation:** one hand-built case each for R1, R2 and R3, showing that only that rule fires and removes exactly the expected candidates.
- **Contradiction:** a puzzle with two equal givens in a row, and one with a cell that has no candidate left, both fail cleanly with `solved: false` and an error string.
- **Fallback:** a hard puzzle where the fixed point is stuck is still solved, with `guesses > 0`.
- **API client:** success, `null` conversion, malformed shape, HTTP 401, HTTP 429 with retry, HTTP 500 with retry, and cache hit (no second request).
- **Recorder:** one call writes exactly one JSON file that matches the schema, appends one CSV row, and a second call never overwrites the first file.

Use this well-known puzzle as a fixture (0 = empty):

```text
puzzle:   530070000600195000098000060800060003400803001700020006060000280000419005000080079
solution: 534678912672195348198342567859761423426853791713924856961537284287419635345286179
```

Also save 10 real puzzles per difficulty from the API into `tests/fixtures/` during the first live run, so that later tests and benchmarks need no quota.

**Acceptance criteria**

1. `pip install -e .` then `sudoku-bench solve --difficulty hard` fetches, solves, validates against the API's `solution`, and writes one JSON file into `benchmarks/`.
2. `sudoku-bench bench --count 20 --difficulty easy,medium,hard` produces one file per (puzzle, solver) pair, 20 x 3 x 3 = 180 files, and `index.csv` has 180 rows.
3. `sudoku-bench report` shows, per difficulty, how often the tensor rules alone solved the puzzle with no guesses.
4. `sudoku-bench bench --from-cache` makes zero HTTP requests.
5. All tests pass offline, and the API key never appears in any file under `benchmarks/`, `data/` or the logs.
6. The README explains the algorithm in about one page (rules R1 to R3, the fixed-point loop, the fallback), how to set the key, and how to read a benchmark file.

**Build order for Claude Code:** `geometry` and `models`, then `tensor_naive` with its tests, then `tensor_incr`, then the shared fallback, then `dlx`, then `api_client`, then the recorder and `report`, then the CLI, then the README. Run the tests after each step.
