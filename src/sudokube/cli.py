"""Command-line interface: ``sudokube`` (or ``python -m sudokube``)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from .api_client import (
    DIFFICULTIES,
    ApiError,
    ApiNinjasClient,
    ConfigError,
    PuzzleCache,
    QuotaExceededError,
    load_puzzle_file,
)
from .bench.recorder import CORE_SOLVERS, SOLVERS, Recorder, RunRecord, make_solver
from .bench.report import fmt_ns, verify_benchmarks, write_report
from .models import Grid, Puzzle

EXIT_OK, EXIT_FAILED, EXIT_ERROR = 0, 1, 2


def format_grid(grid: Grid, box_w: int, box_h: int) -> str:
    n = box_w * box_h
    width = len(str(n))
    lines = []
    sep = "+".join("-" * ((width + 1) * box_w + 1) for _ in range(n // box_w))
    for r, row in enumerate(grid):
        if r and r % box_h == 0:
            lines.append(sep)
        parts = []
        for b in range(n // box_w):
            cells = row[b * box_w : (b + 1) * box_w]
            parts.append(" " + " ".join((str(v) if v else ".").rjust(width) for v in cells) + " ")
        lines.append("|".join(parts))
    return "\n".join(lines)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bench-dir", default="benchmarks", help="where benchmark files go (default: benchmarks)")
    p.add_argument("--data-dir", default="data/puzzles", help="puzzle cache directory (default: data/puzzles)")
    p.add_argument("--repeat", type=int, default=5, metavar="K", help="timed runs per solve (default: 5)")
    p.add_argument("--delay", type=float, default=0.2, metavar="S", help="seconds between API calls (default: 0.2)")
    p.add_argument("-v", "--verbose", action="store_true", help="log to stderr")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sudokube", description="Sudoku solver benchmarks (3D candidate tensor).")
    sub = parser.add_subparsers(dest="command", required=True)
    solver_choices = [*SOLVERS, "all"]  # "all" = tensor_naive, tensor_incr, dlx; *_adv add rules R4-R6

    s = sub.add_parser("solve", help="solve one puzzle and record a benchmark")
    _common(s)
    s.add_argument("--difficulty", choices=DIFFICULTIES, default="medium")
    s.add_argument("--width", type=int, default=3, help="box width, 2-4 (default 3)")
    s.add_argument("--height", type=int, default=3, help="box height, 2-4 (default 3)")
    s.add_argument("--seed", type=int, default=None)
    src = s.add_mutually_exclusive_group()
    src.add_argument("--from-cache", metavar="ID", help="use a cached puzzle (no API call)")
    src.add_argument("--file", metavar="PATH", help="load a puzzle JSON file (no API call)")
    s.add_argument("--solver", choices=solver_choices, default="tensor_incr")

    b = sub.add_parser("bench", help="fetch puzzles, run solvers, record every solve")
    _common(b)
    b.add_argument("--count", type=int, default=5, metavar="M", help="puzzles per difficulty (default 5)")
    b.add_argument("--difficulty", default=",".join(DIFFICULTIES), help="comma-separated (default easy,medium,hard)")
    b.add_argument("--width", type=int, default=3)
    b.add_argument("--height", type=int, default=3)
    b.add_argument("--solver", choices=solver_choices, default="all")
    b.add_argument("--from-cache", action="store_true", help="replay cached puzzles; makes no HTTP request")

    r = sub.add_parser("report", help="aggregate benchmarks/ into report.md and print it")
    r.add_argument("--bench-dir", default="benchmarks")
    r.add_argument("-v", "--verbose", action="store_true")

    v = sub.add_parser("verify", help="re-validate every stored benchmark file")
    v.add_argument("--bench-dir", default="benchmarks")
    v.add_argument("-v", "--verbose", action="store_true")
    return parser


def _solver_names(choice: str) -> list[str]:
    return list(CORE_SOLVERS) if choice == "all" else [choice]


def _print_record(puzzle: Puzzle, rec: RunRecord) -> None:
    d = rec.doc
    res, t = d["result"], d["timing"]
    status = "solved" if res["correct"] else ("INVALID" if res["solved"] else "FAILED")
    print(f"[{d['solver']}] {status}  median {fmt_ns(t['elapsed_ns_median'])}  -> {rec.path}")
    if res["grid"]:
        print(format_grid(res["grid"], puzzle.box_w, puzzle.box_h))
    if d.get("error"):
        print(f"  error: {d['error']}")
    shown = {k: v for k, v in d["stats"].items() if v is not None}
    shown["solved_by_propagation"] = res["solved_by_propagation"]
    print("  stats: " + ", ".join(f"{k}={v}" for k, v in shown.items() if v is not None))


def cmd_solve(args: argparse.Namespace) -> int:
    cache = PuzzleCache(args.data_dir)
    if args.file:
        puzzle = load_puzzle_file(args.file)
    elif args.from_cache:
        puzzle = cache.get(args.from_cache)
    else:
        with ApiNinjasClient(delay=args.delay, cache=cache) as client:
            puzzle = client.fetch(args.difficulty, args.width, args.height, args.seed)
    print(f"puzzle {puzzle.id}  {puzzle.size}x{puzzle.size} (boxes {puzzle.box_w}x{puzzle.box_h})  "
          f"{puzzle.difficulty or 'unknown'}  {puzzle.givens} givens")
    print(format_grid(puzzle.grid, puzzle.box_w, puzzle.box_h))
    recorder = Recorder(args.bench_dir, args.repeat)
    ok = True
    for name in _solver_names(args.solver):
        rec = recorder.record(make_solver(name), puzzle)
        _print_record(puzzle, rec)
        ok &= rec.ok
    return EXIT_OK if ok else EXIT_FAILED


def _iter_puzzles(args: argparse.Namespace, difficulty: str, cache: PuzzleCache, client):
    if args.from_cache:
        found = 0
        for p in cache.iter(difficulty, (args.width, args.height)):
            if found >= args.count:
                return
            found += 1
            yield p
        if found < args.count:
            print(f"warning: only {found} cached {difficulty} puzzles (wanted {args.count})", file=sys.stderr)
    else:
        for _ in range(args.count):
            yield client.fetch(difficulty, args.width, args.height)


def cmd_bench(args: argparse.Namespace) -> int:
    difficulties = [d.strip() for d in args.difficulty.split(",") if d.strip()]
    for d in difficulties:
        if d not in DIFFICULTIES:
            raise ConfigError(f"unknown difficulty {d!r}; choose from {', '.join(DIFFICULTIES)}")
    cache = PuzzleCache(args.data_dir)
    client = None if args.from_cache else ApiNinjasClient(delay=args.delay, cache=cache)
    recorder = Recorder(args.bench_dir, args.repeat)
    solvers = [make_solver(n) for n in _solver_names(args.solver)]
    failed = solves = 0
    try:
        for difficulty in difficulties:
            for puzzle in _iter_puzzles(args, difficulty, cache, client):
                line = []
                for solver in solvers:
                    rec = recorder.record(solver, puzzle)
                    solves += 1
                    if not rec.ok:
                        failed += 1
                    line.append(f"{solver.name}={fmt_ns(rec.doc['timing']['elapsed_ns_median'])}"
                                + ("" if rec.ok else " FAILED"))
                print(f"{difficulty:7} {puzzle.id}  " + "  ".join(line), flush=True)
    except QuotaExceededError as exc:
        print(f"stopping: {exc.message}\n{solves} solves were recorded before the quota ran out.", file=sys.stderr)
        return EXIT_ERROR
    finally:
        if client:
            client.close()
    print(f"{solves} solves recorded in {args.bench_dir}/ ({failed} failed)")
    return EXIT_OK if not failed else EXIT_FAILED


def cmd_report(args: argparse.Namespace) -> int:
    print(write_report(args.bench_dir))
    return EXIT_OK


def cmd_verify(args: argparse.Namespace) -> int:
    checked, problems = verify_benchmarks(args.bench_dir)
    for p in problems:
        print(p)
    print(f"checked {checked} benchmark files, {len(problems)} problems")
    return EXIT_OK if not problems else EXIT_FAILED


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # keep request logging quiet
    try:
        return {"solve": cmd_solve, "bench": cmd_bench, "report": cmd_report, "verify": cmd_verify}[args.command](args)
    except ApiError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return EXIT_ERROR
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
