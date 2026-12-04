"""Measurements for the optimization phase: per-difficulty stats, scaling curve and cProfile.

Usage: python scripts/live/perf.py [--profile] [--json OUT]
"""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import random
import statistics
import sys
from pathlib import Path

from common import ROOT  # noqa: E402
from helpers import HARD_PUZZLE, random_puzzle  # noqa: E402

from sudokube.api_client import puzzle_from_dict  # noqa: E402
from sudokube.bench.recorder import make_solver, timed_solve  # noqa: E402

SOLVERS = ("tensor_naive", "tensor_incr", "dlx")


def median_ns(solver, grid, bw, bh, repeats=5) -> int:
    solver_obj = make_solver(solver)
    timed_solve(solver_obj, grid, bw, bh)
    return int(statistics.median(timed_solve(solver_obj, grid, bw, bh).elapsed_ns for _ in range(repeats)))


def load_fixtures():
    out = {}
    for d in ("easy", "medium", "hard"):
        out[d] = [puzzle_from_dict(json.loads(p.read_text())) for p in sorted((ROOT / "tests/fixtures" / d).glob("*.json"))]
    return out


def fmt(ns):
    return f"{ns / 1e6:8.2f} ms" if ns >= 1e5 else f"{ns / 1e3:8.1f} us"


def per_difficulty(result):
    print("\n== API fixtures: median solve time per puzzle, and propagation stats ==")
    for d, puzzles in load_fixtures().items():
        row = {s: statistics.median(median_ns(s, p.grid, p.box_w, p.box_h, 3) for p in puzzles) for s in SOLVERS}
        stats = [make_solver("tensor_incr").solve(p.grid, p.box_w, p.box_h).stats for p in puzzles]
        sbp = sum(1 for s in stats if s.solved_by_propagation)
        print(f"{d:7} " + "  ".join(f"{s}={fmt(v)}" for s, v in row.items()) +
              f" | by propagation {sbp}/{len(stats)} | mean guesses {statistics.fmean(s.guesses for s in stats):.1f}"
              f" backtracks {statistics.fmean(s.backtracks for s in stats):.1f}"
              f" | mean cands after fixpoint {statistics.fmean(s.candidates_after_first_fixpoint for s in stats):.0f}")
        result["difficulty"][d] = {s: v for s, v in row.items()} | {"by_propagation": sbp, "n": len(stats)}


def scaling(result):
    print("\n== Scaling: random 35%-clue puzzles, median over 6 puzzles ==")
    rng = random.Random(99)
    for bw, bh in [(2, 2), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4)]:
        n = bw * bh
        puzzles = [random_puzzle(bw, bh, rng, 0.35)[0] for _ in range(6)]
        row = {s: statistics.median(median_ns(s, p, bw, bh, 3) for p in puzzles) for s in SOLVERS}
        print(f"N={n:2} " + "  ".join(f"{s}={fmt(v)}" for s, v in row.items()))
        result["scaling"][str(n)] = row


def profile(name, grids, bw, bh):
    solver = make_solver(name)
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(5):
        for g in grids:
            solver.solve(g, bw, bh)
    pr.disable()
    print(f"\n== cProfile {name} ==")
    pstats.Stats(pr).sort_stats("tottime").print_stats(8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()
    result = {"difficulty": {}, "scaling": {}}
    per_difficulty(result)
    scaling(result)
    inkala = median_ns("tensor_incr", HARD_PUZZLE, 3, 3, 3), median_ns("dlx", HARD_PUZZLE, 3, 3, 3)
    print(f"\nInkala hardest: tensor_incr={fmt(inkala[0])} dlx={fmt(inkala[1])}")
    if args.profile:
        grids = [p.grid for p in load_fixtures()["hard"]]
        for name in ("tensor_incr", "tensor_naive"):
            profile(name, grids, 3, 3)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
