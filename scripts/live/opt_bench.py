"""Quick A/B timing for optimization experiments on tensor_incr (and dlx for reference)."""

import json, random, statistics, sys, time, gc
from common import ROOT
from helpers import HARD_PUZZLE, random_puzzle
from sudokube.api_client import puzzle_from_dict
from sudokube.solvers.tensor_incr import TensorIncr
from sudokube.solvers.dlx import DLX

def corpus():
    rng = random.Random(4242)
    fx = [puzzle_from_dict(json.loads(p.read_text())).grid for d in ("medium", "hard") for p in sorted((ROOT / "tests/fixtures" / d).glob("*.json"))]
    stuck = [random_puzzle(3, 3, rng, 0.28)[0] for _ in range(60)]
    big = [random_puzzle(4, 3, rng, 0.33)[0] for _ in range(6)]
    return [(g, 3, 3) for g in fx + stuck + [HARD_PUZZLE]] + [(g, 4, 3) for g in big]

def run(solver, items, reps=5):
    best = 1e18
    for _ in range(reps):
        gc.disable(); t = time.perf_counter()
        guesses = 0
        for g, bw, bh in items:
            guesses += solver.solve(g, bw, bh).stats.guesses or 0
        el = time.perf_counter() - t; gc.enable()
        best = min(best, el)
    return best * 1000, guesses

items = corpus()
ms, g = run(TensorIncr(), items)
print(f"tensor_incr total {ms:.1f} ms  guesses {g}")
ms, _ = run(DLX(), items, 3)
print(f"dlx         total {ms:.1f} ms")
