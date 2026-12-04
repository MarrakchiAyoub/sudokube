"""Differential fuzz run: all three solvers on thousands of random puzzles (no API quota).

Checks, per puzzle:
  * every solver returns a grid that passes validate_solution (or all agree it is unsolvable);
  * tensor_naive and tensor_incr reach the same first-fixpoint tensor;
  * the fixed point never eliminates the value of the solution the puzzle was cut from
    (soundness of R1-R3);
  * invariants: each candidate is removed once (no guesses => eliminated == N^3 - after_fixpoint),
    passes <= N^3 - N^2 + 1 on the first propagation, guesses == 0 <=> solved_by_propagation.
Failures are saved to scratch/live/failures/ so they can be replayed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from helpers import HARD_PUZZLE, random_puzzle  # noqa: E402

from sudokube.solvers import tensor_incr, tensor_naive  # noqa: E402
from sudokube.solvers.base import validate_solution  # noqa: E402
from sudokube.solvers.dlx import DLX  # noqa: E402
from sudokube.solvers.tensor_incr import TensorIncr, TensorIncrAdv  # noqa: E402
from sudokube.solvers.tensor_naive import TensorNaive, TensorNaiveAdv  # noqa: E402

FAIL_DIR = ROOT / "scratch" / "live" / "failures"
# (box_w, box_h, number of puzzles, include naive?)
PLAN = [(2, 2, 400, True), (3, 2, 400, True), (2, 3, 400, True), (3, 3, 1200, True),
        (4, 2, 150, True), (4, 3, 60, True), (3, 4, 60, True), (4, 4, 12, True)]


def check_puzzle(puzzle, bw, bh, solution, tag, failures, counters):
    n = bw * bh
    probs = []
    results = {}
    for name, solver in (("tensor_naive", TensorNaive()), ("tensor_incr", TensorIncr()), ("dlx", DLX()),
                         ("tensor_naive_adv", TensorNaiveAdv()), ("tensor_incr_adv", TensorIncrAdv())):
        try:
            results[name] = solver.solve([r[:] for r in puzzle], bw, bh)
        except Exception as exc:  # noqa: BLE001
            probs.append(f"{name} crashed: {type(exc).__name__}: {exc}")
    if len(results) == 5:
        solvable = {k: r.solved for k, r in results.items()}
        if len(set(solvable.values())) != 1:
            probs.append(f"solvers disagree on solvability: {solvable}")
        for k, r in results.items():
            if r.solved and not validate_solution(r.grid, bw, bh, puzzle):
                probs.append(f"{k} returned an invalid grid")
            if solution is not None and not r.solved:
                probs.append(f"{k} failed on a solvable puzzle: {r.error}")
        for k in ("tensor_naive", "tensor_incr"):
            r = results[k]
            s = r.stats
            if r.solved:
                if (s.guesses == 0) != bool(s.solved_by_propagation):
                    probs.append(f"{k}: guesses/solved_by_propagation inconsistent")
            if r.solved and s.guesses == 0 and s.candidates_eliminated != n**3 - s.candidates_after_first_fixpoint:
                probs.append(f"{k}: eliminated {s.candidates_eliminated} != {n**3} - {s.candidates_after_first_fixpoint}")
            if r.solved and s.guesses == 0 and not (1 <= s.passes <= n**3 - n**2 + 1) and k == "tensor_naive":
                probs.append(f"{k}: passes {s.passes} out of bounds")
        ok_c, Cc = tensor_naive.first_fixpoint_tensor(puzzle, bw, bh, advanced=True)
        ok_d, Cd = tensor_incr.first_fixpoint_tensor(puzzle, bw, bh, advanced=True)
        if ok_c != ok_d:
            probs.append(f"advanced fixpoint contradiction flag differs: naive={ok_c} incr={ok_d}")
        elif ok_c:
            if not np.array_equal(Cc, Cd):
                probs.append("advanced first-fixpoint tensors differ between naive and incr")
            if solution is not None and not all(Cc[r, c, solution[r][c] - 1] for r in range(n) for c in range(n)):
                probs.append("advanced rules eliminated the true value")
            ok_base, Cbase = tensor_incr.first_fixpoint_tensor(puzzle, bw, bh)
            if ok_base and not (Cc <= Cbase).all():
                probs.append("advanced fixpoint is weaker than the basic one")
        a = results["tensor_naive"].stats
        b = results["tensor_incr"].stats
        if (results["tensor_naive"].error is None and results["tensor_incr"].error is None
                and a.candidates_after_first_fixpoint != b.candidates_after_first_fixpoint):
            probs.append("first-fixpoint candidate counts differ between naive and incr")
        ok_a, Ca = tensor_naive.first_fixpoint_tensor(puzzle, bw, bh)
        ok_b, Cb = tensor_incr.first_fixpoint_tensor(puzzle, bw, bh)
        if ok_a != ok_b:
            probs.append(f"fixpoint contradiction flag differs: naive={ok_a} incr={ok_b}")
        elif ok_a:
            if not np.array_equal(Ca, Cb):
                probs.append("first-fixpoint tensors differ between naive and incr")
            if solution is not None:
                for r in range(n):
                    for c in range(n):
                        if not Ca[r, c, solution[r][c] - 1]:
                            probs.append(f"fixpoint eliminated the true value at ({r},{c})")
                            break
                    else:
                        continue
                    break
            counters["stuck" if Ca.sum() > n * n else "propagation_only"] += 1
    counters[f"checked_{n}x{n}"] += 1
    if probs:
        FAIL_DIR.mkdir(parents=True, exist_ok=True)
        path = FAIL_DIR / f"{tag}.json"
        path.write_text(json.dumps({"box_w": bw, "box_h": bh, "puzzle": puzzle, "solution": solution, "problems": probs}))
        failures.append((tag, probs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every puzzle count")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    failures: list = []
    counters: Counter = Counter()
    t0 = time.time()
    for bw, bh, count, _ in PLAN:
        for i in range(max(1, int(count * args.scale))):
            frac = rng.choice([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7])
            puzzle, sol = random_puzzle(bw, bh, rng, frac)
            check_puzzle(puzzle, bw, bh, sol, f"rand_{bw}x{bh}_{i}", failures, counters)
        print(f"  {bw}x{bh} boxes done ({time.time() - t0:.0f}s)", flush=True)
    # corner cases
    n9 = [[0] * 9 for _ in range(9)]
    check_puzzle(n9, 3, 3, None, "empty9", failures, counters)
    check_puzzle(HARD_PUZZLE, 3, 3, None, "inkala", failures, counters)
    for i in range(30):  # near-complete: one or two cells blanked
        puzzle, sol = random_puzzle(3, 3, rng, 1.0)
        for _ in range(rng.choice([1, 2])):
            puzzle[rng.randrange(9)][rng.randrange(9)] = 0
        check_puzzle(puzzle, 3, 3, sol, f"nearfull_{i}", failures, counters)
    full, sol = random_puzzle(3, 3, rng, 1.0)
    check_puzzle(full, 3, 3, sol, "full", failures, counters)
    # corrupted puzzles: solvers must agree on (un)solvability and fail cleanly
    for i in range(300):
        bw, bh = rng.choice([(3, 3), (2, 2), (3, 2)])
        n = bw * bh
        puzzle, _ = random_puzzle(bw, bh, rng, rng.choice([0.25, 0.4]))
        puzzle[rng.randrange(n)][rng.randrange(n)] = rng.randint(1, n)
        check_puzzle(puzzle, bw, bh, None, f"corrupt_{i}", failures, counters)
    print(f"\nchecked {sum(v for k, v in counters.items() if k.startswith('checked'))} puzzles in {time.time() - t0:.0f}s")
    print(dict(sorted(counters.items())))
    print(f"{len(failures)} failing puzzles")
    for tag, probs in failures[:15]:
        print(" ", tag, probs[:3])
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
