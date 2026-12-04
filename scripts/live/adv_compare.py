"""Basic vs advanced tensor_incr on 60 minimal unique 9x9 puzzles, Inkala and the real fixtures."""

import json, random, statistics
from common import ROOT, count_solutions
from helpers import HARD_PUZZLE, random_puzzle
from sudokube.api_client import puzzle_from_dict
from sudokube.bench.recorder import make_solver, timed_solve

rng = random.Random(7)
unique = []
while len(unique) < 60:
    p, _ = random_puzzle(3, 3, rng, 1.0)
    order = [(r, c) for r in range(9) for c in range(9)]
    rng.shuffle(order)
    for r, c in order:
        keep, p[r][c] = p[r][c], 0
        if count_solutions(p, 3, 3, 2) != 1:
            p[r][c] = keep
    unique.append(p)
fx = {d: [puzzle_from_dict(json.loads(f.read_text())).grid for f in sorted((ROOT / "tests/fixtures" / d).glob("*.json"))] for d in ("easy", "medium", "hard")}
sets = {"minimal unique 9x9 (60)": unique, "Inkala": [HARD_PUZZLE], **{f"API {d} (10)": g for d, g in fx.items()}}
print(f"{'corpus':26}{'solver':18}{'by propagation':>15}{'mean guesses':>14}{'median time':>14}")
for name, grids in sets.items():
    for sname in ("tensor_incr", "tensor_incr_adv", "tensor_naive", "tensor_naive_adv"):
        sv = make_solver(sname)
        res = [timed_solve(sv, g, 3, 3) for g in grids]
        assert all(r.solved for r in res)
        sbp = sum(1 for r in res if r.stats.solved_by_propagation)
        gs = statistics.fmean(r.stats.guesses for r in res)
        t = statistics.median(r.elapsed_ns for r in res) / 1e6
        print(f"{name:26}{sname:18}{sbp:>9}/{len(grids):<5}{gs:>14.2f}{t:>11.2f} ms")
