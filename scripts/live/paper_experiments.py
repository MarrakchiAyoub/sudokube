"""Numbers quoted in docs/paper/sudokube.tex: written numbers (steps) per algorithm, R3 ablation, timing."""

from math import comb
import random, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viz"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import traces
from common import count_solutions
from helpers import HARD_PUZZLE, random_puzzle
from sudokube.bench.recorder import make_solver, timed_solve

def sign_p(k, n):  # two-sided exact sign test
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2**n
    return min(1.0, 2 * tail)
sign_p_ = sign_p

def measure(grid):
    out = {}
    for name, fn in (("dlx", traces.dlx), ("nv", traces.norvig), ("sk", traces.sudokube), ("sk_noR3", lambda g: traces.sudokube(g, no_r3=True))):
        tr, ok = fn(grid)
        assert ok
        ev = tr.events
        out[name] = (sum(1 for e in ev if e[2]), sum(1 for e in ev if e[2] == 0))
    try:
        tr, ok = traces.backtracking(grid, limit=5_000_000)
        out["bt"] = (sum(1 for e in tr.events if e[2]), sum(1 for e in tr.events if e[2] == 0))
    except OverflowError:
        out["bt"] = None
    return out

print("Inkala:", measure(HARD_PUZZLE))

rng = random.Random(2027)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
puzzles = []
while len(puzzles) < N:
    p, _ = random_puzzle(3, 3, rng, 1.0)
    order = [(r, c) for r in range(9) for c in range(9)]
    rng.shuffle(order)
    for r, c in order:
        keep, p[r][c] = p[r][c], 0
        if count_solutions(p, 3, 3, 2) != 1:
            p[r][c] = keep
    puzzles.append(p)
rows = [measure(p) for p in puzzles]
print(f"\n{N} minimal unique 9x9 puzzles (givens: mean {statistics.fmean(sum(1 for r in p for v in r if v) for p in puzzles):.1f})")
for key in ("dlx", "nv", "sk", "sk_noR3"):
    w = [r[key][0] for r in rows]; e = [r[key][1] for r in rows]
    print(f"{key:8} writes mean {statistics.fmean(w):8.1f} median {statistics.median(w):7.1f} max {max(w):6}  taken back mean {statistics.fmean(e):7.1f} median {statistics.median(e):6.1f}")
bt = [r["bt"] for r in rows if r["bt"]]
print(f"bt       writes mean {statistics.fmean(b[0] for b in bt):8.1f} median {statistics.median(b[0] for b in bt):7.1f} ({len(bt)}/{N} within 5M steps)")
lt = sum(1 for r in rows if r["sk"][0] < r["dlx"][0]); eq = sum(1 for r in rows if r["sk"][0] == r["dlx"][0]); gt = N - lt - eq
print(f"Sudokube writes fewer / equal / more than DLX on: {lt} / {eq} / {gt} puzzles")
lt = sum(1 for r in rows if r["sk"][0] < r["sk_noR3"][0]); eq = sum(1 for r in rows if r["sk"][0] == r["sk_noR3"][0]); gt = N - lt - eq
print(f"Sudokube with R3 writes fewer / equal / more than without R3: {lt} / {eq} / {gt}")
w = sum(1 for r in rows if r["sk"][0] < r["nv"][0]); l = sum(1 for r in rows if r["sk"][0] > r["nv"][0])
print(f"Sudokube vs Norvig: {w} wins, {N - w - l - 0} non-wins ({l} losses); sign test p = {sign_p_(w, w + l):.4g}")
tot = {k: sum(r[k][0] for r in rows) for k in ("dlx", "nv", "sk", "sk_noR3")}
print("total writes:", tot, "ratio dlx/sk = %.2f" % (tot["dlx"] / tot["sk"]))
lt = sum(1 for r in rows if r["nv"][0] < r["dlx"][0]); eq = sum(1 for r in rows if r["nv"][0] == r["dlx"][0])
print(f"Norvig writes fewer / equal / more than DLX on: {lt} / {eq} / {N - lt - eq}")
# wall clock
def med(name, grids):
    s = make_solver(name); return statistics.median(statistics.median(timed_solve(s, g, 3, 3).elapsed_ns for _ in range(3)) for g in grids) / 1e6
print("median wall-clock per puzzle (ms):", {n: round(med(n, puzzles), 3) for n in ("tensor_incr", "dlx", "tensor_naive")}, "| Inkala:", {n: round(med(n, [HARD_PUZZLE]), 2) for n in ("tensor_incr", "dlx")})

w = sum(1 for r in rows if r["sk"][0] < r["dlx"][0]); l = sum(1 for r in rows if r["sk"][0] > r["dlx"][0])
print(f"sign test sk vs dlx (ties dropped): {w} wins, {l} losses, p = {sign_p(w, w + l):.3f}")
w = sum(1 for r in rows if r["sk"][0] < r["sk_noR3"][0]); l = sum(1 for r in rows if r["sk"][0] > r["sk_noR3"][0])
print(f"sign test sk vs sk_noR3 (ties dropped): {w} wins, {l} losses, p = {sign_p(w, w + l):.4f}")
hard = [r for r in rows if r["dlx"][1] > 0]
print(f"\npuzzles on which DLX had to take back a number: {len(hard)}")
for key in ("dlx", "sk", "sk_noR3"):
    print(f"  {key:8} writes mean {statistics.fmean(r[key][0] for r in hard):7.1f} median {statistics.median(r[key][0] for r in hard):6.1f}")
w = sum(1 for r in hard if r["sk"][0] < r["dlx"][0]); l = sum(1 for r in hard if r["sk"][0] > r["dlx"][0]); t = len(hard) - w - l
print(f"  sk fewer/equal/more writes than dlx: {w}/{t}/{l}, p = {sign_p(w, w + l):.3f}")
print("worst single puzzle for sk relative to dlx:", max((r["sk"][0] / r["dlx"][0], r["sk"][0], r["dlx"][0]) for r in rows))
print("best single puzzle for sk relative to dlx:", min((r["sk"][0] / r["dlx"][0], r["sk"][0], r["dlx"][0]) for r in rows))
