"""Robustness benchmark for the paper's claims. Writes docs/benchmark.md and scratch/bench.json.

 1. Symmetry test: Inkala's puzzle under S random validity-preserving transforms (digit relabeling,
    row/column permutations inside bands/stacks, band/stack permutations, transpose). Every transform is
    the *same puzzle*, so any spread is sensitivity to tie-breaking and value order.
 2. A pool of P random minimal unique puzzles; the hardest 10% by plain-backtracking effort (a measure
    independent of the compared solvers) form the "hard" set.
 3. Wall-clock against a dict-style transcription of Norvig's solver (cross-checked: same solution, same
    number of search nodes as the instrumented version used for step counts).

Run: .venv/bin/python scripts/live/benchmark_full.py [S] [P]
"""
import json, random, statistics as st, sys, time
from math import comb
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "scripts/viz"), str(HERE), str(ROOT / "tests")]
import traces, norvig_ref
from common import count_solutions
from helpers import HARD_PUZZLE, random_puzzle
from sudokube.bench.recorder import make_solver, timed_solve

ALGOS = ("dlx", "nv", "sk", "sk_noR3")
LABEL = {"dlx": "Algorithm X", "nv": "Norvig", "sk": "Sudokube", "sk_noR3": "Sudokube, no R3", "bt": "Backtracking"}
BT_LIMIT = 300_000


def wt(tr):
    return (sum(1 for e in tr.events if e[2]), sum(1 for e in tr.events if e[2] == 0))


def measure(grid, bt=False):
    out = {}
    for name, fn in (("dlx", traces.dlx), ("nv", traces.norvig), ("sk", traces.sudokube),
                     ("sk_noR3", lambda g: traces.sudokube(g, no_r3=True))):
        tr, ok = fn(grid)
        assert ok, name
        out[name] = wt(tr)
        if name == "nv":
            flat = "".join(str(v) for r in grid for v in r)
            ref = norvig_ref.solve(flat)
            assert ref and norvig_ref.NODES == tr.nodes and all(tr.display[i] == int(ref[norvig_ref.squares[i]]) for i in range(81)), "norvig re-implementation disagrees with reference"
    if bt:
        try:
            tr, ok = traces.backtracking(grid, limit=BT_LIMIT)
            out["bt"] = wt(tr)[0]
        except OverflowError:
            out["bt"] = None  # more than BT_LIMIT events
    return out


# ------------------------------------------------------------------ transforms
def transform(grid, rng):
    perm = list(range(1, 10)); rng.shuffle(perm)
    def axis():
        bands = [0, 1, 2]; rng.shuffle(bands)
        order = []
        for b in bands:
            inner = [0, 1, 2]; rng.shuffle(inner)
            order += [b * 3 + i for i in inner]
        return order
    ro, co = axis(), axis()
    g = [[(perm[grid[ro[r]][co[c]] - 1] if grid[ro[r]][co[c]] else 0) for c in range(9)] for r in range(9)]
    if rng.random() < 0.5:
        g = [list(x) for x in zip(*g)]
    return g


def sym_job(seed):
    rng = random.Random(seed)
    return measure(transform(HARD_PUZZLE, rng))


def pool_job(seed):
    rng = random.Random(seed)
    while True:
        p, _ = random_puzzle(3, 3, rng, 1.0)
        order = [(r, c) for r in range(9) for c in range(9)]; rng.shuffle(order)
        for r, c in order:
            keep, p[r][c] = p[r][c], 0
            if count_solutions(p, 3, 3, 2) != 1:
                p[r][c] = keep
        break
    m = measure(p, bt=True)
    # independent hardness estimate: baseline effort on a *different relabeling* of the same puzzle
    # (selecting and evaluating on the same run would favor whichever solver was not used to select: regression to the mean)
    other = measure(transform(p, random.Random(seed + 77)))
    m["sel"] = other["dlx"][1] + other["nv"][1]
    return p, m


# ------------------------------------------------------------------ stats
def sign_p(k, n):
    if n == 0: return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2**n)


def boot_ci(diffs, rng, B=4000):
    n = len(diffs); means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(B))
    return means[int(.025 * B)], means[int(.975 * B)]


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]


def summary_rows(rows, title):
    """Markdown block: W per algorithm + paired comparisons of Sudokube against the others."""
    L = [f"**{title}** ({len(rows)} puzzles)", "", "| Algorithm | W mean | W median | W p90 | W max | W total |", "|---|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        w = [r[a][0] for r in rows]
        L.append(f"| {LABEL[a]} | {st.fmean(w):.1f} | {st.median(w):g} | {pct(w, .9)} | {max(w)} | {sum(w):,} |")
    L += ["", "| Sudokube vs | wins | ties | losses | sign-test p | mean W diff (95% bootstrap CI) | total W ratio other/Sudokube |", "|---|---:|---:|---:|---:|---|---:|"]
    rng = random.Random(1)
    for a in ("dlx", "nv", "sk_noR3"):
        d = [r["sk"][0] - r[a][0] for r in rows]
        w = sum(1 for x in d if x < 0); l = sum(1 for x in d if x > 0)
        lo, hi = boot_ci(d, rng)
        ratio = sum(r[a][0] for r in rows) / sum(r["sk"][0] for r in rows)
        L.append(f"| {LABEL[a]} | {w} | {len(d) - w - l} | {l} | {sign_p(w, w + l):.3g} | {st.fmean(d):+.1f} ({lo:+.1f}, {hi:+.1f}) | {ratio:.3f} |")
    return "\n".join(L) + "\n"


def timing(name, grids, reps=3):
    if name == "norvig_ref":
        flats = ["".join(str(v) for r in g for v in r) for g in grids]
        def one(f):
            t = time.perf_counter_ns(); assert norvig_ref.solve(f); return time.perf_counter_ns() - t
        per = [st.median(one(f) for _ in range(reps)) for f in flats]
    else:
        s = make_solver(name)
        per = [st.median(timed_solve(s, g, 3, 3).elapsed_ns for _ in range(reps)) for g in grids]
    return st.median(per) / 1e6, st.fmean(per) / 1e6, max(per) / 1e6


def main():
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    P = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
    t0 = time.time()
    with Pool(10) as pool:
        print(f"[1/3] symmetry test, {S} transforms of Inkala", flush=True)
        sym = pool.map(sym_job, range(S), chunksize=8)
        print(f"[2/3] pool of {P} minimal puzzles ({time.time() - t0:.0f}s)", flush=True)
        pool_out = pool.map(pool_job, range(10_000, 10_000 + P), chunksize=4)
    puzzles = [p for p, _ in pool_out]; rows = [m for _, m in pool_out]
    base = measure(HARD_PUZZLE)
    order = sorted(range(P), key=lambda i: (rows[i]["bt"] is not None, -(rows[i]["bt"] or 0)))  # censored (None) first
    hard_idx = [i for i in range(P) if rows[i]["bt"] is None]; hard = [rows[i] for i in hard_idx]  # backtracking needs > BT_LIMIT events
    # second selection: most numbers taken back by Algorithm X and Norvig, measured on a different relabeling of each puzzle
    srch = sorted(range(P), key=lambda i: -rows[i]["sel"])[: P // 10]; hard2 = [rows[i] for i in srch]
    censored = sum(1 for i in hard_idx if rows[i]["bt"] is None)

    print(f"[3/3] wall-clock ({time.time() - t0:.0f}s)", flush=True)
    rng = random.Random(5)
    sym_grids = [transform(HARD_PUZZLE, rng) for _ in range(20)]
    sets = {"random (first 150)": puzzles[:150], f"hard (a) by bt ({len(hard_idx)})": [puzzles[i] for i in hard_idx][:150],
            f"hard (b) by baseline effort ({len(srch)})": [puzzles[i] for i in srch][:150], "Inkala, 20 relabelings": sym_grids}
    solvers = ("norvig_ref", "dlx", "tensor_incr", "tensor_naive")
    tim = {sn: {s: timing(s, g) for s in solvers} for sn, g in sets.items()}

    md = ["# Benchmark: robustness of the Sudokube step-count claims", "",
          "Generated by `scripts/live/benchmark_full.py`. W = numbers written into the grid, T = taken back (see paper, Section Experiments). All solvers are pure Python, 9x9, one machine.", ""]
    md += ["## 1. Is Inkala's result an accident of tie-breaking? (symmetry test)", "",
           f"The same puzzle under {S} random relabelings (digit permutation, row/column permutations within bands, band/stack permutations, transpose). The original orientation is the first column.", "",
           "| Algorithm | original W | relabeled mean | median | min | max | p10 | p90 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        w = [r[a][0] for r in sym]
        md.append(f"| {LABEL[a]} | {base[a][0]} | {st.fmean(w):.0f} | {st.median(w):g} | {min(w)} | {max(w)} | {pct(w, .1)} | {pct(w, .9)} |")
    for a in ("dlx", "nv", "sk_noR3"):
        w = sum(1 for r in sym if r["sk"][0] < r[a][0]); l = sum(1 for r in sym if r["sk"][0] > r[a][0])
        md.append(f"\nSudokube writes fewer digits than {LABEL[a]} on {w}/{S} relabelings, more on {l}, equal on {S - w - l}; median ratio {st.median(r[a][0] / r['sk'][0] for r in sym):.2f}.")
    md += ["", "## 2. Random minimal puzzles vs. hard puzzles", "",
           f"Pool: {P} random minimal unique puzzles (seeded). Two *hard* subsets, both chosen without looking at Sudokube's own result: (a) the {len(hard_idx)} puzzles on which plain backtracking needs more than {BT_LIMIT:,} events; (b) the {len(srch)} (10%) puzzles on which Algorithm X and Norvig together took back the most numbers **when run on a different relabeling of the same puzzle** (selecting and evaluating on the same run would favor whichever solver did not take part in the selection, by regression to the mean). ", "",
           summary_rows(rows, "All puzzles"), summary_rows(hard, "Hard (a): backtracking > limit"),
           "",
           summary_rows(hard2, "Hard (b): baseline effort on another relabeling")]
    md += ["## 3. Wall-clock time (ms per puzzle, median of 3 runs per puzzle; median / mean / worst over the set)", "",
           "| Puzzle set | Norvig (dict-style reference) | Algorithm X | Sudokube `tensor_incr` | `tensor_naive` |", "|---|---|---|---|---|"]
    for sn, t in tim.items():
        md.append(f"| {sn} | " + " | ".join(f"{t[s][0]:.2f} / {t[s][1]:.2f} / {t[s][2]:.1f}" for s in solvers) + " |")
    md += ["", "## 4. Validation", "",
           f"* The instrumented Norvig re-implementation used for step counts agrees with the dict-style reference on every one of the {S + P + 1} puzzles above (same solution, same number of search nodes).",
           "* Every trace ends on a valid solution of the puzzle (asserted for all solvers).",
           f"* Published corpora and compiled solvers (JSolve, tdoku) are in `docs/benchmark-external.md`; a SAT solver and tdoku's SIMD solvers were not run.", ""]
    (ROOT / "docs/benchmark.md").write_text("\n".join(md))
    (ROOT / "scratch").mkdir(exist_ok=True)
    (ROOT / "scratch/bench.json").write_text(json.dumps({"sym": sym, "rows": rows, "hard_idx": hard_idx, "timing": tim}))
    print("\n".join(md)); print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
