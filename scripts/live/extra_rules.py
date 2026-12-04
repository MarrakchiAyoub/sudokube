"""How much would rules beyond R1-R3 help? Measured on unique-solution puzzles (no change to the solvers).

Rules tried on top of the R1-R3 fixed point (each followed by R1-R3 again via IncrState.propagate):
  claiming   box-line reduction: a value confined to one box within a row/column is removed from the rest of that box
  naked      naked pairs and triples
  hidden     hidden pairs and triples
  fish       X-wing and swordfish (rows and columns)
"""

from __future__ import annotations

import json
import random
import sys
from itertools import combinations

from common import ROOT, count_solutions  # noqa: E402
from helpers import HARD_PUZZLE, random_puzzle  # noqa: E402

from sudokube.api_client import puzzle_from_dict  # noqa: E402
from sudokube.geometry import get_geometry  # noqa: E402
from sudokube.solvers.base import grid_to_internal  # noqa: E402
from sudokube.solvers.search import new_tensor_stats  # noqa: E402
from sudokube.solvers.tensor_incr import IncrState  # noqa: E402


def bits(m):
    while m:
        low = m & -m
        yield low.bit_length() - 1
        m ^= low


def claiming(st):
    g, n, removed = st.g, st.n, 0
    for u in range(2 * n):
        cells = g.units[u]
        for v in range(n):
            where = [c for c in cells if st.cand[c] >> v & 1]
            if len(where) < 2:
                continue
            boxes = {g.box_of[c] for c in where}
            if len(boxes) == 1:
                b = boxes.pop()
                for c in g.boxes[b]:
                    if c not in cells and st.eliminate(c, v):
                        removed += 1
    return removed


def naked(st, ks=(2, 3)):
    g, removed = st.g, 0
    for unit in g.units:
        for k in ks:
            cells = [c for c in unit if 2 <= st.cell_cnt[c] <= k]
            for combo in combinations(cells, k):
                union = 0
                for c in combo:
                    union |= st.cand[c]
                if bin(union).count("1") == k:
                    for c in unit:
                        if c not in combo:
                            for v in bits(st.cand[c] & union):
                                if st.eliminate(c, v):
                                    removed += 1
    return removed


def hidden(st, ks=(2, 3)):
    g, n, removed = st.g, st.n, 0
    for unit in g.units:
        pos = {v: [c for c in unit if st.cand[c] >> v & 1] for v in range(n)}
        free = [v for v in range(n) if 2 <= len(pos[v]) <= 3]
        for k in ks:
            for combo in combinations(free, k):
                cells = set()
                for v in combo:
                    cells.update(pos[v])
                if len(cells) == k:
                    keep = sum(1 << v for v in combo)
                    for c in cells:
                        for v in bits(st.cand[c] & ~keep):
                            if st.eliminate(c, v):
                                removed += 1
    return removed


def fish(st, ks=(2, 3)):
    """X-wing / swordfish: v confined to k columns across k rows leaves those columns elsewhere (and vice versa)."""
    g, n, removed = st.g, st.n, 0
    for v in range(n):
        for by_rows in (True, False):
            lines = g.rows if by_rows else g.cols
            cross = g.cols if by_rows else g.rows
            cover = {i: [j for j, c in enumerate(lines[i]) if st.cand[c] >> v & 1] for i in range(n)}
            for k in ks:
                base = [i for i in range(n) if 2 <= len(cover[i]) <= k]
                for combo in combinations(base, k):
                    cols = {j for i in combo for j in cover[i]}
                    if len(cols) != k:
                        continue
                    for j in cols:
                        for i, c in enumerate(cross[j]):
                            if i not in combo and st.eliminate(c, v):
                                removed += 1
    return removed


RULESETS = {
    "R1-R3": [],
    "+claiming": [claiming],
    "+naked": [claiming, naked],
    "+hidden": [claiming, naked, hidden],
    "+fish (all)": [claiming, naked, hidden, fish],
}


def run(grid, bw, bh, rules):
    geom = get_geometry(bw, bh)
    st = IncrState(geom, new_tensor_stats())
    st.load_givens(grid_to_internal(grid, geom.n))
    if not st.propagate():
        return None
    while True:
        changed = 0
        for rule in rules:
            changed += rule(st)
            if not st.propagate():
                return None
        if not changed:
            return st


def main():
    rng = random.Random(7)
    corpus = {"Inkala": [HARD_PUZZLE]}
    unique = []
    while len(unique) < 60:
        p, _ = random_puzzle(3, 3, rng, 1.0)  # full grid, then remove cells while the solution stays unique
        order = [(r, c) for r in range(9) for c in range(9)]
        rng.shuffle(order)
        for r, c in order:
            keep, p[r][c] = p[r][c], 0
            if count_solutions(p, 3, 3, 2) != 1:
                p[r][c] = keep
        unique.append(p)
    corpus["minimal unique 9x9"] = unique
    fx = [puzzle_from_dict(json.loads(f.read_text())) for f in sorted((ROOT / "tests/fixtures/medium").glob("*.json"))]
    corpus["API medium (unique ones)"] = [p.grid for p in fx if count_solutions(p.grid, 3, 3, 2) == 1]
    print(f"{'corpus':26}{'n':>5} " + " ".join(f"{k:>12}" for k in RULESETS))
    for name, grids in corpus.items():
        row = []
        for rules in RULESETS.values():
            solved = 0
            for g in grids:
                st = run(g, 3, 3, rules)
                assert st is not None, "rule removed a true value"
                solved += st.is_solved()
            row.append(f"{solved}/{len(grids)}")
        print(f"{name:26}{len(grids):>5} " + " ".join(f"{r:>12}" for r in row))
    # soundness: the true solution must survive every rule on unique puzzles


if __name__ == "__main__":
    sys.exit(main())
