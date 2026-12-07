"""Record which numbers each algorithm writes into the grid, in order, for the comparison animation.

Only placements and removals are recorded, never candidates or internal state:

* ``backtracking``: plain depth-first guessing, first empty cell (row-major), values 1..9 in order;
* ``dlx``: the real ``sudokube.solvers.dlx._Matrix`` search (Algorithm X), observed through its
  ``solution`` stack (append = a row is selected, pop = it is undone);
* ``norvig``: Peter Norvig's propagate-and-search algorithm ("Solving Every Sudoku Puzzle", 2006),
  re-implemented from its description: naked-single and hidden-single propagation, then search on the
  square with the fewest digits (ties by position) on a copy of the state;
* ``sudokube``: the real ``IncrState`` (R1-R3 propagation) and the real ``search()`` fallback, observed
  through ``eliminate`` (a cell drops to one candidate), ``place`` and ``copy`` (a branch is abandoned).

Event = (cell, value, kind): kind 1 = certain (deduced / forced), 2 = guess, 0 = the cell is cleared.
"""

from __future__ import annotations

import base64
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sudokube.geometry import get_geometry  # noqa: E402
from sudokube.solvers.base import grid_to_internal, validate_solution  # noqa: E402
from sudokube.solvers.dlx import _Matrix  # noqa: E402
from sudokube.solvers.search import new_tensor_stats, search  # noqa: E402
from sudokube.solvers.tensor_incr import IncrState  # noqa: E402

CLEAR, CERTAIN, GUESS = 0, 1, 2


class Trace:
    def __init__(self, grid):
        self.events: list[tuple[int, int, int]] = []
        self.display = {r * 9 + c: grid[r][c] for r in range(9) for c in range(9) if grid[r][c]}
        self.active = False
        self.limit = None

    def emit(self, cell, value, kind):
        if kind == CLEAR:
            self.display.pop(cell, None)
        else:
            self.display[cell] = value
        self.events.append((cell, value, kind))
        if self.limit and len(self.events) > self.limit:
            raise OverflowError


# ---------------------------------------------------------------- plain backtracking
def backtracking(grid, limit=None):
    tr = Trace(grid)
    tr.limit = limit
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    for r in range(9):
        for c in range(9):
            if grid[r][c]:
                b = 1 << grid[r][c]
                rows[r] |= b
                cols[c] |= b
                boxes[r // 3 * 3 + c // 3] |= b
    empties = [(r, c) for r in range(9) for c in range(9) if not grid[r][c]]
    cur = [0] * len(empties)
    i = 0
    while 0 <= i < len(empties):
        r, c = empties[i]
        bi = r // 3 * 3 + c // 3
        v = cur[i]
        if v:  # take back the digit tried before
            b = 1 << v
            rows[r] &= ~b
            cols[c] &= ~b
            boxes[bi] &= ~b
        v += 1
        used = rows[r] | cols[c] | boxes[bi]
        while v <= 9 and (used >> v) & 1:
            v += 1
        if v <= 9:
            b = 1 << v
            rows[r] |= b
            cols[c] |= b
            boxes[bi] |= b
            cur[i] = v
            tr.emit(r * 9 + c, v, GUESS)
            i += 1
        else:
            cur[i] = 0
            tr.emit(r * 9 + c, 0, CLEAR)
            i -= 1
    return tr, i == len(empties)


# ---------------------------------------------------------------- Algorithm X / dancing links
class _TracedStack(list):
    def __init__(self, mat, tr):
        super().__init__()
        self.mat, self.tr = mat, tr

    def append(self, p):
        super().append(p)
        if not self.tr.active:
            return
        m = self.mat
        chosen = [m.C[m.first[p] + k] for k in range(4) if m.covered[m.C[m.first[p] + k]]]
        forced = bool(chosen) and min(m.S[c] for c in chosen) == 1
        self.tr.emit(p // 9, p % 9 + 1, CERTAIN if forced else GUESS)

    def pop(self):
        p = super().pop()
        if self.tr.active:
            self.tr.emit(p // 9, 0, CLEAR)
        return p


def dlx(grid, limit=None):
    tr = Trace(grid)
    tr.limit = limit
    mat = _Matrix(3, 3)
    mat.solution = _TracedStack(mat, tr)
    for cell, v in enumerate(grid_to_internal(grid, 9)):
        if v >= 0:
            assert mat.select_given(cell * 9 + v)
    tr.active = True
    return tr, mat.search()


# ---------------------------------------------------------------- Norvig's propagate-and-search
def norvig(grid, limit=None):
    tr = Trace(grid)
    tr.limit = limit
    units = ([[r * 9 + c for c in range(9)] for r in range(9)]
             + [[r * 9 + c for r in range(9)] for c in range(9)]
             + [[(br * 3 + r) * 9 + bc * 3 + c for r in range(3) for c in range(3)]
                for br in range(3) for bc in range(3)])
    units_of = [[u for u in units if s in u] for s in range(81)]
    peers = [sorted({x for u in units_of[s] for x in u} - {s}) for s in range(81)]
    tr.nodes = 0
    guess_cell = [None]
    log: list[int] = []  # cells written since the current search level was entered

    def eliminate(vals, s, d):
        if d not in vals[s]:
            return True
        vals[s] = vals[s].replace(d, "")
        if not vals[s]:
            return False
        if len(vals[s]) == 1:
            d2 = vals[s]
            if s not in tr.display:
                tr.emit(s, int(d2), GUESS if s == guess_cell[0] else CERTAIN)
                log.append(s)
            if not all(eliminate(vals, s2, d2) for s2 in peers[s]):
                return False
        for u in units_of[s]:
            places = [x for x in u if d in vals[x]]
            if not places:
                return False
            if len(places) == 1 and not assign(vals, places[0], d):
                return False
        return True

    def assign(vals, s, d):
        return all(eliminate(vals, s, d2) for d2 in vals[s].replace(d, ""))

    def search(vals):
        tr.nodes += 1
        if all(len(v) == 1 for v in vals):
            return vals
        _, s = min((len(vals[x]), x) for x in range(81) if len(vals[x]) > 1)
        for d in vals[s]:
            mark = len(log)
            nxt = vals[:]
            guess_cell[0] = s
            ok = assign(nxt, s, d)
            guess_cell[0] = None
            res = search(nxt) if ok else None
            if res:
                return res
            while len(log) > mark:  # this branch failed: take its numbers back
                tr.emit(log[-1], 0, CLEAR)
                log.pop()
        return None

    vals = ["123456789"] * 81
    for cell, v in enumerate(grid_to_internal(grid, 9)):
        if v >= 0 and not assign(vals, cell, str(v + 1)):
            return tr, False
    res = search(vals)
    if res is None:
        return tr, False
    assert {c: int(res[c]) for c in range(81)} == dict(tr.display), "trace does not end on the solved grid"
    return tr, True


# ---------------------------------------------------------------- Sudokube (tensor_incr + fallback search)
def sudokube(grid, limit=None, no_r3=False):
    tr = Trace(grid)
    tr.limit = limit
    tr.guess_next = False
    tr.guess_cell = None

    class Traced(IncrState):
        def _pointing(self, b, v):
            if not no_r3:  # ablation switch: R3 off leaves only R1 and R2
                super()._pointing(b, v)

        def eliminate(self, cell, v):
            before = self.cell_cnt[cell]
            done = super().eliminate(cell, v)
            if done and before == 2 and self.cell_cnt[cell] == 1 and tr.active:
                tr.emit(cell, self.cand[cell].bit_length(), GUESS if cell == tr.guess_cell else CERTAIN)
            return done

        def place(self, cell, v):
            if tr.guess_next:
                tr.guess_next, tr.guess_cell = False, cell
            done = super().place(cell, v)
            tr.guess_cell = None
            return done

        def copy(self):
            # a branch is being abandoned: show the grid as the parent state knows it
            for cell in reversed(list(tr.display)):
                if self.cell_cnt[cell] != 1:
                    tr.emit(cell, 0, CLEAR)
            tr.guess_next = True
            return super().copy()

    stats = new_tensor_stats()
    state = Traced(get_geometry(3, 3), stats)
    state.load_givens(grid_to_internal(grid, 9))
    for cell in range(81):  # cells that became single while the givens were loaded
        if state.cell_cnt[cell] == 1 and cell not in tr.display:
            tr.emit(cell, state.cand[cell].bit_length(), CERTAIN)
    tr.active = True
    if not state.propagate():
        return tr, False
    if state.is_solved():
        final = state
    else:
        final = search(state, stats)
        if final is None:
            return tr, False
    solved = validate_solution(final.to_grid(), 3, 3, grid)
    assert solved and {c: v for c, v in tr.display.items()} == {
        r * 9 + c: final.to_grid()[r][c] for r in range(9) for c in range(9)
    }, "trace does not end on the solved grid"
    return tr, True


def encode(events) -> str:
    """cell | value << 7 | kind << 11, little-endian uint16, base64."""
    raw = b"".join(struct.pack("<H", c | v << 7 | k << 11) for c, v, k in events)
    return base64.b64encode(raw).decode()


def final_grid(grid, tr):
    out = [row[:] for row in grid]
    for cell, v in tr.display.items():
        out[cell // 9][cell % 9] = v
    return out
