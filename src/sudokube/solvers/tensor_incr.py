"""Incremental candidate-tensor solver: bitmasks, support counters and a work queue.

Same rules and fixed point as :mod:`tensor_naive`, but each candidate is removed at
most once and only the affected checks are re-run:

* ``cand[cell]``: bitmask of the values still possible at a cell (bit v = value v);
* ``cell_cnt[cell]`` and ``ucnt[u * n + v]``: the 4N^2 counters (N^2 cell counts plus
  3N^2 unit-value support counts, units are rows, columns, boxes);
* a FIFO work queue holding naked-single, hidden-single and R3 (box, value) checks.

An event is pushed when its counter drops to 1 (R1/R2) or when the support of a
(box, value) pair changes (R3). Total propagation cost is O(N^3).
"""

from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np

from ..geometry import Geometry, get_geometry
from ..models import SolveResult, SolveStats
from .base import SOLVER_VERSION, grid_to_internal
from .search import new_tensor_stats, run_tensor_solver

_CELL, _UNIT, _BOX = 0, 1, 2


class IncrState:
    def __init__(self, geom: Geometry, stats: SolveStats) -> None:
        n = geom.n
        self.g = geom
        self.n = n
        self.stats = stats
        self.cand = [(1 << n) - 1] * (n * n)
        self.cell_cnt = [n] * (n * n)
        self.ucnt = [n] * (3 * n * n)
        self.pending = bytearray(n * n)  # (box, value) R3 check already queued
        self.queue: deque[tuple[int, int, int]] = deque()
        self.total = n**3
        self.unsolved = n * n if n > 1 else 0
        self.contra = False

    # -- state protocol -------------------------------------------------
    def copy(self) -> "IncrState":
        new = IncrState.__new__(IncrState)
        new.g, new.n, new.stats = self.g, self.n, self.stats
        new.cand = self.cand[:]
        new.cell_cnt = self.cell_cnt[:]
        new.ucnt = self.ucnt[:]
        new.pending = bytearray(self.pending)
        new.queue = deque(self.queue)
        new.total = self.total
        new.unsolved = self.unsolved
        new.contra = self.contra
        return new

    def load_givens(self, flat: Sequence[int]) -> None:
        for cell, v in enumerate(flat):
            if v >= 0:
                self.place(cell, v)

    def candidate_count(self) -> int:
        return self.total

    def is_solved(self) -> bool:
        return self.unsolved == 0 and not self.contra

    def pick_cell(self) -> tuple[int, list[int]]:
        best, best_cnt = -1, self.n + 1
        for cell, k in enumerate(self.cell_cnt):
            if 1 < k < best_cnt:
                best, best_cnt = cell, k
        return best, _bits(self.cand[best])

    def to_grid(self) -> list[list[int]]:
        n = self.n
        flat = [c.bit_length() for c in self.cand]  # single candidate v -> v + 1
        return [flat[r * n : (r + 1) * n] for r in range(n)]

    # -- operators ------------------------------------------------------
    def eliminate(self, cell: int, v: int) -> bool:
        bit = 1 << v
        cand = self.cand[cell]
        if not cand & bit:
            return False
        self.cand[cell] = cand ^ bit
        k = self.cell_cnt[cell] - 1
        self.cell_cnt[cell] = k
        if k == 1:
            self.unsolved -= 1
            self.queue.append((_CELL, cell, 0))
        elif k == 0:
            self.contra = True
        n = self.n
        ucnt = self.ucnt
        for u in self.g.cell_units[cell]:
            idx = u * n + v
            k = ucnt[idx] - 1
            ucnt[idx] = k
            if k == 1:
                self.queue.append((_UNIT, u, v))
            elif k == 0:
                self.contra = True
        key = (u - 2 * n) * n + v  # u is the box unit here
        if not self.pending[key]:
            self.pending[key] = 1
            self.queue.append((_BOX, u - 2 * n, v))
        self.total -= 1
        self.stats.candidates_eliminated += 1
        return True

    def place(self, cell: int, v: int) -> bool:
        """Apply place(r, c, v). Returns True if it removed any candidate."""
        cand = self.cand[cell]
        if not (cand >> v) & 1:
            self.contra = True
            return False
        changed = False
        others = cand & ~(1 << v)
        while others:
            low = others & -others
            others ^= low
            self.eliminate(cell, low.bit_length() - 1)
            changed = True
        cands = self.cand
        for p in self.g.peers[cell]:
            if (cands[p] >> v) & 1:
                self.eliminate(p, v)
                changed = True
        return changed

    def _pointing(self, b: int, v: int) -> None:
        """R3 for one (box, value) pair."""
        g, n = self.g, self.n
        r0, c0 = g.box_origin[b]
        cands = self.cand
        rows = cols = cnt = 0
        for r in range(r0, r0 + g.box_h):
            base = r * n
            for c in range(c0, c0 + g.box_w):
                if (cands[base + c] >> v) & 1:
                    rows |= 1 << r
                    cols |= 1 << c
                    cnt += 1
        if cnt < 2:
            return
        removed = 0
        if rows & (rows - 1) == 0:  # one row
            r = rows.bit_length() - 1
            for c in range(n):
                if not c0 <= c < c0 + g.box_w and self.eliminate(r * n + c, v):
                    removed += 1
        elif cols & (cols - 1) == 0:  # one column
            c = cols.bit_length() - 1
            for r in range(n):
                if not r0 <= r < r0 + g.box_h and self.eliminate(r * n + c, v):
                    removed += 1
        if removed:
            self.stats.r3_applications += 1
            self.stats.r3_eliminations += removed

    # -- fixed point ----------------------------------------------------
    def propagate(self) -> bool:
        n = self.n
        queue, stats = self.queue, self.stats
        while queue and not self.contra:
            stats.passes += 1  # one pass = one wave of the work queue
            for _ in range(len(queue)):
                kind, a, b = queue.popleft()
                if kind == _CELL:
                    if self.cell_cnt[a] == 1 and self.place(a, self.cand[a].bit_length() - 1):
                        stats.r2_placements += 1
                elif kind == _UNIT:
                    if self.ucnt[a * n + b] == 1:
                        bit = 1 << b
                        cell = next(c for c in self.g.units[a] if self.cand[c] & bit)
                        if self.place(cell, b):
                            stats.r1_placements += 1
                else:
                    self.pending[a * n + b] = 0
                    self._pointing(a, b)
                if self.contra:
                    break
        if self.contra:
            queue.clear()
            return False
        return True


def _bits(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


class TensorIncr:
    name = "tensor_incr"
    version = SOLVER_VERSION

    def solve(self, grid: Sequence[Sequence[int]], box_w: int, box_h: int) -> SolveResult:
        return run_tensor_solver(IncrState, grid, box_w, box_h)


def first_fixpoint_tensor(grid: Sequence[Sequence[int]], box_w: int, box_h: int):
    """Return ``(ok, C)``: the candidate tensor at the first fixed point (for tests)."""
    geom = get_geometry(box_w, box_h)
    n = geom.n
    state = IncrState(geom, new_tensor_stats())
    state.load_givens(grid_to_internal(grid, n))
    ok = state.propagate()
    C = np.zeros((n, n, n), dtype=bool)
    for cell, mask in enumerate(state.cand):
        for v in _bits(mask):
            C[cell // n, cell % n, v] = True
    return ok, C
