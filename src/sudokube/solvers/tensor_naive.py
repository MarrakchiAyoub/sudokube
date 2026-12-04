"""Pass-based candidate-tensor solver on a numpy boolean array.

``C[r, c, v]`` is True while value ``v`` (0-based) is still possible at ``(r, c)``.
Rules R1 (hidden single), R2 (naked single) and R3 (pointing) run in that order in
every pass, each placement applied immediately, until a pass changes nothing.
Support counts are recomputed at every check, so a pass costs Theta(N^3).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

from ..geometry import Geometry, get_geometry
from ..models import SolveResult, SolveStats
from .advanced import advanced_pass
from .base import SOLVER_VERSION, grid_to_internal
from .search import new_tensor_stats, run_tensor_solver


@lru_cache(maxsize=None)
def _tables(box_w: int, box_h: int):
    g = get_geometry(box_w, box_h)
    peer_idx = [np.array(p, dtype=np.intp) for p in g.peers]
    unit_idx = [np.array(u, dtype=np.intp) for u in g.units]
    return peer_idx, unit_idx


class NaiveState:
    def __init__(
        self, geom: Geometry, stats: SolveStats, C: np.ndarray | None = None, advanced: bool = False
    ) -> None:
        self.advanced = advanced
        self.pow2 = 1 << np.arange(geom.n, dtype=np.int64)
        self.g = geom
        self.n = geom.n
        self.stats = stats
        n = self.n
        self.C = np.ones((n, n, n), dtype=bool) if C is None else C
        self.C2 = self.C.reshape(n * n, n)  # view: cell-major
        self.total = int(self.C.sum())
        self.contra = False
        self.peer_idx, self.unit_idx = _tables(geom.box_w, geom.box_h)

    # -- state protocol -------------------------------------------------
    def copy(self) -> "NaiveState":
        new = NaiveState.__new__(NaiveState)
        new.g, new.n, new.stats = self.g, self.n, self.stats
        new.advanced, new.pow2 = self.advanced, self.pow2
        new.C = self.C.copy()
        new.C2 = new.C.reshape(self.n * self.n, self.n)
        new.total = self.total
        new.contra = self.contra
        new.peer_idx, new.unit_idx = self.peer_idx, self.unit_idx
        return new

    def load_givens(self, flat: Sequence[int]) -> None:
        for cell, v in enumerate(flat):
            if v >= 0:
                self.place(cell, v)

    def candidate_count(self) -> int:
        return self.total

    def is_solved(self) -> bool:
        return bool((self.C2.sum(axis=1) == 1).all())

    def pick_cell(self) -> tuple[int, list[int]]:
        counts = self.C2.sum(axis=1)
        masked = np.where(counts > 1, counts, self.n + 1)
        cell = int(masked.argmin())  # first minimum = lowest row, then column
        return cell, [int(v) for v in np.flatnonzero(self.C2[cell])]

    def to_grid(self) -> list[list[int]]:
        return (self.C.argmax(axis=2) + 1).tolist()

    def snapshot(self) -> list[int]:
        """Candidate bitmask of every cell (bit v = value v)."""
        return (self.C2.astype(np.int64) @ self.pow2).tolist()

    def eliminate(self, cell: int, v: int) -> bool:
        if not self.C2[cell, v]:
            return False
        self.C2[cell, v] = False
        self.total -= 1
        self.stats.candidates_eliminated += 1
        return True

    # -- operator -------------------------------------------------------
    def place(self, cell: int, v: int) -> int:
        """Apply place(r, c, v). Returns the number of candidates removed."""
        C2 = self.C2
        if not C2[cell, v]:
            self.contra = True
            return 0
        removed = int(C2[cell].sum()) - 1
        C2[cell, :] = False
        C2[cell, v] = True
        pi = self.peer_idx[cell]
        removed += int(C2[pi, v].sum())
        C2[pi, v] = False
        self.total -= removed
        self.stats.candidates_eliminated += removed
        return removed

    # -- rules ----------------------------------------------------------
    def _r1(self) -> bool:
        changed = False
        n = self.n
        C2 = self.C2
        for cells in self.unit_idx:
            for v in range(n):
                col = C2[cells, v]
                if col.sum() == 1:
                    cell = int(cells[col.argmax()])
                    if self.place(cell, v):
                        self.stats.r1_placements += 1
                        changed = True
        return changed

    def _r2(self) -> bool:
        changed = False
        C2 = self.C2
        for cell in range(self.n * self.n):
            row = C2[cell]
            if row.sum() == 1:
                if self.place(cell, int(row.argmax())):
                    self.stats.r2_placements += 1
                    changed = True
        return changed

    def _r3(self) -> bool:
        changed = False
        g = self.g
        bw, bh = g.box_w, g.box_h
        C = self.C
        for b in range(self.n):
            r0, c0 = g.box_origin[b]
            for v in range(self.n):
                sub = C[r0 : r0 + bh, c0 : c0 + bw, v]
                cnt = int(sub.sum())
                if cnt < 2:
                    continue
                removed = 0
                rows_used = np.flatnonzero(sub.any(axis=1))
                cols_used = np.flatnonzero(sub.any(axis=0))
                if len(rows_used) == 1:
                    r = r0 + int(rows_used[0])
                    removed = int(C[r, :, v].sum()) - cnt
                    if removed:
                        C[r, :c0, v] = False
                        C[r, c0 + bw :, v] = False
                elif len(cols_used) == 1:
                    c = c0 + int(cols_used[0])
                    removed = int(C[:, c, v].sum()) - cnt
                    if removed:
                        C[:r0, c, v] = False
                        C[r0 + bh :, c, v] = False
                if removed:
                    self.total -= removed
                    self.stats.candidates_eliminated += removed
                    self.stats.r3_applications += 1
                    self.stats.r3_eliminations += removed
                    changed = True
        return changed

    # -- fixed point ----------------------------------------------------
    def contradictory(self) -> bool:
        if self.contra:
            return True
        C, n, g = self.C, self.n, self.g
        if not self.C2.any(axis=1).all():
            return True  # a cell with zero candidates
        if not C.any(axis=1).all() or not C.any(axis=0).all():
            return True  # a (row, v) or (col, v) with zero support
        boxes = C.reshape(n // g.box_h, g.box_h, n // g.box_w, g.box_w, n).any(axis=(1, 3))
        return not boxes.all()

    def propagate(self) -> bool:
        while True:
            if not self._basic():
                return False
            if not self.advanced or advanced_pass(self) == 0:
                return True

    def _basic(self) -> bool:
        """R1-R3 to their fixed point. False on contradiction."""
        if self.contra:
            return False
        while True:
            self.stats.passes += 1
            c1 = self._r1()
            c2 = self._r2()
            c3 = self._r3()
            if self.contradictory():
                return False
            if not (c1 or c2 or c3):
                return True


class TensorNaive:
    name = "tensor_naive"
    version = SOLVER_VERSION

    def solve(self, grid: Sequence[Sequence[int]], box_w: int, box_h: int) -> SolveResult:
        return run_tensor_solver(NaiveState, grid, box_w, box_h)


class TensorNaiveAdv:
    """``tensor_naive`` plus the optional rules R4-R6 (naked/hidden subsets, X-wing)."""

    name = "tensor_naive_adv"
    version = SOLVER_VERSION

    def solve(self, grid: Sequence[Sequence[int]], box_w: int, box_h: int) -> SolveResult:
        return run_tensor_solver(NaiveState, grid, box_w, box_h, advanced=True)


def first_fixpoint_tensor(grid: Sequence[Sequence[int]], box_w: int, box_h: int, advanced: bool = False):
    """Return ``(ok, C)``: the candidate tensor at the first fixed point (for tests)."""
    geom = get_geometry(box_w, box_h)
    state = NaiveState(geom, new_tensor_stats(advanced), advanced=advanced)
    state.load_givens(grid_to_internal(grid, geom.n))
    ok = state.propagate()
    return ok, state.C.copy()
