"""Knuth's Algorithm X with dancing links on the Sudoku exact-cover matrix.

Rows: one per (cell, value) placement, N^3 in all. Columns: 4N^2 constraints
(cell filled, row-value, column-value, box-value), exactly four ones per row.
The search picks the column with the fewest rows and returns the first solution.
This is the external baseline: it has no R3 and no candidate tensor.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from ..geometry import get_geometry
from ..models import SolveResult, SolveStats
from .base import SOLVER_VERSION, grid_to_internal


@lru_cache(maxsize=None)
def _template(box_w: int, box_h: int):
    g = get_geometry(box_w, box_h)
    n = g.n
    m = 4 * n * n
    root = m
    size = m + 1 + 4 * n**3
    L = [0] * size
    R = [0] * size
    U = [0] * size
    D = [0] * size
    C = [0] * size
    row = [0] * size
    # column headers form a circular list with the root
    for j in range(m + 1):
        L[j] = j - 1 if j else m
        R[j] = j + 1 if j < m else 0
        U[j] = D[j] = j
        C[j] = j
    count = [0] * m
    first_node = [0] * (n**3)
    nid = m + 1
    for cell in range(n * n):
        r, c = divmod(cell, n)
        b = g.box_of[cell]
        for v in range(n):
            p = cell * n + v
            cols = (cell, n * n + r * n + v, 2 * n * n + c * n + v, 3 * n * n + b * n + v)
            first_node[p] = nid
            for k, col in enumerate(cols):
                x = nid + k
                C[x] = col
                row[x] = p
                L[x] = nid + (k - 1) % 4
                R[x] = nid + (k + 1) % 4
                up = U[col]  # append at the bottom of the column
                U[x] = up
                D[x] = col
                D[up] = x
                U[col] = x
                count[col] += 1
            nid += 4
    return L, R, U, D, C, row, count, first_node


class _Matrix:
    def __init__(self, box_w: int, box_h: int) -> None:
        L, R, U, D, C, row, count, first = _template(box_w, box_h)
        self.L, self.R, self.U, self.D = L[:], R[:], U[:], D[:]
        self.C, self.row = C, row
        self.S = count[:]
        self.root = len(count)
        self.first = first
        self.covered = bytearray(len(count))
        self.nodes = 0
        self.links = 0
        self.solution: list[int] = []

    def cover(self, c: int) -> None:
        L, R, U, D, Cn, S = self.L, self.R, self.U, self.D, self.C, self.S
        self.covered[c] = 1
        R[L[c]] = R[c]
        L[R[c]] = L[c]
        links = 1
        i = D[c]
        while i != c:
            j = R[i]
            while j != i:
                D[U[j]] = D[j]
                U[D[j]] = U[j]
                S[Cn[j]] -= 1
                links += 1
                j = R[j]
            i = D[i]
        self.links += links

    def uncover(self, c: int) -> None:
        L, R, U, D, Cn, S = self.L, self.R, self.U, self.D, self.C, self.S
        links = 1
        i = U[c]
        while i != c:
            j = L[i]
            while j != i:
                S[Cn[j]] += 1
                D[U[j]] = j
                U[D[j]] = j
                links += 1
                j = L[j]
            i = U[i]
        R[L[c]] = c
        L[R[c]] = c
        self.covered[c] = 0
        self.links += links

    def select_given(self, p: int) -> bool:
        node = self.first[p]
        cols = [self.C[node + k] for k in range(4)]
        if any(self.covered[c] for c in cols):
            return False  # conflicts with an earlier given
        for c in cols:
            self.cover(c)
        self.solution.append(p)
        return True

    def search(self) -> bool:
        self.nodes += 1
        R, S, D, L, Cn = self.R, self.S, self.D, self.L, self.C
        root = self.root
        c = R[root]
        if c == root:
            return True
        best = c
        best_size = S[c]
        while c != root:
            if S[c] < best_size:
                best, best_size = c, S[c]
                if best_size <= 1:
                    break
            c = R[c]
        c = best
        self.cover(c)
        r = D[c]
        while r != c:
            self.solution.append(self.row[r])
            j = R[r]
            while j != r:
                self.cover(Cn[j])
                j = R[j]
            if self.search():
                return True
            j = L[r]
            while j != r:
                self.uncover(Cn[j])
                j = L[j]
            self.solution.pop()
            r = D[r]
        self.uncover(c)
        return False


class DLX:
    name = "dlx"
    version = SOLVER_VERSION

    def solve(self, grid: Sequence[Sequence[int]], box_w: int, box_h: int) -> SolveResult:
        stats = SolveStats()
        n = box_w * box_h
        try:
            flat = grid_to_internal(grid, n)
        except ValueError as exc:
            return SolveResult(None, False, stats, error=f"invalid grid: {exc}")
        stats.givens = sum(1 for v in flat if v >= 0)
        mat = _Matrix(box_w, box_h)
        ok = all(mat.select_given(cell * n + v) for cell, v in enumerate(flat) if v >= 0)
        found = ok and mat.search()
        stats.nodes = mat.nodes
        stats.link_updates = mat.links
        if not found:
            return SolveResult(None, False, stats, error="no solution")
        out = [[0] * n for _ in range(n)]
        for p in mat.solution:
            cell, v = divmod(p, n)
            out[cell // n][cell % n] = v + 1
        return SolveResult(out, True, stats)
