"""Helpers shared by the live scripts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from sudokube.solvers.base import grid_to_internal  # noqa: E402
from sudokube.solvers.dlx import _Matrix  # noqa: E402


def count_solutions(grid, box_w, box_h, limit=2) -> int:
    """Number of solutions of ``grid`` (stops counting at ``limit``), via dancing links."""
    n = box_w * box_h
    mat = _Matrix(box_w, box_h)
    flat = grid_to_internal(grid, n)
    for cell, v in enumerate(flat):
        if v >= 0 and not mat.select_given(cell * n + v):
            return 0
    found = 0

    def rec() -> None:
        nonlocal found
        if found >= limit:
            return
        root = mat.root
        c = mat.R[root]
        if c == root:
            found += 1
            return
        best, size = c, mat.S[c]
        while c != root:
            if mat.S[c] < size:
                best, size = c, mat.S[c]
            c = mat.R[c]
        c = best
        mat.cover(c)
        r = mat.D[c]
        while r != c:
            j = mat.R[r]
            while j != r:
                mat.cover(mat.C[j])
                j = mat.R[j]
            rec()
            j = mat.L[r]
            while j != r:
                mat.uncover(mat.C[j])
                j = mat.L[j]
            r = mat.D[r]
        mat.uncover(c)

    rec()
    return found
