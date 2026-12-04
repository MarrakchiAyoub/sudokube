"""Solver protocol and solution validation."""

from __future__ import annotations

from typing import Protocol, Sequence

from ..geometry import get_geometry
from ..models import SolveResult

SOLVER_VERSION = "0.1.0"


class Solver(Protocol):
    name: str
    version: str

    def solve(self, grid: Sequence[Sequence[int]], box_w: int, box_h: int) -> SolveResult:
        """Solve ``grid`` (0 = empty, 1..N digits). Pure: no I/O, no timing by the caller's side."""
        ...


def validate_solution(
    grid: Sequence[Sequence[int]],
    box_w: int,
    box_h: int,
    puzzle: Sequence[Sequence[int]] | None = None,
) -> bool:
    """True iff every row, column and box holds 1..N exactly once and the givens are untouched."""
    g = get_geometry(box_w, box_h)
    n = g.n
    if len(grid) != n or any(len(row) != n for row in grid):
        return False
    flat = [v for row in grid for v in row]
    full = set(range(1, n + 1))
    for unit in g.units:
        if {flat[c] for c in unit} != full:
            return False
    if puzzle is not None:
        if len(puzzle) != n or any(len(row) != n for row in puzzle):
            return False
        for r in range(n):
            for c in range(n):
                if puzzle[r][c] and puzzle[r][c] != grid[r][c]:
                    return False
    return True


def grid_to_internal(grid: Sequence[Sequence[int]], n: int) -> list[int]:
    """Flatten a 1-based grid (0 empty) to flat 0-based values (-1 empty). Raises ValueError."""
    if len(grid) != n or any(len(row) != n for row in grid):
        raise ValueError(f"grid is not {n}x{n}")
    out = []
    for row in grid:
        for v in row:
            if not isinstance(v, int) or isinstance(v, bool) or v < 0 or v > n:
                raise ValueError(f"cell value {v!r} outside 0..{n}")
            out.append(v - 1)
    return out
