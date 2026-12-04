"""Data models shared by solvers, API client and benchmark recorder."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields

Grid = list[list[int]]


@dataclass
class SolveStats:
    """Counters for one solve. Fields that do not apply to a solver stay ``None``."""

    passes: int | None = None
    r1_placements: int | None = None
    r2_placements: int | None = None
    r3_applications: int | None = None
    r3_eliminations: int | None = None
    candidates_eliminated: int | None = None
    givens: int | None = None
    initial_candidates: int | None = None
    candidates_after_first_fixpoint: int | None = None
    first_fixpoint_ns: int | None = None
    guesses: int | None = None
    backtracks: int | None = None
    max_depth: int | None = None
    solved_by_propagation: bool | None = None
    advanced_eliminations: int | None = None  # R4-R6; None unless the advanced rules are on
    # dlx only
    nodes: int | None = None
    link_updates: int | None = None

    def to_dict(self) -> dict[str, int | bool | None]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass
class SolveResult:
    grid: Grid | None
    solved: bool
    stats: SolveStats
    elapsed_ns: int = 0
    error: str | None = None


def canonical_json(grid: Grid) -> str:
    return json.dumps(grid, separators=(",", ":"))


def puzzle_id(grid: Grid) -> str:
    """First 10 hex chars of the SHA-1 of the puzzle's canonical JSON."""
    return hashlib.sha1(canonical_json(grid).encode()).hexdigest()[:10]


@dataclass
class Puzzle:
    """A puzzle. ``grid`` uses 0 for empty cells and 1..N for digits."""

    grid: Grid
    box_w: int
    box_h: int
    difficulty: str | None = None
    seed: int | None = None
    fetch_ms: float | None = None
    source: str = "api-ninjas"
    api_solution: Grid | None = None
    id: str = field(default="")

    def __post_init__(self) -> None:
        if not self.id:
            self.id = puzzle_id(self.grid)

    @property
    def size(self) -> int:
        return self.box_w * self.box_h

    @property
    def givens(self) -> int:
        return sum(1 for row in self.grid for v in row if v)
