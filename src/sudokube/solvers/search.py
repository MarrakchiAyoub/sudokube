"""Shared driver and backtracking fallback for the two tensor solvers.

A *state* is a candidate-tensor representation (numpy or bitmask) that exposes:

``copy()``, ``load_givens(flat)``, ``propagate() -> bool`` (False on contradiction),
``is_solved()``, ``candidate_count()``, ``pick_cell() -> (cell, candidates)``,
``place(cell, v)``, ``to_grid()``.

All states of one solve share one :class:`SolveStats` object, so counters accumulate
across the fallback search.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

from ..geometry import get_geometry
from ..models import SolveResult, SolveStats
from .base import grid_to_internal


def new_tensor_stats(advanced: bool = False) -> SolveStats:
    return SolveStats(
        advanced_eliminations=0 if advanced else None,
        passes=0,
        r1_placements=0,
        r2_placements=0,
        r3_applications=0,
        r3_eliminations=0,
        candidates_eliminated=0,
        guesses=0,
        backtracks=0,
        max_depth=0,
    )


def search(root: Any, stats: SolveStats) -> Any | None:
    """Depth-first search from a propagated, unsolved, consistent ``root``.

    Pick the unsolved cell with the fewest candidates (ties: lowest row, then column),
    copy the state, place the smallest candidate and propagate. A contradiction
    discards the copy and tries the next candidate; running out of candidates
    backtracks one level. ``guesses`` counts placements tried, ``backtracks`` counts
    guesses undone after a contradiction, ``max_depth`` is the deepest nesting of guesses.
    """
    stack: list[list[Any]] = []
    state = root
    while True:
        if state.is_solved():
            return state
        cell, cands = state.pick_cell()
        stack.append([state, cell, cands, 0])
        descended = False
        while stack:
            frame = stack[-1]
            parent, cell, cands, i = frame
            if i >= len(cands):
                stack.pop()
                continue
            frame[3] = i + 1
            child = parent.copy()
            child.place(cell, cands[i])
            stats.guesses += 1
            if len(stack) > stats.max_depth:
                stats.max_depth = len(stack)
            if child.propagate():
                state = child
                descended = True
                break
            stats.backtracks += 1
        if not descended:
            return None


def run_tensor_solver(
    state_cls: Callable[..., Any],
    grid: Sequence[Sequence[int]],
    box_w: int,
    box_h: int,
    advanced: bool = False,
) -> SolveResult:
    """Common solve flow: load givens, propagate to the first fixed point, then search."""
    t0 = time.perf_counter_ns()
    stats = new_tensor_stats(advanced)
    n = box_w * box_h
    try:
        flat = grid_to_internal(grid, n)
    except ValueError as exc:
        return SolveResult(None, False, stats, error=f"invalid grid: {exc}")
    geom = get_geometry(box_w, box_h)
    stats.givens = sum(1 for v in flat if v >= 0)
    stats.initial_candidates = n**3
    state = state_cls(geom, stats, advanced=advanced)
    state.load_givens(flat)
    ok = state.propagate()
    stats.first_fixpoint_ns = time.perf_counter_ns() - t0
    stats.candidates_after_first_fixpoint = state.candidate_count()
    if not ok:
        stats.solved_by_propagation = False
        return SolveResult(None, False, stats, error="contradiction: puzzle has no solution")
    if state.is_solved():
        stats.solved_by_propagation = True
        return SolveResult(state.to_grid(), True, stats)
    stats.solved_by_propagation = False
    found = search(state, stats)
    if found is None:
        return SolveResult(None, False, stats, error="search exhausted: puzzle has no solution")
    return SolveResult(found.to_grid(), True, stats)
