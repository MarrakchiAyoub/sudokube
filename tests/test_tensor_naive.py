import numpy as np
import pytest

from sudokube.geometry import get_geometry
from sudokube.models import SolveStats
from sudokube.solvers.base import validate_solution
from sudokube.solvers.search import new_tensor_stats
from sudokube.solvers.tensor_naive import NaiveState, TensorNaive
from helpers import FIXTURE_PUZZLE, FIXTURE_SOLUTION, HARD_PUZZLE


def make_state(edit):
    """4x4 board (2x2 boxes), all candidates present, then ``edit(C)`` adjusts them."""
    g = get_geometry(2, 2)
    st = NaiveState(g, new_tensor_stats())
    edit(st.C)
    st.total = int(st.C.sum())
    return st


def removed(before, after):
    diff = np.argwhere(before & ~after)
    return {tuple(int(x) for x in d) for d in diff}


def test_fixture_solved_by_propagation():
    res = TensorNaive().solve(FIXTURE_PUZZLE, 3, 3)
    assert res.solved and res.error is None
    assert res.grid == FIXTURE_SOLUTION
    assert validate_solution(res.grid, 3, 3, FIXTURE_PUZZLE)
    assert res.stats.guesses == 0 and res.stats.solved_by_propagation is True
    assert res.stats.givens == 30 and res.stats.initial_candidates == 729
    assert res.stats.nodes is None and res.stats.link_updates is None


def test_passes_bounded():
    res = TensorNaive().solve(FIXTURE_PUZZLE, 3, 3)
    assert 1 <= res.stats.passes <= 9**3 - 9**2


def test_rule_r1_only():
    def edit(C):
        C[0, 1, 0] = C[1, 0, 0] = C[1, 1, 0] = False  # in box 0, value 0 only fits (0,0)

    st = make_state(edit)
    assert not st._r2() and not st._r3()  # nothing else fires
    before = st.C.copy()
    assert st._r1()
    assert removed(before, st.C) == {
        (0, 0, 1), (0, 0, 2), (0, 0, 3), (0, 2, 0), (0, 3, 0), (2, 0, 0), (3, 0, 0),
    }
    assert st.stats.r1_placements == 1 and st.stats.r2_placements == 0
    assert st.stats.r3_applications == 0


def test_rule_r2_only():
    def edit(C):
        C[0, 0, :] = False
        C[0, 0, 2] = True  # (0,0) is a naked single: value 2

    st = make_state(edit)
    assert not st._r1() and not st._r3()
    before = st.C.copy()
    assert st._r2()
    peers = [(0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0), (1, 1)]
    assert removed(before, st.C) == {(r, c, 2) for r, c in peers}
    assert st.stats.r2_placements == 1 and st.stats.r1_placements == 0


def test_rule_r3_row_only():
    def edit(C):
        C[1, 0, 0] = C[1, 1, 0] = False  # in box 0, value 0 only in row 0

    st = make_state(edit)
    assert not st._r1() and not st._r2()
    before = st.C.copy()
    assert st._r3()
    assert removed(before, st.C) == {(0, 2, 0), (0, 3, 0)}
    assert st.stats.r3_applications == 1 and st.stats.r3_eliminations == 2


def test_rule_r3_column_only():
    def edit(C):
        C[0, 1, 0] = C[1, 1, 0] = False  # in box 0, value 0 only in column 0

    st = make_state(edit)
    assert not st._r1() and not st._r2()
    before = st.C.copy()
    assert st._r3()
    assert removed(before, st.C) == {(2, 0, 0), (3, 0, 0)}
    assert st.stats.r3_applications == 1 and st.stats.r3_eliminations == 2


def test_contradiction_equal_givens_in_row():
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = grid[0][5] = 4
    res = TensorNaive().solve(grid, 3, 3)
    assert res.solved is False and res.grid is None
    assert res.error and "contradiction" in res.error


def test_contradiction_cell_without_candidates():
    grid = [[0] * 9 for _ in range(9)]
    grid[0][:8] = [1, 2, 3, 4, 5, 6, 7, 8]
    grid[1][8] = 9  # (0, 8) can hold nothing
    res = TensorNaive().solve(grid, 3, 3)
    assert res.solved is False and res.error and "contradiction" in res.error


def test_invalid_grid_reported():
    res = TensorNaive().solve([[0, 1], [1, 0]], 3, 3)
    assert not res.solved and res.error and "invalid grid" in res.error
    res = TensorNaive().solve([[10] + [0] * 8] + [[0] * 9] * 8, 3, 3)
    assert not res.solved and res.error


def test_fallback_solves_hard_puzzle():
    res = TensorNaive().solve(HARD_PUZZLE, 3, 3)
    assert res.solved
    assert validate_solution(res.grid, 3, 3, HARD_PUZZLE)
    assert res.stats.guesses > 0 and res.stats.solved_by_propagation is False
    assert res.stats.max_depth >= 1
    assert res.stats.candidates_after_first_fixpoint > 81


def test_non_square_boxes():
    grid = [[0] * 6 for _ in range(6)]
    res = TensorNaive().solve(grid, 3, 2)
    assert res.solved and validate_solution(res.grid, 3, 2)
    res = TensorNaive().solve(grid, 2, 3)
    assert res.solved and validate_solution(res.grid, 2, 3)
