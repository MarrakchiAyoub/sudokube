"""Optional rules R4 (naked subsets), R5 (hidden subsets) and R6 (X-wing)."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from sudokube.api_client import puzzle_from_dict
from sudokube.geometry import get_geometry
from sudokube.solvers import advanced, tensor_incr, tensor_naive
from sudokube.solvers.base import validate_solution
from sudokube.solvers.dlx import DLX
from sudokube.solvers.search import new_tensor_stats
from sudokube.solvers.tensor_incr import TensorIncr, TensorIncrAdv
from sudokube.solvers.tensor_naive import NaiveState, TensorNaive, TensorNaiveAdv
from helpers import FIXTURE_PUZZLE, FIXTURE_SOLUTION, HARD_PUZZLE, random_puzzle


def state(edit=None):
    st = NaiveState(get_geometry(3, 3), new_tensor_stats(True), advanced=True)
    if edit:
        edit(st.C)
    st.total = int(st.C.sum())
    return st


def set_cell(C, r, c, values):
    C[r, c, :] = False
    for v in values:
        C[r, c, v] = True


def removed_by(rule, st):
    before = st.C.copy()
    n = rule(st)
    gone = {tuple(int(x) for x in d) for d in np.argwhere(before & ~st.C)}
    assert n == len(gone)
    return gone


def row_others(r, skip_cols, values):
    return {(r, c, v) for c in range(9) if c not in skip_cols for v in values}


def test_naked_pair():
    def edit(C):
        set_cell(C, 0, 0, [0, 1])
        set_cell(C, 0, 4, [0, 1])

    gone = removed_by(lambda s: advanced.naked_subsets(s, (2,)), state(edit))
    assert gone == row_others(0, {0, 4}, [0, 1])


def test_naked_triple():
    def edit(C):
        set_cell(C, 0, 0, [0, 1])
        set_cell(C, 0, 4, [1, 2])
        set_cell(C, 0, 8, [0, 2])

    gone = removed_by(lambda s: advanced.naked_subsets(s, (3,)), state(edit))
    assert gone == row_others(0, {0, 4, 8}, [0, 1, 2])


def test_naked_quad():
    def edit(C):
        set_cell(C, 0, 0, [0, 1])
        set_cell(C, 0, 4, [1, 2])
        set_cell(C, 0, 7, [2, 3])
        set_cell(C, 0, 8, [3, 0])

    gone = removed_by(lambda s: advanced.naked_subsets(s, (4,)), state(edit))
    assert gone == row_others(0, {0, 4, 7, 8}, [0, 1, 2, 3])


def hide(C, row, cols, values):
    """Values only fit in ``cols`` of ``row``."""
    for c in range(9):
        if c not in cols:
            for v in values:
                C[row, c, v] = False


@pytest.mark.parametrize("cols,values", [((0, 4), (0, 1)), ((0, 4, 8), (0, 1, 2)), ((0, 3, 6, 8), (0, 1, 2, 3))])
def test_hidden_subsets(cols, values):
    k = len(cols)
    st = state(lambda C: hide(C, 0, cols, values))
    gone = removed_by(lambda s: advanced.hidden_subsets(s, (k,)), st)
    expected = {(0, c, v) for c in cols for v in range(9) if v not in values}
    assert gone == expected


@pytest.mark.parametrize("by_rows", [True, False])
def test_x_wing(by_rows):
    def edit(C):
        for line in (1, 5):
            for other in range(9):
                if other not in (2, 6):
                    if by_rows:
                        C[line, other, 0] = False
                    else:
                        C[other, line, 0] = False

    gone = removed_by(advanced.x_wing, state(edit))
    if by_rows:
        expected = {(r, c, 0) for r in range(9) if r not in (1, 5) for c in (2, 6)}
    else:
        expected = {(r, c, 0) for c in range(9) if c not in (1, 5) for r in (2, 6)}
    assert gone == expected


def test_rules_do_nothing_on_a_fresh_board():
    st = state()
    assert advanced.advanced_pass(st) == 0 and st.stats.advanced_eliminations == 0


def cases(count=40, seed=11):
    rng = random.Random(seed)
    shapes = [(3, 3), (3, 3), (3, 3), (3, 2), (2, 3), (4, 3), (2, 2)]
    for i in range(count):
        bw, bh = shapes[i % len(shapes)]
        puzzle, sol = random_puzzle(bw, bh, rng, rng.choice([0.2, 0.25, 0.3, 0.4]))
        yield bw, bh, puzzle, sol


def test_fixpoint_equivalence_naive_vs_incr_and_soundness():
    sharper = 0
    for bw, bh, puzzle, sol in cases():
        ok_a, Ca = tensor_naive.first_fixpoint_tensor(puzzle, bw, bh, advanced=True)
        ok_b, Cb = tensor_incr.first_fixpoint_tensor(puzzle, bw, bh, advanced=True)
        assert ok_a and ok_b
        assert np.array_equal(Ca, Cb)
        n = bw * bh
        for r in range(n):  # sound: the solution the puzzle was cut from always survives
            for c in range(n):
                assert Ca[r, c, sol[r][c] - 1]
        _, base = tensor_incr.first_fixpoint_tensor(puzzle, bw, bh)
        assert (Ca <= base).all()  # never weaker than R1-R3
        sharper += int(Ca.sum() < base.sum())
    assert sharper >= 3


def test_advanced_solvers_solve_and_guess_no_more():
    for bw, bh, puzzle, _ in cases(25, seed=3):
        base = TensorIncr().solve(puzzle, bw, bh)
        for cls in (TensorIncrAdv, TensorNaiveAdv):
            res = cls().solve(puzzle, bw, bh)
            assert res.solved and validate_solution(res.grid, bw, bh, puzzle)
            assert res.stats.advanced_eliminations is not None
        a = TensorIncrAdv().solve(puzzle, bw, bh).stats
        assert a.candidates_after_first_fixpoint <= base.stats.candidates_after_first_fixpoint


def test_basic_solvers_leave_advanced_stat_null():
    assert TensorIncr().solve(FIXTURE_PUZZLE, 3, 3).stats.advanced_eliminations is None
    assert TensorNaive().solve(FIXTURE_PUZZLE, 3, 3).stats.advanced_eliminations is None


def test_hard_and_fixture_with_advanced():
    for cls in (TensorIncrAdv, TensorNaiveAdv):
        res = cls().solve(FIXTURE_PUZZLE, 3, 3)
        assert res.grid == FIXTURE_SOLUTION and res.stats.guesses == 0
        res = cls().solve(HARD_PUZZLE, 3, 3)
        assert res.solved and validate_solution(res.grid, 3, 3, HARD_PUZZLE)
        assert res.stats.guesses < TensorIncr().solve(HARD_PUZZLE, 3, 3).stats.guesses


def test_contradiction_with_advanced():
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = grid[0][5] = 4
    for cls in (TensorIncrAdv, TensorNaiveAdv):
        res = cls().solve(grid, 3, 3)
        assert not res.solved and "contradiction" in res.error


@pytest.mark.parametrize("path", sorted((Path(__file__).parent / "fixtures").glob("*/*.json")), ids=lambda p: p.stem)
def test_real_puzzles_with_advanced(path):
    p = puzzle_from_dict(json.loads(path.read_text()))
    for cls in (TensorIncrAdv, TensorNaiveAdv):
        res = cls().solve(p.grid, p.box_w, p.box_h)
        assert res.solved and validate_solution(res.grid, p.box_w, p.box_h, p.grid)
