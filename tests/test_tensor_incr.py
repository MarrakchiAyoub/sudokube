import random

import numpy as np
import pytest

from sudokube.solvers import tensor_incr, tensor_naive
from sudokube.solvers.base import validate_solution
from sudokube.solvers.tensor_incr import TensorIncr
from sudokube.solvers.tensor_naive import TensorNaive
from helpers import FIXTURE_PUZZLE, FIXTURE_SOLUTION, HARD_PUZZLE, random_puzzle


def test_fixture_solved_by_propagation():
    res = TensorIncr().solve(FIXTURE_PUZZLE, 3, 3)
    assert res.solved and res.grid == FIXTURE_SOLUTION
    assert res.stats.guesses == 0 and res.stats.solved_by_propagation is True
    assert res.stats.nodes is None


def test_hard_puzzle_uses_fallback():
    res = TensorIncr().solve(HARD_PUZZLE, 3, 3)
    assert res.solved and validate_solution(res.grid, 3, 3, HARD_PUZZLE)
    assert res.stats.guesses > 0 and res.stats.solved_by_propagation is False


def test_contradictions():
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = grid[0][5] = 4
    res = TensorIncr().solve(grid, 3, 3)
    assert not res.solved and res.grid is None and "contradiction" in res.error
    grid = [[0] * 9 for _ in range(9)]
    grid[0][:8] = [1, 2, 3, 4, 5, 6, 7, 8]
    grid[1][8] = 9
    res = TensorIncr().solve(grid, 3, 3)
    assert not res.solved and "contradiction" in res.error


def _cases():
    rng = random.Random(2024)
    shapes = [(3, 3), (3, 3), (3, 3), (3, 2), (2, 3), (2, 2), (4, 3), (3, 4)]
    for i in range(50):
        bw, bh = shapes[i % len(shapes)]
        frac = rng.choice([0.2, 0.25, 0.3, 0.35, 0.45])
        puzzle, _ = random_puzzle(bw, bh, rng, frac)
        yield bw, bh, puzzle


def test_first_fixpoint_equivalence_on_50_puzzles():
    stuck = 0
    for bw, bh, puzzle in _cases():
        ok_a, Ca = tensor_naive.first_fixpoint_tensor(puzzle, bw, bh)
        ok_b, Cb = tensor_incr.first_fixpoint_tensor(puzzle, bw, bh)
        assert ok_a and ok_b  # puzzles are cut from a valid solution
        assert np.array_equal(Ca, Cb)
        if Ca.sum() > bw * bh * bw * bh:
            stuck += 1
    assert stuck >= 5  # includes fixed points that are not full solutions


def test_equivalence_final_grids_and_validity():
    for bw, bh, puzzle in _cases():
        a = TensorNaive().solve(puzzle, bw, bh)
        b = TensorIncr().solve(puzzle, bw, bh)
        assert a.solved and b.solved
        assert validate_solution(a.grid, bw, bh, puzzle)
        assert validate_solution(b.grid, bw, bh, puzzle)
        assert a.stats.candidates_after_first_fixpoint == b.stats.candidates_after_first_fixpoint
        assert a.stats.solved_by_propagation == b.stats.solved_by_propagation


def test_equivalence_on_contradictory_input():
    rng = random.Random(5)
    for _ in range(30):
        puzzle, _ = random_puzzle(3, 3, rng, 0.3)
        r, c = rng.randrange(9), rng.randrange(9)
        puzzle[r][c] = rng.randint(1, 9)  # may break consistency
        a = TensorNaive().solve(puzzle, 3, 3)
        b = TensorIncr().solve(puzzle, 3, 3)
        assert a.solved == b.solved
