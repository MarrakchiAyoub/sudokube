import random

import pytest

from sudokube.solvers.base import validate_solution
from sudokube.solvers.dlx import DLX
from sudokube.solvers.tensor_incr import TensorIncr
from helpers import FIXTURE_PUZZLE, FIXTURE_SOLUTION, HARD_PUZZLE, random_puzzle


def test_fixture():
    res = DLX().solve(FIXTURE_PUZZLE, 3, 3)
    assert res.solved and res.grid == FIXTURE_SOLUTION
    s = res.stats
    assert s.givens == 30 and s.nodes >= 1 and s.link_updates > 0
    assert s.passes is None and s.guesses is None and s.solved_by_propagation is None


def test_hard():
    res = DLX().solve(HARD_PUZZLE, 3, 3)
    assert res.solved and validate_solution(res.grid, 3, 3, HARD_PUZZLE)


@pytest.mark.parametrize("bw,bh", [(2, 2), (3, 2), (2, 3), (4, 4)])
def test_other_sizes(bw, bh):
    puzzle, _ = random_puzzle(bw, bh, random.Random(bw * 10 + bh), 0.35)
    res = DLX().solve(puzzle, bw, bh)
    assert res.solved and validate_solution(res.grid, bw, bh, puzzle)


def test_contradictions():
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = grid[0][5] = 4
    res = DLX().solve(grid, 3, 3)
    assert not res.solved and res.error
    grid = [[0] * 9 for _ in range(9)]
    grid[0][:8] = [1, 2, 3, 4, 5, 6, 7, 8]
    grid[1][8] = 9
    res = DLX().solve(grid, 3, 3)
    assert not res.solved and res.error


def test_agrees_with_tensor_on_unique_puzzles():
    for grid in (FIXTURE_PUZZLE, HARD_PUZZLE):
        assert DLX().solve(grid, 3, 3).grid == TensorIncr().solve(grid, 3, 3).grid


def test_full_and_empty_grids():
    assert DLX().solve(FIXTURE_SOLUTION, 3, 3).grid == FIXTURE_SOLUTION
    empty = [[0] * 9 for _ in range(9)]
    res = DLX().solve(empty, 3, 3)
    assert res.solved and validate_solution(res.grid, 3, 3)
