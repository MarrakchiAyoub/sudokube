"""Real API puzzles saved during the first live run (tests/fixtures/<difficulty>/). Offline."""

import json
from pathlib import Path

import pytest

from sudokube.api_client import puzzle_from_dict
from sudokube.solvers.base import validate_solution
from sudokube.solvers.dlx import DLX
from sudokube.solvers.tensor_incr import TensorIncr
from sudokube.solvers.tensor_naive import TensorNaive

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("*/*.json"))


def test_ten_fixtures_per_difficulty():
    by = {d: len(list((Path(__file__).parent / "fixtures" / d).glob("*.json"))) for d in ("easy", "medium", "hard")}
    assert by == {"easy": 10, "medium": 10, "hard": 10}


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_all_solvers_solve_real_puzzles(path):
    p = puzzle_from_dict(json.loads(path.read_text()))
    assert validate_solution(p.api_solution, p.box_w, p.box_h, p.grid)
    for solver in (TensorNaive(), TensorIncr(), DLX()):
        res = solver.solve(p.grid, p.box_w, p.box_h)
        assert res.solved, (solver.name, res.error)
        assert validate_solution(res.grid, p.box_w, p.box_h, p.grid)
