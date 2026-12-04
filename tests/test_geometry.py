import pytest

from sudokube.geometry import get_geometry
from sudokube.solvers.base import validate_solution
from helpers import FIXTURE_PUZZLE, FIXTURE_SOLUTION, random_solution
import random


@pytest.mark.parametrize("box_w,box_h", [(3, 3), (3, 2), (2, 3), (4, 4), (2, 2), (4, 3)])
def test_every_cell_in_exactly_one_row_col_box(box_w, box_h):
    g = get_geometry(box_w, box_h)
    n = box_w * box_h
    assert g.n == n
    for family in (g.rows, g.cols, g.boxes):
        assert len(family) == n
        seen = [c for unit in family for c in unit]
        assert sorted(seen) == list(range(n * n))
        assert all(len(unit) == n for unit in family)


@pytest.mark.parametrize("box_w,box_h", [(3, 3), (3, 2), (4, 4)])
def test_box_shape_and_peers(box_w, box_h):
    g = get_geometry(box_w, box_h)
    for b, cells in enumerate(g.boxes):
        rs = {c // g.n for c in cells}
        cs = {c % g.n for c in cells}
        assert len(rs) == box_h and len(cs) == box_w
        assert (min(rs), min(cs)) == g.box_origin[b]
        assert all(g.box_of[c] == b for c in cells)
    for cell in range(g.n * g.n):
        assert cell not in g.peers[cell]
        r, c = divmod(cell, g.n)
        expected = {
            o
            for o in range(g.n * g.n)
            if o != cell and (o // g.n == r or o % g.n == c or g.box_of[o] == g.box_of[cell])
        }
        assert set(g.peers[cell]) == expected


def test_box_formula():
    g = get_geometry(3, 2)  # 6x6, boxes 3 wide and 2 tall
    assert g.box_of[0] == 0 and g.box_of[2] == 0 and g.box_of[3] == 1
    assert g.box_of[1 * 6 + 0] == 0 and g.box_of[2 * 6 + 0] == 2


def test_validate_solution():
    assert validate_solution(FIXTURE_SOLUTION, 3, 3, FIXTURE_PUZZLE)
    bad = [row[:] for row in FIXTURE_SOLUTION]
    bad[0][0], bad[0][1] = bad[0][1], bad[0][0]
    assert not validate_solution(bad, 3, 3)
    assert not validate_solution(FIXTURE_PUZZLE, 3, 3)
    other = [row[:] for row in FIXTURE_PUZZLE]
    other[0][0] = 9  # given altered
    assert not validate_solution(FIXTURE_SOLUTION, 3, 3, other)


@pytest.mark.parametrize("box_w,box_h", [(3, 2), (2, 3), (4, 4), (4, 3)])
def test_random_solution_is_valid(box_w, box_h):
    assert validate_solution(random_solution(box_w, box_h, random.Random(1)), box_w, box_h)
