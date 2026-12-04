"""Shared helpers for tests: fixture puzzle and a random puzzle generator."""

from __future__ import annotations

import random

PUZZLE_STR = "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
SOLUTION_STR = "534678912672195348198342567859761423426853791713924856961537284287419635345286179"
# Arto Inkala's "world's hardest" puzzle: propagation alone gets stuck.
HARD_STR = "800000000003600000070090200050007000000045700000100030001000068008500010090000400"


def to_grid(s: str, n: int = 9) -> list[list[int]]:
    return [[int(ch) for ch in s[r * n : (r + 1) * n]] for r in range(n)]


FIXTURE_PUZZLE = to_grid(PUZZLE_STR)
FIXTURE_SOLUTION = to_grid(SOLUTION_STR)
HARD_PUZZLE = to_grid(HARD_STR)


def random_solution(box_w: int, box_h: int, rng: random.Random) -> list[list[int]]:
    n = box_w * box_h

    def shuffled(k: int) -> list[int]:
        x = list(range(k))
        rng.shuffle(x)
        return x

    # bands are groups of box_h rows, stacks are groups of box_w columns
    rows = [b * box_h + r for b in shuffled(n // box_h) for r in shuffled(box_h)]
    cols = [s * box_w + c for s in shuffled(n // box_w) for c in shuffled(box_w)]
    digits = shuffled(n)
    return [[digits[(box_w * (r % box_h) + r // box_h + c) % n] + 1 for c in cols] for r in rows]


def random_puzzle(box_w: int, box_h: int, rng: random.Random, clue_frac: float = 0.4):
    """Random puzzle (not necessarily unique) and the solution it was cut from."""
    sol = random_solution(box_w, box_h, rng)
    n = box_w * box_h
    cells = [(r, c) for r in range(n) for c in range(n)]
    keep = set(rng.sample(cells, max(1, int(clue_frac * n * n))))
    puzzle = [[sol[r][c] if (r, c) in keep else 0 for c in range(n)] for r in range(n)]
    return puzzle, sol
