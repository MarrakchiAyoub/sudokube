"""Optional extra rules on top of R1-R3, shared by both tensor solvers.

* **R4 naked subsets** (pairs, triples, quadruples): ``k`` cells of a unit whose candidates together
  are only ``k`` values own those values, so the values leave every other cell of the unit.
* **R5 hidden subsets** (pairs, triples, quadruples): ``k`` values that fit only in the same ``k``
  cells of a unit own those cells, so every other value leaves those cells.
* **R6 X-wing**: a value confined to the same two columns in two rows (or the same two rows in two
  columns) leaves the rest of those two columns (rows).

The rules only remove candidates and never remove a value that is in some solution, so the
candidate tensor stays a superset of every solution. They work through a tiny state interface:
``g`` (geometry), ``n``, ``stats``, ``snapshot() -> list[int]`` (a bitmask per cell) and
``eliminate(cell, v) -> bool``.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterator

SUBSET_SIZES = (2, 3, 4)


def _bits(mask: int) -> Iterator[int]:
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def naked_subsets(st: Any, ks: tuple[int, ...] = SUBSET_SIZES) -> int:
    masks = st.snapshot()
    removed = 0
    for unit in st.g.units:
        unsolved = sum(1 for c in unit if masks[c].bit_count() > 1)
        for k in ks:
            if k >= unsolved:
                continue  # the subset would be the whole unit: nothing left to clean
            cells = [c for c in unit if 2 <= masks[c].bit_count() <= k]
            for combo in combinations(cells, k):
                union = 0
                for c in combo:
                    union |= masks[c]
                if union.bit_count() != k:
                    continue
                members = set(combo)
                for c in unit:
                    if c not in members and masks[c] & union:
                        for v in _bits(masks[c] & union):
                            if st.eliminate(c, v):
                                removed += 1
                        masks[c] &= ~union
    return removed


def hidden_subsets(st: Any, ks: tuple[int, ...] = SUBSET_SIZES) -> int:
    masks = st.snapshot()
    n = st.n
    removed = 0
    for unit in st.g.units:
        unsolved = sum(1 for c in unit if masks[c].bit_count() > 1)
        pos = [0] * n  # per value: bitmask over the unit's cells where it is still possible
        for i, c in enumerate(unit):
            for v in _bits(masks[c]):
                pos[v] |= 1 << i
        for k in ks:
            if k >= unsolved:
                continue
            free = [v for v in range(n) if 2 <= pos[v].bit_count() <= k]
            for combo in combinations(free, k):
                where = 0
                keep = 0
                for v in combo:
                    where |= pos[v]
                    keep |= 1 << v
                if where.bit_count() != k:
                    continue
                for i in _bits(where):
                    c = unit[i]
                    extra = masks[c] & ~keep
                    for v in _bits(extra):
                        if st.eliminate(c, v):
                            removed += 1
                    masks[c] &= keep
    return removed


def x_wing(st: Any) -> int:
    masks = st.snapshot()
    g, n = st.g, st.n
    removed = 0
    for v in range(n):
        for lines, cross in ((g.rows, g.cols), (g.cols, g.rows)):
            by_pair: dict[tuple[int, ...], list[int]] = {}
            for i, line in enumerate(lines):
                idx = tuple(j for j, c in enumerate(line) if masks[c] >> v & 1)
                if len(idx) == 2:
                    by_pair.setdefault(idx, []).append(i)
            for idx, members in by_pair.items():
                for a, b in combinations(members, 2):
                    for j in idx:
                        for i, c in enumerate(cross[j]):
                            if i != a and i != b and st.eliminate(c, v):
                                removed += 1
    return removed


def advanced_pass(st: Any) -> int:
    """One sweep of R4, R5 and R6. Returns the number of candidates removed."""
    removed = naked_subsets(st) + hidden_subsets(st) + x_wing(st)
    st.stats.advanced_eliminations += removed
    return removed
