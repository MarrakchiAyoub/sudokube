"""Board geometry for any ``box_w x box_h`` box shape.

This is the single definition of rows, columns, boxes and peers. Cells are
addressed by a flat index ``cell = r * n + c``.

A box is ``box_w`` columns wide and ``box_h`` rows tall, and ``n = box_w * box_h``.
The box of a cell is ``(r // box_h) * (n // box_w) + c // box_w``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Geometry:
    box_w: int
    box_h: int
    n: int
    rows: tuple[tuple[int, ...], ...]
    cols: tuple[tuple[int, ...], ...]
    boxes: tuple[tuple[int, ...], ...]
    #: rows, then columns, then boxes: unit ``u`` is a row if u < n,
    #: a column if u < 2n, otherwise box ``u - 2n``.
    units: tuple[tuple[int, ...], ...]
    box_of: tuple[int, ...]
    #: ``cell_units[cell] == (row_unit, col_unit, box_unit)`` as indices into ``units``.
    cell_units: tuple[tuple[int, int, int], ...]
    peers: tuple[tuple[int, ...], ...]
    #: top-left (row, col) of each box
    box_origin: tuple[tuple[int, int], ...]

    def rc(self, cell: int) -> tuple[int, int]:
        return divmod(cell, self.n)


def box_index(r: int, c: int, box_w: int, box_h: int) -> int:
    n = box_w * box_h
    return (r // box_h) * (n // box_w) + c // box_w


@lru_cache(maxsize=None)
def get_geometry(box_w: int, box_h: int) -> Geometry:
    if box_w < 1 or box_h < 1:
        raise ValueError(f"invalid box size {box_w}x{box_h}")
    n = box_w * box_h
    box_of = tuple(box_index(c // n, c % n, box_w, box_h) for c in range(n * n))
    rows = tuple(tuple(r * n + c for c in range(n)) for r in range(n))
    cols = tuple(tuple(r * n + c for r in range(n)) for c in range(n))
    box_lists: list[list[int]] = [[] for _ in range(n)]
    for cell, b in enumerate(box_of):
        box_lists[b].append(cell)
    boxes = tuple(tuple(b) for b in box_lists)
    units = rows + cols + boxes
    cell_units = tuple((cell // n, n + cell % n, 2 * n + box_of[cell]) for cell in range(n * n))
    peers = tuple(
        tuple(sorted((set(rows[cell // n]) | set(cols[cell % n]) | set(boxes[box_of[cell]])) - {cell}))
        for cell in range(n * n)
    )
    box_origin = tuple(
        (min(cell // n for cell in b), min(cell % n for cell in b)) for b in boxes
    )
    return Geometry(box_w, box_h, n, rows, cols, boxes, units, box_of, cell_units, peers, box_origin)
