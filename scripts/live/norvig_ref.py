"""Reference transcription of Peter Norvig's solver (https://norvig.com/sudoku.html, 2006), written from his
description of the algorithm, in his own dict-and-string style. Used to (a) time Norvig's design against ours
and (b) cross-check the instrumented re-implementation in scripts/viz/traces.py (same solution, same number of
search nodes). Counts search() calls in ``NODES``.
"""

digits = "123456789"
rows = "ABCDEFGHI"
cols = digits


def cross(A, B):
    return [a + b for a in A for b in B]


squares = cross(rows, cols)
unitlist = ([cross(rows, c) for c in cols] + [cross(r, cols) for r in rows]
            + [cross(rs, cs) for rs in ("ABC", "DEF", "GHI") for cs in ("123", "456", "789")])
units = {s: [u for u in unitlist if s in u] for s in squares}
peers = {s: set(sum(units[s], [])) - {s} for s in squares}
NODES = 0


def parse_grid(grid):
    values = {s: digits for s in squares}
    for s, d in zip(squares, grid):
        if d in digits and not assign(values, s, d):
            return False
    return values


def assign(values, s, d):
    other_values = values[s].replace(d, "")
    if all(eliminate(values, s, d2) for d2 in other_values):
        return values
    return False


def eliminate(values, s, d):
    if d not in values[s]:
        return values
    values[s] = values[s].replace(d, "")
    if len(values[s]) == 0:
        return False
    elif len(values[s]) == 1:
        d2 = values[s]
        if not all(eliminate(values, s2, d2) for s2 in peers[s]):
            return False
    for u in units[s]:
        dplaces = [s for s in u if d in values[s]]
        if len(dplaces) == 0:
            return False
        elif len(dplaces) == 1:
            if not assign(values, dplaces[0], d):
                return False
    return values


def solve(grid):
    global NODES
    NODES = 0
    return search(parse_grid(grid))


def search(values):
    global NODES
    if values is False:
        return False
    NODES += 1
    if all(len(values[s]) == 1 for s in squares):
        return values
    n, s = min((len(values[s]), s) for s in squares if len(values[s]) > 1)
    return some(search(assign(values.copy(), s, d)) for d in values[s])


def some(seq):
    for e in seq:
        if e:
            return e
    return False
