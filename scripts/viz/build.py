"""Build docs/sudoku-race.html: replay of what four algorithms write into the grid.

Run:  .venv/bin/python scripts/viz/build.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import traces  # noqa: E402

from sudokube.api_client import puzzle_from_dict  # noqa: E402

ROOT = traces.ROOT
INKALA = "800000000003600000070090200050007000000045700000100030001000068008500010090000400"


def fixture(difficulty, pid):
    p = puzzle_from_dict(json.loads((ROOT / "tests/fixtures" / difficulty / f"{pid}.json").read_text()))
    return "".join(str(v) for row in p.grid for v in row)


PUZZLES = {
    "easy": ("0534327743", "Easy: a real API Ninjas puzzle with 61 givens."),
    "medium": ("3550335ee4", "Medium: a real API Ninjas puzzle with 41 givens."),
    "hard": ("e55d966398", "Hard: a real API Ninjas puzzle with 21 givens (it has more than one solution, so guesses are never proven wrong)."),
    "inkala": (None, "Inkala: Arto Inkala's \"world's hardest\" puzzle, 21 givens, a single solution. Wrong guesses are common here."),
}


def main():
    data = {"puzzles": {}}
    for key, (pid, note) in PUZZLES.items():
        flat = INKALA if pid is None else fixture(key, pid)
        grid = [[int(flat[r * 9 + c]) for c in range(9)] for r in range(9)]
        entry = {"grid": flat, "note": note, "traces": {}}
        counts = {}
        for name, fn in (("bt", traces.backtracking), ("dlx", traces.dlx), ("nv", traces.norvig), ("sk", traces.sudokube)):
            tr, ok = fn(grid)
            assert ok, (key, name)
            assert traces.validate_solution(traces.final_grid(grid, tr), 3, 3, grid), (key, name, "trace does not end on a valid grid")
            entry["traces"][name] = traces.encode(tr.events)
            counts[name] = (len(tr.events), sum(1 for e in tr.events if e[2] == 0))
        data["puzzles"][key] = entry
        print(key, {k: f"{n} steps, {c} undone" for k, (n, c) in counts.items()})
    html = (HERE / "template.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    out = ROOT / "docs" / "sudoku-race.html"
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
