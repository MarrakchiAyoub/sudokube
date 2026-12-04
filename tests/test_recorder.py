import csv
import json
import logging

import pytest

from sudokube.bench.recorder import INDEX_COLUMNS, Recorder, make_solver, timed_solve
from sudokube.bench.report import build_report, load_records, verify_benchmarks, write_report
from sudokube.models import Puzzle
from sudokube.solvers.dlx import DLX
from helpers import FIXTURE_PUZZLE, FIXTURE_SOLUTION, HARD_PUZZLE


def puzzle(**kw):
    return Puzzle(grid=FIXTURE_PUZZLE, box_w=3, box_h=3, difficulty="easy", fetch_ms=12.5,
                  api_solution=FIXTURE_SOLUTION, **kw)


def test_one_call_writes_one_file_and_one_row(tmp_path):
    rec = Recorder(tmp_path, repeats=3)
    r = rec.record(make_solver("tensor_incr"), puzzle())
    files = list(tmp_path.glob("*.json"))
    assert files == [r.path]
    doc = json.loads(files[0].read_text())
    assert doc["schema_version"] == 1 and doc["solver"] == "tensor_incr"
    assert doc["run_id"] == files[0].stem
    assert files[0].stem.endswith("_tensor_incr") and doc["puzzle"]["id"] in files[0].stem
    assert set(doc) >= {"puzzle", "result", "timing", "stats", "environment", "solver_version"}
    assert doc["result"]["solved"] and doc["result"]["correct"] and doc["result"]["matches_api_solution"]
    assert doc["result"]["solved_by_propagation"] is True
    t = doc["timing"]
    assert t["repeats"] == 3 and t["elapsed_ns_min"] <= t["elapsed_ns_median"] <= t["elapsed_ns_max"]
    assert t["first_fixpoint_ns"] > 0
    assert doc["stats"]["nodes"] is None and doc["stats"]["guesses"] == 0
    assert doc["puzzle"]["fetch_ms"] == 12.5 and doc["puzzle"]["givens"] == 30
    assert doc["environment"]["python"] and "numpy" in doc["environment"]
    rows = list(csv.DictReader((tmp_path / "index.csv").open()))
    assert len(rows) == 1 and list(rows[0]) == INDEX_COLUMNS
    assert rows[0]["run_id"] == doc["run_id"] and rows[0]["solved_by_propagation"] == "true"
    assert not list(tmp_path.glob("*.tmp"))


def test_second_call_never_overwrites(tmp_path):
    rec = Recorder(tmp_path, repeats=1)
    a = rec.record(make_solver("tensor_incr"), puzzle())
    first_bytes = a.path.read_bytes()
    b = rec.record(make_solver("tensor_incr"), puzzle())
    assert a.path != b.path and a.path.exists() and b.path.exists()
    assert a.path.read_bytes() == first_bytes
    assert len(list(tmp_path.glob("*.json"))) == 2
    assert len(list(csv.DictReader((tmp_path / "index.csv").open()))) == 2


def test_dlx_record_has_null_tensor_stats(tmp_path):
    r = Recorder(tmp_path, repeats=1).record(DLX(), puzzle())
    s = r.doc["stats"]
    assert s["nodes"] >= 1 and s["link_updates"] > 0
    assert s["passes"] is None and s["guesses"] is None
    assert r.doc["result"]["solved_by_propagation"] is None


def test_failed_solve_is_recorded(tmp_path):
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = grid[0][5] = 4
    r = Recorder(tmp_path, repeats=1).record(make_solver("tensor_naive"), Puzzle(grid=grid, box_w=3, box_h=3))
    assert r.doc["result"]["solved"] is False and r.doc["result"]["correct"] is False
    assert "contradiction" in r.doc["error"]
    assert not r.ok


def test_different_valid_solution_warns(tmp_path, caplog):
    other = Puzzle(grid=[[0] * 9 for _ in range(9)], box_w=3, box_h=3, api_solution=FIXTURE_SOLUTION)
    with caplog.at_level(logging.WARNING, logger="sudokube.bench"):
        r = Recorder(tmp_path, repeats=1).record(make_solver("tensor_incr"), other)
    assert r.doc["result"]["correct"] is True and r.doc["result"]["matches_api_solution"] is False
    assert "several solutions" in caplog.text


def test_timed_solve_restores_gc():
    import gc
    assert gc.isenabled()
    res = timed_solve(make_solver("tensor_incr"), FIXTURE_PUZZLE, 3, 3)
    assert gc.isenabled() and res.elapsed_ns > 0 and res.solved


def test_report_and_verify(tmp_path):
    rec = Recorder(tmp_path, repeats=1)
    for name in ("tensor_naive", "tensor_incr", "dlx"):
        rec.record(make_solver(name), puzzle())
    rec.record(make_solver("tensor_incr"), Puzzle(grid=HARD_PUZZLE, box_w=3, box_h=3, difficulty="hard"))
    text = write_report(tmp_path)
    assert (tmp_path / "report.md").read_text() == text
    assert "| tensor_incr | easy | 1 | 100% | 100% |" in text
    assert "| tensor_incr | hard | 1 | 100% | 0% |" in text
    assert "x vs dlx" in text and "median speed ratio vs dlx" in text
    n, problems = verify_benchmarks(tmp_path)
    assert n == 4 and problems == []
    victim = sorted(tmp_path.glob("*_dlx.json"))[0]
    doc = json.loads(victim.read_text())
    doc["result"]["grid"][0][0] = 9
    victim.write_text(json.dumps(doc))
    _, problems = verify_benchmarks(tmp_path)
    assert problems


def test_empty_dir_report(tmp_path):
    assert "No benchmark files" in build_report(load_records(tmp_path))
