import csv
import json

import httpx
import pytest
import respx

from sudokube import cli
from sudokube.api_client import API_URL, PuzzleCache
from sudokube.models import Puzzle
from helpers import FIXTURE_PUZZLE, FIXTURE_SOLUTION, HARD_PUZZLE


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("API_NINJAS_KEY", "unit-test-key")
    monkeypatch.setattr("time.sleep", lambda s: None)
    return tmp_path


def api_body():
    return {"puzzle": [[v or None for v in row] for row in FIXTURE_PUZZLE], "solution": FIXTURE_SOLUTION}


def run(*argv):
    return cli.main(list(argv))


def test_solve_file_writes_one_benchmark(tmp_path, capsys):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"puzzle": FIXTURE_PUZZLE, "solution": FIXTURE_SOLUTION, "difficulty": "easy"}))
    assert run("solve", "--file", str(f), "--repeat", "1") == 0
    assert len(list((tmp_path / "benchmarks").glob("*.json"))) == 1
    out = capsys.readouterr().out
    assert "5 3 4 | 6 7 8 | 9 1 2" in out and "solved_by_propagation=True" in out


def test_solve_all_solvers(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"puzzle": HARD_PUZZLE, "difficulty": "hard"}))
    assert run("solve", "--file", str(f), "--solver", "all", "--repeat", "1") == 0
    assert len(list((tmp_path / "benchmarks").glob("*.json"))) == 3


def test_unsolvable_puzzle_exits_1(tmp_path):
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = grid[0][5] = 4
    f = tmp_path / "bad.json"
    f.write_text(json.dumps({"puzzle": grid}))
    assert run("solve", "--file", str(f), "--repeat", "1") == 1


@respx.mock
def test_solve_fetches_and_caches(tmp_path):
    route = respx.get(API_URL).mock(return_value=httpx.Response(200, json=api_body()))
    assert run("solve", "--difficulty", "hard", "--repeat", "1", "--delay", "0") == 0
    assert route.call_count == 1
    assert len(list((tmp_path / "data/puzzles").glob("*.json"))) == 1
    assert len(list((tmp_path / "benchmarks").glob("*.json"))) == 1


@respx.mock
def test_bench_counts_files_and_index_rows(tmp_path):
    respx.get(API_URL).mock(return_value=httpx.Response(200, json=api_body()))
    assert run("bench", "--count", "2", "--difficulty", "easy,hard", "--repeat", "1", "--delay", "0") == 0
    # the mock returns the same puzzle every time, so files are 2 x 2 x 3 = 12 with _2 suffixes
    assert len(list((tmp_path / "benchmarks").glob("*.json"))) == 12
    rows = list(csv.DictReader((tmp_path / "benchmarks/index.csv").open()))
    assert len(rows) == 12


@respx.mock
def test_bench_from_cache_makes_no_http_request_and_needs_no_key(tmp_path, monkeypatch):
    monkeypatch.delenv("API_NINJAS_KEY")
    route = respx.get(API_URL).mock(return_value=httpx.Response(500))
    cache = PuzzleCache("data/puzzles")
    for diff in ("easy", "hard"):
        cache.save(Puzzle(grid=FIXTURE_PUZZLE if diff == "easy" else HARD_PUZZLE, box_w=3, box_h=3, difficulty=diff))
    assert run("bench", "--from-cache", "--count", "5", "--repeat", "1") == 0
    assert route.call_count == 0
    assert len(list((tmp_path / "benchmarks").glob("*.json"))) == 2 * 3  # medium has none


def test_missing_key_exits_2(monkeypatch, capsys):
    monkeypatch.delenv("API_NINJAS_KEY")
    assert run("solve", "--difficulty", "easy") == 2
    assert "API_NINJAS_KEY" in capsys.readouterr().err


@respx.mock
def test_auth_error_exits_2(capsys):
    respx.get(API_URL).mock(return_value=httpx.Response(401, json={"error": "Invalid API Key."}))
    assert run("solve", "--delay", "0") == 2
    assert "401" in capsys.readouterr().err


@respx.mock
def test_quota_stops_cleanly(tmp_path, capsys):
    respx.get(API_URL).mock(
        side_effect=[httpx.Response(200, json=api_body())] + [httpx.Response(429, json={"error": "quota"})] * 4
    )
    assert run("bench", "--count", "3", "--difficulty", "easy", "--repeat", "1", "--delay", "0") == 2
    err = capsys.readouterr().err
    assert "stopping" in err and "3 solves were recorded" in err
    assert len(list((tmp_path / "benchmarks").glob("*.json"))) == 3


def test_report_and_verify(tmp_path, capsys):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"puzzle": FIXTURE_PUZZLE, "solution": FIXTURE_SOLUTION, "difficulty": "easy"}))
    run("solve", "--file", str(f), "--solver", "all", "--repeat", "1")
    capsys.readouterr()
    assert run("report") == 0
    assert "| tensor_incr | easy | 1 |" in capsys.readouterr().out
    assert (tmp_path / "benchmarks/report.md").exists()
    assert run("verify") == 0


def test_no_key_in_written_files(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"puzzle": FIXTURE_PUZZLE, "solution": FIXTURE_SOLUTION}))
    run("solve", "--file", str(f), "--repeat", "1")
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.name != "p.json":
            assert "unit-test-key" not in path.read_text()


def test_python_dash_m_entrypoint():
    import subprocess, sys
    out = subprocess.run([sys.executable, "-m", "sudokube", "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "solve" in out.stdout


def test_advanced_solver_selectable_and_recorded(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"puzzle": HARD_PUZZLE, "difficulty": "hard"}))
    assert run("solve", "--file", str(f), "--solver", "tensor_incr_adv", "--repeat", "1") == 0
    doc = json.loads(next((tmp_path / "benchmarks").glob("*_tensor_incr_adv.json")).read_text())
    assert doc["solver"] == "tensor_incr_adv" and doc["stats"]["advanced_eliminations"] > 0
    assert run("verify") == 0
