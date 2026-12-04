"""Timing and benchmark recording: one JSON file per solve plus an append-only index.csv."""

from __future__ import annotations

import copy
import csv
import gc
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..models import Puzzle, SolveResult, SolveStats
from ..solvers.base import Solver, validate_solution
from ..solvers.dlx import DLX
from ..solvers.tensor_incr import TensorIncr, TensorIncrAdv
from ..solvers.tensor_naive import TensorNaive, TensorNaiveAdv

log = logging.getLogger("sudokube.bench")

SCHEMA_VERSION = 1
SOLVERS: dict[str, type] = {
    "tensor_naive": TensorNaive,
    "tensor_incr": TensorIncr,
    "dlx": DLX,
    "tensor_naive_adv": TensorNaiveAdv,
    "tensor_incr_adv": TensorIncrAdv,
}
CORE_SOLVERS = ["tensor_naive", "tensor_incr", "dlx"]  # what `--solver all` runs
INDEX_COLUMNS = [
    "run_id", "timestamp_utc", "solver", "puzzle_id", "difficulty", "size", "givens", "solved",
    "correct", "solved_by_propagation", "elapsed_ns_median", "passes", "guesses", "backtracks",
    "candidates_after_first_fixpoint",
]
STAT_KEYS = [
    "passes", "r1_placements", "r2_placements", "r3_applications", "r3_eliminations",
    "candidates_eliminated", "initial_candidates", "candidates_after_first_fixpoint",
    "guesses", "backtracks", "max_depth", "advanced_eliminations", "nodes", "link_updates",
]


def make_solver(name: str) -> Solver:
    try:
        return SOLVERS[name]()
    except KeyError:
        raise ValueError(f"unknown solver {name!r}; choose from {sorted(SOLVERS)}") from None


def timed_solve(solver: Solver, grid: list[list[int]], box_w: int, box_h: int) -> SolveResult:
    """Run ``solver.solve`` on a fresh copy of ``grid`` with GC off, timing only the call."""
    fresh = copy.deepcopy(grid)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        t0 = time.perf_counter_ns()
        res = solver.solve(fresh, box_w, box_h)
        t1 = time.perf_counter_ns()
    finally:
        if was_enabled:
            gc.enable()
    res.elapsed_ns = t1 - t0
    return res


@lru_cache(maxsize=1)
def environment() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
            ).stdout.strip() or cpu
        elif sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except Exception:  # noqa: BLE001 - best effort only
        pass
    commit = None
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, cwd=Path(__file__).parent,
        )
        commit = out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "numpy": np.__version__,
        "git_commit": commit,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


@dataclass
class RunRecord:
    path: Path
    doc: dict[str, Any]

    @property
    def ok(self) -> bool:
        return bool(self.doc["result"]["correct"])


class Recorder:
    def __init__(self, bench_dir: Path | str = "benchmarks", repeats: int = 5) -> None:
        self.dir = Path(bench_dir)
        self.repeats = max(1, repeats)

    def _unique_path(self, stem: str) -> tuple[Path, str]:
        path, run_id, k = self.dir / f"{stem}.json", stem, 1
        while path.exists():
            k += 1
            run_id = f"{stem}_{k}"
            path = self.dir / f"{run_id}.json"
        return path, run_id

    def _measure(self, solver: Solver, puzzle: Puzzle) -> tuple[SolveResult, list[int]]:
        try:
            timed_solve(solver, puzzle.grid, puzzle.box_w, puzzle.box_h)  # untimed warm-up
            first = timed_solve(solver, puzzle.grid, puzzle.box_w, puzzle.box_h)
            times = [first.elapsed_ns]
            for _ in range(self.repeats - 1):
                times.append(timed_solve(solver, puzzle.grid, puzzle.box_w, puzzle.box_h).elapsed_ns)
        except Exception as exc:  # noqa: BLE001 - a crashing solver is still recorded
            log.exception("solver %s crashed on puzzle %s", solver.name, puzzle.id)
            first = SolveResult(None, False, SolveStats(), 0, error=f"exception: {type(exc).__name__}: {exc}")
            times = [0]
        return first, times

    def record(self, solver: Solver, puzzle: Puzzle) -> RunRecord:
        first, times = self._measure(solver, puzzle)
        now = datetime.now(timezone.utc)
        # validation happens here, outside every timed section
        correct = bool(
            first.solved
            and first.grid is not None
            and validate_solution(first.grid, puzzle.box_w, puzzle.box_h, puzzle.grid)
        )
        matches = None
        if puzzle.api_solution is not None:
            matches = bool(first.grid is not None and first.grid == puzzle.api_solution)
            if correct and not matches:
                log.warning(
                    "puzzle %s: %s found a valid solution that differs from the API's "
                    "(the puzzle likely has several solutions)", puzzle.id, solver.name,
                )
        error = first.error
        if first.solved and not correct:
            error = error or "solver returned a grid that fails validation"
        stats = first.stats.to_dict()
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        self.dir.mkdir(parents=True, exist_ok=True)
        path, run_id = self._unique_path(f"{stamp}_{puzzle.id}_{solver.name}")
        median = int(statistics.median(times))
        doc: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "solver": solver.name,
            "solver_version": solver.version,
            "puzzle": {
                "id": puzzle.id,
                "source": puzzle.source,
                "difficulty": puzzle.difficulty,
                "box_w": puzzle.box_w,
                "box_h": puzzle.box_h,
                "size": puzzle.size,
                "seed": puzzle.seed,
                "fetch_ms": puzzle.fetch_ms,
                "givens": puzzle.givens,
                "grid": puzzle.grid,
                "api_solution": puzzle.api_solution,
            },
            "result": {
                "solved": bool(first.solved),
                "correct": correct,
                "matches_api_solution": matches,
                "solved_by_propagation": first.stats.solved_by_propagation,
                "grid": first.grid,
            },
            "timing": {
                "repeats": len(times),
                "elapsed_ns_min": min(times),
                "elapsed_ns_median": median,
                "elapsed_ns_max": max(times),
                "first_fixpoint_ns": first.stats.first_fixpoint_ns,
            },
            "stats": {k: stats[k] for k in STAT_KEYS},
            "environment": environment(),
        }
        if error:
            doc["error"] = error
        _atomic_write_text(path, json.dumps(doc, indent=2) + "\n")
        self._append_index(doc)
        return RunRecord(path, doc)

    def _append_index(self, doc: dict[str, Any]) -> None:
        index = self.dir / "index.csv"
        new = not index.exists()
        s, p, r, t = doc["stats"], doc["puzzle"], doc["result"], doc["timing"]
        row = {
            "run_id": doc["run_id"], "timestamp_utc": doc["timestamp_utc"], "solver": doc["solver"],
            "puzzle_id": p["id"], "difficulty": p["difficulty"], "size": p["size"], "givens": p["givens"],
            "solved": r["solved"], "correct": r["correct"], "solved_by_propagation": r["solved_by_propagation"],
            "elapsed_ns_median": t["elapsed_ns_median"], "passes": s["passes"], "guesses": s["guesses"],
            "backtracks": s["backtracks"],
            "candidates_after_first_fixpoint": s["candidates_after_first_fixpoint"],
        }
        for k, v in row.items():
            if isinstance(v, bool):
                row[k] = "true" if v else "false"
            elif v is None:
                row[k] = ""
        with index.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)
