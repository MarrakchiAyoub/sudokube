"""Aggregate ``benchmarks/*.json`` into a Markdown report and re-verify stored files."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from ..solvers.base import validate_solution

SOLVER_ORDER = ["tensor_naive", "tensor_incr", "tensor_naive_adv", "tensor_incr_adv", "dlx"]


def load_records(bench_dir: Path | str) -> list[dict[str, Any]]:
    docs = []
    for path in sorted(Path(bench_dir).glob("*.json")):
        try:
            doc = json.loads(path.read_text())
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get("schema_version") == 1:
            docs.append(doc)
    return docs


def _percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def fmt_ns(ns: float | None) -> str:
    if ns is None:
        return "-"
    if ns >= 1e9:
        return f"{ns / 1e9:.2f} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.2f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.1f} us"
    return f"{ns:.0f} ns"


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def _fmt(x: float | None, digits: int = 2) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _order(solver: str) -> tuple[int, str]:
    return (SOLVER_ORDER.index(solver) if solver in SOLVER_ORDER else len(SOLVER_ORDER), solver)


def summary_rows(docs: list[dict[str, Any]]) -> list[list[str]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in docs:
        groups[(d["solver"], d["puzzle"].get("difficulty") or "unknown")].append(d)
    rows = []
    for (solver, diff) in sorted(groups, key=lambda k: (_order(k[0]), k[1])):
        g = groups[(solver, diff)]
        times = [d["timing"]["elapsed_ns_median"] for d in g]
        ok = sum(1 for d in g if d["result"]["solved"] and d["result"]["correct"])
        sbp = [d["result"]["solved_by_propagation"] for d in g]
        sbp_rate = None if all(v is None for v in sbp) else sum(1 for v in sbp if v) / len(g)
        rows.append([
            solver, diff, str(len(g)), f"{100 * ok / len(g):.0f}%",
            "-" if sbp_rate is None else f"{100 * sbp_rate:.0f}%",
            fmt_ns(statistics.median(times)), fmt_ns(_percentile(times, 0.95)),
            _fmt(_mean(d["stats"]["guesses"] for d in g)),
            _fmt(_mean(d["stats"]["candidates_after_first_fixpoint"] for d in g), 1),
        ])
    return rows


def comparison_rows(docs: list[dict[str, Any]]) -> tuple[list[str], list[list[str]], list[str]]:
    """Per-puzzle table for puzzles run by several solvers, plus median speed ratios vs dlx."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for d in docs:  # sorted by file name = by timestamp, so later files win
        latest[(d["puzzle"]["id"], d["solver"])] = d
    by_puzzle: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (pid, solver), d in latest.items():
        by_puzzle[pid][solver] = d
    solvers = [s for s in SOLVER_ORDER if any(s in v for v in by_puzzle.values())]
    others = [s for s in solvers if s != "dlx"]
    header = ["puzzle", "difficulty", "size", "dlx"] + [f"{s} (x vs dlx)" for s in others]
    rows: list[list[str]] = []
    ratios: dict[str, list[float]] = defaultdict(list)
    for pid in sorted(by_puzzle):
        runs = by_puzzle[pid]
        if len(runs) < 2 or "dlx" not in runs:
            continue
        dlx_t = runs["dlx"]["timing"]["elapsed_ns_median"]
        p = runs["dlx"]["puzzle"]
        row = [pid, str(p.get("difficulty")), str(p["size"]), fmt_ns(dlx_t)]
        for s in others:
            if s in runs:
                t = runs[s]["timing"]["elapsed_ns_median"]
                ratio = dlx_t / t if t else float("nan")
                ratios[s].append(ratio)
                row.append(f"{fmt_ns(t)} ({ratio:.2f}x)")
            else:
                row.append("-")
        rows.append(row)
    notes = [
        f"- {s}: median speed ratio vs dlx = {statistics.median(r):.2f}x over {len(r)} puzzles"
        for s, r in ratios.items() if r
    ]
    return header, rows, notes


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def build_report(docs: list[dict[str, Any]]) -> str:
    lines = ["# Sudokube benchmark report", ""]
    if not docs:
        return "\n".join(lines + ["No benchmark files found.", ""])
    lines += [f"{len(docs)} solves from {len({d['puzzle']['id'] for d in docs})} puzzles.", ""]
    lines += ["## By solver and difficulty", ""]
    lines += _table(
        ["solver", "difficulty", "solves", "success", "solved by propagation",
         "median time", "p95 time", "mean guesses", "mean candidates after 1st fixpoint"],
        summary_rows(docs),
    )
    lines += ["", "Times are the median of `repeats` timed runs per solve (fetch and validation excluded). "
              "'Solved by propagation' = rules R1-R3 alone, zero guesses; not applicable to dlx.", ""]
    header, rows, notes = comparison_rows(docs)
    lines += ["## Per-puzzle comparison against dlx", ""]
    if rows:
        lines += _table(header, rows)
        lines += ["", "x vs dlx = dlx time / solver time, so above 1 means faster than dlx.", ""] + notes + [""]
    else:
        lines += ["No puzzle was run by dlx and at least one other solver.", ""]
    return "\n".join(lines)


def write_report(bench_dir: Path | str) -> str:
    text = build_report(load_records(bench_dir))
    d = Path(bench_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.md").write_text(text)
    return text


def verify_benchmarks(bench_dir: Path | str) -> tuple[int, list[str]]:
    """Re-validate every stored file against its stored puzzle. Returns (files checked, problems)."""
    d = Path(bench_dir)
    problems: list[str] = []
    checked = 0
    for path in sorted(d.glob("*.json")):
        try:
            doc = json.loads(path.read_text())
            p, r = doc["puzzle"], doc["result"]
        except (ValueError, KeyError, TypeError):
            problems.append(f"{path.name}: not a benchmark file")
            continue
        checked += 1
        if doc.get("run_id") != path.stem:
            problems.append(f"{path.name}: run_id {doc.get('run_id')!r} does not match file name")
        grid = r.get("grid")
        valid = bool(grid) and validate_solution(grid, p["box_w"], p["box_h"], p["grid"])
        if valid != bool(r.get("correct")):
            problems.append(f"{path.name}: stored correct={r.get('correct')} but re-validation says {valid}")
        if r.get("solved") and not valid:
            problems.append(f"{path.name}: marked solved but the grid is not a valid solution")
        api = p.get("api_solution")
        if api is not None and bool(grid) and (grid == api) != bool(r.get("matches_api_solution")):
            problems.append(f"{path.name}: matches_api_solution is inconsistent")
        if sum(1 for row in p["grid"] for v in row if v) != p.get("givens"):
            problems.append(f"{path.name}: givens count is wrong")
    index = d / "index.csv"
    if index.exists():
        with index.open(newline="") as fh:
            ids = {row["run_id"] for row in csv.DictReader(fh)}
        for path in sorted(d.glob("*.json")):
            if path.stem not in ids:
                problems.append(f"{path.name}: missing from index.csv")
    return checked, problems
