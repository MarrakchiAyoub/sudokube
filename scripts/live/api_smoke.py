"""Live smoke test against the real API Ninjas endpoint (spends quota; about 36 requests).

* every difficulty at 3x3, 10 puzzles each, saved to tests/fixtures/<difficulty>/;
* one puzzle for each other box shape, including non-square ones, to check the box
  orientation assumption (width = box columns, height = box rows);
* every puzzle is solved by all three solvers and compared with the API's solution;
* the number of solutions of each puzzle is counted (uniqueness of API puzzles).
Results go to scratch/live/api_smoke.json. The API key is never printed or stored.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections import Counter

from common import ROOT, count_solutions  # noqa: E402

from sudokube.api_client import ApiError, ApiNinjasClient, PuzzleCache, QuotaExceededError  # noqa: E402
from sudokube.bench.recorder import make_solver, timed_solve  # noqa: E402
from sudokube.solvers.base import validate_solution  # noqa: E402

OUT = ROOT / "scratch" / "live"
FIXTURES = ROOT / "tests" / "fixtures"
SHAPES = [(2, 2), (3, 2), (2, 3), (4, 2), (4, 3), (3, 4), (4, 4)]
PER_DIFFICULTY = 10


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = PuzzleCache(ROOT / "data" / "puzzles")
    findings: dict = {"errors": [], "puzzles": []}
    t0 = time.time()
    with ApiNinjasClient(delay=0.2, cache=cache) as client:
        jobs = [(d, 3, 3) for d in ("easy", "medium", "hard") for _ in range(PER_DIFFICULTY)]
        jobs += [("medium", w, h) for w, h in SHAPES]
        for difficulty, w, h in jobs:
            try:
                p = client.fetch(difficulty, w, h)
            except QuotaExceededError as exc:
                findings["errors"].append(f"quota: {exc.message}")
                print("quota exhausted, stopping:", exc.message)
                break
            except ApiError as exc:
                findings["errors"].append(f"{difficulty} {w}x{h}: {type(exc).__name__}: {exc.message}")
                print("ERROR", difficulty, f"{w}x{h}", type(exc).__name__, exc.message)
                continue
            row = {"id": p.id, "difficulty": difficulty, "box": [w, h], "givens": p.givens,
                   "fetch_ms": p.fetch_ms, "solutions": count_solutions(p.grid, w, h, limit=2)}
            for name in ("tensor_naive", "tensor_incr", "dlx"):
                res = timed_solve(make_solver(name), p.grid, w, h)
                ok = bool(res.solved and validate_solution(res.grid, w, h, p.grid))
                row[name] = {"ok": ok, "matches_api": res.grid == p.api_solution, "ns": res.elapsed_ns,
                             "guesses": res.stats.guesses}
            findings["puzzles"].append(row)
            print(f"{difficulty:6} {w}x{h} {p.id} givens={p.givens:3} solutions={row['solutions']} "
                  f"fetch={p.fetch_ms}ms " + " ".join(f"{n}={'ok' if row[n]['ok'] else 'FAIL'}"
                  for n in ("tensor_naive", "tensor_incr", "dlx")), flush=True)
        findings["requests"] = client.requests_made
    # save fixtures (3x3 puzzles, 10 per difficulty), git-tracked
    for d in ("easy", "medium", "hard"):
        (FIXTURES / d).mkdir(parents=True, exist_ok=True)
        got = [p for p in cache.iter(d, (3, 3))][:PER_DIFFICULTY]
        for p in got:
            shutil.copyfile(ROOT / "data" / "puzzles" / f"{p.id}.json", FIXTURES / d / f"{p.id}.json")
        findings.setdefault("fixtures", {})[d] = len(got)
    sol = Counter(r["solutions"] for r in findings["puzzles"])
    findings["solution_count_histogram"] = {str(k): v for k, v in sorted(sol.items())}
    findings["seconds"] = round(time.time() - t0, 1)
    (OUT / "api_smoke.json").write_text(json.dumps(findings, indent=2))
    print("\nrequests:", findings.get("requests"), "| errors:", len(findings["errors"]),
          "| solutions histogram:", findings["solution_count_histogram"], "| fixtures:", findings["fixtures"])
    return 1 if findings["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
