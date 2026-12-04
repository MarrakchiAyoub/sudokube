"""API Ninjas Sudoku generator client with caching, retries and validation.

The API key is read from ``API_NINJAS_KEY`` (environment or ``.env``). It is sent only
in the ``X-Api-Key`` header and is never logged or written to disk.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
from dotenv import find_dotenv, load_dotenv

from .geometry import get_geometry
from .models import Grid, Puzzle, puzzle_id
from .solvers.base import validate_solution

log = logging.getLogger("sudokube.api")

API_URL = "https://api.api-ninjas.com/v1/sudokugenerate"
DIFFICULTIES = ("easy", "medium", "hard")
DEFAULT_CACHE_DIR = Path("data/puzzles")


class ApiError(Exception):
    """Base error. ``status`` is the HTTP status code when there was one."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class ConfigError(ApiError):
    """Missing key or invalid request parameters."""


class ClientRequestError(ApiError):
    """HTTP 400, 401 or 403 (not retried)."""


class QuotaExceededError(ApiError):
    """The monthly quota (or rate limit) is exhausted."""


class ServerError(ApiError):
    """HTTP 5xx that persisted after the retries."""


class NetworkError(ApiError):
    """Timeout or connection failure that persisted after the retries."""


class MalformedResponseError(ApiError):
    """The response body is not a valid puzzle."""


def load_api_key() -> str:
    load_dotenv(find_dotenv(usecwd=True))  # .env from the working directory upwards; real env wins
    key = os.environ.get("API_NINJAS_KEY", "").strip()
    if not key:
        raise ConfigError("API_NINJAS_KEY is not set (put it in the environment or a .env file)")
    return key


def infer_box(n: int) -> tuple[int, int]:
    """Default ``(box_w, box_h)`` for an N x N grid: boxes as square as possible, wider than tall."""
    box_h = max(d for d in range(1, int(n**0.5) + 1) if n % d == 0)
    return n // box_h, box_h


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def parse_response(payload: Any, box_w: int, box_h: int) -> tuple[Grid, Grid]:
    """Validate an API payload. Returns ``(puzzle, solution)`` with null -> 0. Raises MalformedResponseError."""
    n = box_w * box_h

    def bad(msg: str) -> MalformedResponseError:
        return MalformedResponseError(f"malformed response: {msg}")

    if not isinstance(payload, dict) or "puzzle" not in payload or "solution" not in payload:
        raise bad("expected an object with 'puzzle' and 'solution'")
    puzzle_raw, solution = payload["puzzle"], payload["solution"]
    for name, grid in (("puzzle", puzzle_raw), ("solution", solution)):
        if not isinstance(grid, list) or len(grid) != n or any(not isinstance(r, list) or len(r) != n for r in grid):
            raise bad(f"'{name}' is not {n}x{n}")
    puzzle: Grid = []
    for row in puzzle_raw:
        out = []
        for v in row:
            v = 0 if v is None else v
            if not _is_int(v) or not 0 <= v <= n:
                raise bad(f"puzzle value {v!r} outside 0..{n}")
            out.append(v)
        puzzle.append(out)
    for row in solution:
        for v in row:
            if not _is_int(v) or not 1 <= v <= n:
                raise bad(f"solution value {v!r} outside 1..{n}")
    g = get_geometry(box_w, box_h)
    flat = [v for row in puzzle for v in row]
    for unit in g.units:
        seen = [flat[c] for c in unit if flat[c]]
        if len(seen) != len(set(seen)):
            raise bad("givens are inconsistent (duplicate value in a unit)")
    if not validate_solution(solution, box_w, box_h, puzzle):
        raise bad(
            f"'solution' is not a valid {n}x{n} grid for boxes {box_w} wide x {box_h} tall "
            "that keeps the givens (box orientation assumption wrong?)"
        )
    return puzzle, [list(r) for r in solution]


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def puzzle_to_dict(p: Puzzle) -> dict[str, Any]:
    return {
        "id": p.id,
        "source": p.source,
        "difficulty": p.difficulty,
        "box_w": p.box_w,
        "box_h": p.box_h,
        "size": p.size,
        "seed": p.seed,
        "fetch_ms": p.fetch_ms,
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "puzzle": p.grid,
        "solution": p.api_solution,
    }


def puzzle_from_dict(d: dict[str, Any]) -> Puzzle:
    grid = [[0 if v is None else v for v in row] for row in d["puzzle"]]
    n = len(grid)
    if "box_w" in d and "box_h" in d:
        bw, bh = int(d["box_w"]), int(d["box_h"])
    else:
        bw, bh = infer_box(n)
    return Puzzle(
        grid=grid,
        box_w=bw,
        box_h=bh,
        difficulty=d.get("difficulty"),
        seed=d.get("seed"),
        fetch_ms=d.get("fetch_ms"),
        source=d.get("source", "api-ninjas"),
        api_solution=d.get("solution"),
        id=d.get("id") or puzzle_id(grid),
    )


def load_puzzle_file(path: str | Path) -> Puzzle:
    """Load a cache-format or raw API-format JSON file."""
    return puzzle_from_dict(json.loads(Path(path).read_text()))


class PuzzleCache:
    def __init__(self, directory: Path | str = DEFAULT_CACHE_DIR) -> None:
        self.dir = Path(directory)

    def save(self, p: Puzzle) -> Path:
        path = self.dir / f"{p.id}.json"
        _atomic_write_json(path, puzzle_to_dict(p))
        return path

    def get(self, pid: str) -> Puzzle:
        path = self.dir / f"{pid}.json"
        if not path.exists():
            matches = sorted(self.dir.glob(f"{pid}*.json")) if self.dir.exists() else []
            if len(matches) != 1:
                raise ConfigError(f"no unique cached puzzle with id {pid!r} in {self.dir}")
            path = matches[0]
        return puzzle_from_dict(json.loads(path.read_text()))

    def iter(
        self, difficulty: str | None = None, box: tuple[int, int] | None = None
    ) -> Iterator[Puzzle]:
        if not self.dir.exists():
            return
        for path in sorted(self.dir.glob("*.json")):
            p = puzzle_from_dict(json.loads(path.read_text()))
            if difficulty and p.difficulty != difficulty:
                continue
            if box and (p.box_w, p.box_h) != box:
                continue
            yield p

    def find_seeded(self, difficulty: str, box_w: int, box_h: int, seed: int) -> Puzzle | None:
        for p in self.iter(difficulty, (box_w, box_h)):
            if p.seed == seed:
                return p
        return None


class ApiNinjasClient:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = API_URL,
        timeout: float = 10.0,
        retries: int = 3,
        backoff: float = 0.5,
        delay: float = 0.2,
        cache: PuzzleCache | None = None,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._key = api_key if api_key is not None else load_api_key()
        self.base_url = base_url
        self.retries = retries
        self.backoff = backoff
        self.delay = delay
        self.cache = cache or PuzzleCache()
        self._http = http or httpx.Client(timeout=timeout)
        self._sleep = sleep if sleep is not None else time.sleep
        self._last_request: float | None = None
        self.requests_made = 0

    def __repr__(self) -> str:  # never leak the key
        return f"ApiNinjasClient(base_url={self.base_url!r})"

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "ApiNinjasClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _pace(self) -> None:
        if self._last_request is not None and self.delay > 0:
            wait = self.delay - (time.monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)

    @staticmethod
    def _error_message(resp: httpx.Response) -> str:
        try:
            body = resp.json()
        except ValueError:
            return resp.text[:200] or resp.reason_phrase
        if isinstance(body, dict):
            for k in ("error", "message", "detail"):
                if k in body:
                    return str(body[k])
        return str(body)[:200]

    def _request(self, params: dict[str, Any]) -> tuple[Any, float]:
        """GET with retries. Returns ``(json_body, fetch_ms)`` of the successful attempt."""
        last_exc: ApiError | None = None
        for attempt in range(self.retries + 1):
            if attempt:
                self._sleep(self.backoff * 2 ** (attempt - 1))
            self._pace()
            t0 = time.perf_counter()
            try:
                resp = self._http.get(self.base_url, params=params, headers={"X-Api-Key": self._key})
            except httpx.HTTPError as exc:
                self._last_request = time.monotonic()
                last_exc = NetworkError(f"network error: {type(exc).__name__}")
                log.warning("attempt %d failed: %s", attempt + 1, last_exc.message)
                continue
            finally:
                self.requests_made += 1
            self._last_request = time.monotonic()
            fetch_ms = (time.perf_counter() - t0) * 1000
            status = resp.status_code
            if status == 200:
                try:
                    return resp.json(), fetch_ms
                except ValueError as exc:
                    raise MalformedResponseError("malformed response: body is not JSON", 200) from exc
            msg = self._error_message(resp)
            if status == 429:
                last_exc = QuotaExceededError(f"HTTP 429: {msg} (monthly quota or rate limit exhausted)", 429)
                log.warning("attempt %d: %s", attempt + 1, last_exc.message)
                continue
            if status >= 500:
                last_exc = ServerError(f"HTTP {status}: {msg}", status)
                log.warning("attempt %d: %s", attempt + 1, last_exc.message)
                continue
            if status == 403 and any(w in msg.lower() for w in ("quota", "limit", "exceed")):
                raise QuotaExceededError(f"HTTP 403: {msg}", 403)
            raise ClientRequestError(f"HTTP {status}: {msg}", status)
        assert last_exc is not None
        raise last_exc

    def fetch(
        self,
        difficulty: str = "medium",
        width: int = 3,
        height: int = 3,
        seed: int | None = None,
        use_cache: bool = True,
    ) -> Puzzle:
        """Fetch a puzzle (or return the cached one for the same seeded request) and cache it."""
        if difficulty not in DIFFICULTIES:
            raise ConfigError(f"difficulty must be one of {DIFFICULTIES}")
        if not (2 <= width <= 4 and 2 <= height <= 4):
            raise ConfigError("width and height must be between 2 and 4")
        if seed is not None and use_cache:
            hit = self.cache.find_seeded(difficulty, width, height, seed)
            if hit is not None:
                log.info("cache hit for seed %s (%s)", seed, hit.id)
                return hit
        params: dict[str, Any] = {"width": width, "height": height, "difficulty": difficulty}
        if seed is not None:
            params["seed"] = int(seed)
        payload, fetch_ms = self._request(params)
        grid, solution = parse_response(payload, width, height)
        p = Puzzle(
            grid=grid,
            box_w=width,
            box_h=height,
            difficulty=difficulty,
            seed=seed,
            fetch_ms=round(fetch_ms, 1),
            api_solution=solution,
        )
        self.cache.save(p)
        return p
