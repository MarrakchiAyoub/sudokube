import json

import httpx
import pytest
import respx

from sudokube.api_client import (
    API_URL,
    ApiNinjasClient,
    ClientRequestError,
    ConfigError,
    MalformedResponseError,
    NetworkError,
    PuzzleCache,
    QuotaExceededError,
    ServerError,
    load_api_key,
    load_puzzle_file,
)
from helpers import FIXTURE_PUZZLE, FIXTURE_SOLUTION

KEY = "test-key-not-real-123"


def payload(nulls=True):
    puzzle = [[(v if v else None) if nulls else v for v in row] for row in FIXTURE_PUZZLE]
    return {"puzzle": puzzle, "solution": FIXTURE_SOLUTION}


@pytest.fixture
def client(tmp_path):
    sleeps = []
    c = ApiNinjasClient(KEY, delay=0, cache=PuzzleCache(tmp_path / "puzzles"), sleep=sleeps.append)
    c.sleeps = sleeps
    yield c
    c.close()


@respx.mock
def test_success_and_null_conversion(client, tmp_path):
    route = respx.get(API_URL).mock(return_value=httpx.Response(200, json=payload()))
    p = client.fetch("hard", 3, 3)
    assert p.grid == FIXTURE_PUZZLE  # null -> 0
    assert p.api_solution == FIXTURE_SOLUTION
    assert p.difficulty == "hard" and p.fetch_ms is not None and p.givens == 30
    req = route.calls.last.request
    assert req.headers["X-Api-Key"] == KEY
    assert dict(req.url.params) == {"width": "3", "height": "3", "difficulty": "hard"}
    cached = list((tmp_path / "puzzles").glob("*.json"))
    assert [f.stem for f in cached] == [p.id] and len(p.id) == 10
    assert KEY not in cached[0].read_text()
    meta = json.loads(cached[0].read_text())
    assert meta["difficulty"] == "hard" and meta["box_w"] == 3 and "fetch_ms" in meta


@respx.mock
def test_seeded_request_hits_cache_second_time(client):
    route = respx.get(API_URL).mock(return_value=httpx.Response(200, json=payload()))
    a = client.fetch("easy", 3, 3, seed=7)
    b = client.fetch("easy", 3, 3, seed=7)
    assert route.call_count == 1 and a.id == b.id
    assert dict(route.calls.last.request.url.params)["seed"] == "7"


@respx.mock
@pytest.mark.parametrize(
    "body",
    [
        {"puzzle": [[None] * 9] * 8, "solution": FIXTURE_SOLUTION},  # wrong shape
        {"puzzle": payload()["puzzle"]},  # missing solution
        {"puzzle": [[10] + [None] * 8] + [[None] * 9] * 8, "solution": FIXTURE_SOLUTION},  # range
        [],
    ],
)
def test_malformed_shape_rejected(client, body):
    respx.get(API_URL).mock(return_value=httpx.Response(200, json=body))
    with pytest.raises(MalformedResponseError):
        client.fetch()


@respx.mock
def test_inconsistent_givens_and_bad_solution_rejected(client):
    p = payload()
    p["puzzle"][0][0] = 3  # duplicates the 3 at (0,... ) -> conflicts with solution/givens
    respx.get(API_URL).mock(return_value=httpx.Response(200, json=p))
    with pytest.raises(MalformedResponseError):
        client.fetch()
    bad = payload()
    bad["solution"] = [row[:] for row in FIXTURE_SOLUTION]
    bad["solution"][0][0], bad["solution"][0][1] = bad["solution"][0][1], bad["solution"][0][0]
    respx.get(API_URL).mock(return_value=httpx.Response(200, json=bad))
    with pytest.raises(MalformedResponseError, match="orientation"):
        client.fetch()


@respx.mock
@pytest.mark.parametrize("status", [400, 401, 403])
def test_client_errors_not_retried(client, status):
    route = respx.get(API_URL).mock(return_value=httpx.Response(status, json={"error": "Invalid API Key."}))
    with pytest.raises(ClientRequestError) as ei:
        client.fetch()
    assert ei.value.status == status and "Invalid API Key." in str(ei.value)
    assert route.call_count == 1


@respx.mock
def test_429_retries_then_succeeds(client):
    route = respx.get(API_URL).mock(
        side_effect=[httpx.Response(429, json={"error": "slow down"}), httpx.Response(200, json=payload())]
    )
    p = client.fetch()
    assert route.call_count == 2 and p.givens == 30
    assert client.sleeps == [0.5]


@respx.mock
def test_429_exhausted_raises_quota_error(client):
    route = respx.get(API_URL).mock(return_value=httpx.Response(429, json={"error": "monthly limit"}))
    with pytest.raises(QuotaExceededError) as ei:
        client.fetch()
    assert route.call_count == 4 and ei.value.status == 429
    assert client.sleeps == [0.5, 1.0, 2.0]


@respx.mock
def test_500_retries_then_succeeds(client):
    route = respx.get(API_URL).mock(
        side_effect=[httpx.Response(500, text="boom"), httpx.Response(503, text="boom"), httpx.Response(200, json=payload())]
    )
    assert client.fetch().givens == 30
    assert route.call_count == 3


@respx.mock
def test_500_exhausted(client):
    respx.get(API_URL).mock(return_value=httpx.Response(500, json={"error": "down"}))
    with pytest.raises(ServerError):
        client.fetch()


@respx.mock
def test_network_error_retried(client):
    route = respx.get(API_URL).mock(side_effect=[httpx.ConnectTimeout("t"), httpx.Response(200, json=payload())])
    assert client.fetch().givens == 30 and route.call_count == 2
    respx.get(API_URL).mock(side_effect=httpx.ConnectError("x"))
    with pytest.raises(NetworkError):
        client.fetch()


def test_param_validation(client):
    with pytest.raises(ConfigError):
        client.fetch("brutal")
    with pytest.raises(ConfigError):
        client.fetch("easy", 5, 3)


def test_missing_key(monkeypatch, tmp_path):
    monkeypatch.delenv("API_NINJAS_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError):
        load_api_key()
    (tmp_path / ".env").write_text("API_NINJAS_KEY=from-dotenv\n")
    assert load_api_key() == "from-dotenv"
    monkeypatch.delenv("API_NINJAS_KEY", raising=False)


def test_key_not_in_repr(client):
    assert KEY not in repr(client)


@respx.mock
def test_cache_replay_makes_no_request(client):
    route = respx.get(API_URL).mock(return_value=httpx.Response(200, json=payload()))
    p = client.fetch("medium")
    before = route.call_count
    cached = list(client.cache.iter("medium"))
    assert [c.id for c in cached] == [p.id] and cached[0].grid == FIXTURE_PUZZLE
    assert client.cache.get(p.id[:6]).id == p.id
    assert route.call_count == before


def test_load_puzzle_file_infers_box(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps(payload()))
    p = load_puzzle_file(f)
    assert (p.box_w, p.box_h) == (3, 3) and p.grid == FIXTURE_PUZZLE
