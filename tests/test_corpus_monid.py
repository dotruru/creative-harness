import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from harness.corpus import monid
from harness.corpus.monid import CallLedger, CallLimit, MonidClient, MonidError, NotFound

FIX = Path(monid.__file__).parent / "fixtures"
NOW = datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc)


def fixture(name: str) -> dict:
    return json.loads((FIX / name).read_text())


class FakeHttp:
    """Scripted stand-in for monid._http: pops one reply per request and records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[tuple[str, str, dict | None]] = []

    def __call__(self, method, url, key, payload=None, timeout=None):
        self.requests.append((method, url, payload))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def runs(self):
        return [r for r in self.requests if r[1].endswith("/v1/run")]


@pytest.fixture
def ledger(tmp_path):
    return CallLedger(tmp_path / "calls.jsonl")


def client(ledger, budget=10):
    return MonidClient(ledger, budget=budget, key="test-key-not-real", now=lambda: NOW)


def test_payload_is_free_provider_with_max_cost_zero(monkeypatch, ledger):
    http = FakeHttp((200, fixture("tiktok_profile.json")))
    monkeypatch.setattr(monid, "_http", http)
    out = client(ledger).run("/free/tiktok/profile", {"handle": "fake_creator_01"})
    assert out["followers"] == 48200
    payload = http.runs()[0][2]
    assert payload == {"provider": "sft", "endpoint": "/free/tiktok/profile",
                       "input": {"body": {"handle": "fake_creator_01"}}, "maxCost": 0}


def test_checks_output_not_status_and_retries_a_completed_null(monkeypatch, ledger):
    http = FakeHttp((200, fixture("run_completed_null_output.json")), (200, fixture("tiktok_search.json")))
    monkeypatch.setattr(monid, "_http", http)
    c = client(ledger)
    out = c.run("/free/tiktok/search", {"query": "x"})
    assert len(out["videos"]) == 20
    assert c.calls_made == 2 and len(http.runs()) == 2


def test_completed_null_every_time_raises_after_three_attempts(monkeypatch, ledger):
    bad = fixture("run_completed_null_output.json")
    monkeypatch.setattr(monid, "_http", FakeHttp((200, bad), (200, bad), (200, bad)))
    c = client(ledger)
    with pytest.raises(MonidError, match="no output"):
        c.run("/free/tiktok/search", {"query": "x"})
    assert c.calls_made == 3


def test_provider_404_is_not_found_and_not_retried(monkeypatch, ledger):
    http = FakeHttp((200, fixture("run_not_found.json")))
    monkeypatch.setattr(monid, "_http", http)
    c = client(ledger)
    with pytest.raises(NotFound):
        c.run("/free/tiktok/videos", {"handle": "gone"})
    assert c.calls_made == 1


def test_http_429_stops_without_retry(monkeypatch, ledger):
    http = FakeHttp((429, {"error": "rate limited"}))
    monkeypatch.setattr(monid, "_http", http)
    with pytest.raises(CallLimit):
        client(ledger).run("/free/tiktok/search", {"query": "x"})
    assert len(http.runs()) == 1


def test_run_budget_is_checked_before_the_call(monkeypatch, ledger):
    http = FakeHttp((200, fixture("tiktok_profile.json")))
    monkeypatch.setattr(monid, "_http", http)
    c = client(ledger, budget=1)
    c.run("/free/tiktok/profile", {"handle": "a"})
    with pytest.raises(CallLimit, match="budget"):
        c.run("/free/tiktok/profile", {"handle": "b"})
    assert len(http.runs()) == 1 and c.remaining == 0


def test_hourly_cap_blocks_the_51st_call_in_an_hour(monkeypatch, ledger):
    for i in range(50):
        ledger.record("/free/tiktok/search", t=NOW - timedelta(minutes=59) + timedelta(seconds=i))
    monkeypatch.setattr(monid, "_http", FakeHttp())
    with pytest.raises(CallLimit, match="hour"):
        client(ledger).run("/free/tiktok/search", {"query": "x"})


def test_daily_cap_counts_the_utc_day_only(ledger):
    for _ in range(200):
        ledger.record("/free/tiktok/search", t=NOW - timedelta(days=1))
    ledger.check(NOW)  # yesterday's calls don't count
    for _ in range(200):
        ledger.record("/free/tiktok/search", t=NOW.replace(hour=1))
    assert ledger.used(NOW) == (0, 200)
    with pytest.raises(CallLimit, match="day"):
        ledger.check(NOW)


def test_ledger_persists_across_instances(tmp_path):
    CallLedger(tmp_path / "c.jsonl").record("/free/tiktok/profile", t=NOW)
    assert CallLedger(tmp_path / "c.jsonl").used(NOW) == (1, 1)


def test_timeout_recovers_the_run_from_the_runs_list_without_a_new_call(monkeypatch, ledger):
    done = fixture("tiktok_profile.json")
    listing = {"items": [{"runId": done["runId"], "endpoint": "/free/tiktok/profile", "status": "COMPLETED",
                          "createdAt": NOW.isoformat().replace("+00:00", "Z")}], "cursor": None}
    http = FakeHttp(TimeoutError("read timed out"), (200, listing), (200, done))
    monkeypatch.setattr(monid, "_http", http)
    c = client(ledger)
    assert c.run("/free/tiktok/profile", {"handle": "fake_creator_01"})["followers"] == 48200
    assert c.calls_made == 1 and len(http.runs()) == 1


def test_polls_an_unfinished_run_until_output_arrives(monkeypatch, ledger):
    done = fixture("tiktok_profile.json")
    pending = dict(done, status="RUNNING", output=None, completedAt=None)
    http = FakeHttp((200, pending), (200, pending), (200, done))
    monkeypatch.setattr(monid, "_http", http)
    assert client(ledger).run("/free/tiktok/profile", {"handle": "a"})["followers"] == 48200
    assert http.requests[1][1].endswith(f"/v1/runs/{done['runId']}")


def test_inspect_is_free_and_not_counted(monkeypatch, ledger):
    monkeypatch.setattr(monid, "_http", FakeHttp((200, fixture("inspect_tiktok_search.json"))))
    c = client(ledger)
    schema = c.inspect("/free/tiktok/search")
    assert "date-posted" in schema["input"]["body"]["properties"]["sortBy"]["enum"]
    assert c.calls_made == 0 and ledger.used(NOW) == (0, 0)


def test_sync_usage_merges_server_runs_once(monkeypatch, ledger):
    def item(i, minutes_ago, endpoint="/free/x/search"):
        t = (NOW - timedelta(minutes=minutes_ago)).isoformat().replace("+00:00", "Z")
        return {"runId": f"R{i}", "endpoint": endpoint, "createdAt": t, "caller": "someone", "owner": "someone"}

    page1 = {"items": [item(1, 5), item(2, 30)], "cursor": "next"}
    page2 = {"items": [item(3, 200), item(4, 60 * 24)], "cursor": "more"}  # item 4 is yesterday: stop paging
    monkeypatch.setattr(monid, "_http", FakeHttp((200, page1), (200, page2), (200, page1), (200, page2)))
    c = client(ledger)
    assert c.sync_usage() == 3
    assert c.sync_usage() == 0
    assert ledger.used(NOW) == (2, 3)
    assert "someone" not in ledger.path.read_text()


def test_key_from_environment_first(monkeypatch):
    monkeypatch.setenv("MONID_API_KEY", "env-key")
    monkeypatch.setattr(monid, "_keychain", lambda: pytest.fail("keychain read when env is set"))
    assert monid.api_key() == "env-key"


def test_key_falls_back_to_keychain(monkeypatch):
    monkeypatch.delenv("MONID_API_KEY", raising=False)
    monkeypatch.setattr(monid, "_keychain", lambda: "chain-key")
    assert monid.api_key() == "chain-key"


def test_key_never_reaches_the_ledger_or_errors(monkeypatch, ledger):
    bad = fixture("run_completed_null_output.json")
    monkeypatch.setattr(monid, "_http", FakeHttp((200, bad), (200, bad), (200, bad)))
    with pytest.raises(MonidError) as e:
        client(ledger).run("/free/tiktok/search", {"query": "x"})
    assert "test-key-not-real" not in str(e.value)
    assert "test-key-not-real" not in ledger.path.read_text()


def test_fake_mode_serves_fixtures_without_http(fake_env, ledger):
    c = MonidClient(ledger, budget=5, now=lambda: NOW)
    a = c.run("/free/tiktok/search", {"query": "skincare routine", "sortBy": "date-posted"})
    b = c.run("/free/tiktok/search", {"query": "skincare routine", "sortBy": "date-posted"})
    other = c.run("/free/tiktok/search", {"query": "budget tips"})
    assert a == b and a["query"] == "skincare routine" and len(a["videos"]) == 20
    assert {v["id"] for v in a["videos"]}.isdisjoint({v["id"] for v in other["videos"]})
    feed = c.run("/free/tiktok/videos", {"handle": "fake_creator_03"})
    assert {v["author"]["handle"] for v in feed["videos"]} == {"fake_creator_03"}
    assert c.run("/free/tiktok/profile", {"handle": "fake_creator_03"})["handle"] == "fake_creator_03"
    assert c.calls_made == 5


def test_fixtures_hold_no_keys_or_account_ids():
    pattern = re.compile(r"Bearer\s+(?!<API_KEY>)\S|API_KEY#|user_[0-9A-Za-z]{10,}|\"(caller|owner)\"")
    for p in FIX.glob("*.json"):
        assert not pattern.search(p.read_text()), p.name
