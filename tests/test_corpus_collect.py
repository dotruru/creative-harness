from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from harness.corpus import collect as C
from harness.corpus.monid import CallLedger, MonidClient, NotFound
from harness.corpus.store import Store, iso

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc)


class Spy(MonidClient):
    """The fake-mode client, recording every run and able to fail chosen handles with NotFound."""

    def __init__(self, ledger, budget, missing=()):
        super().__init__(ledger, budget=budget, now=lambda: NOW, fake=True)
        self.log: list[tuple[str, dict]] = []
        self.missing = set(missing)

    def run(self, endpoint, body):
        self.log.append((endpoint, body))
        if body.get("handle") in self.missing:
            self._reserve(endpoint)
            raise NotFound(endpoint)
        return super().run(endpoint, body)


@pytest.fixture
def icps():
    return C.load_icps(ROOT / "corpus" / "icps.yaml")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


@pytest.fixture
def ledger(tmp_path):
    return CallLedger(tmp_path / "calls.jsonl")


def test_starter_config_has_five_icps_collected_newest_first(icps):
    assert set(icps) == {"skincare", "devtools", "fitness", "personal_finance", "food"}
    for icp in icps.values():
        assert len(icp.queries) >= 3
        assert icp.sort_by == "date-posted" and icp.max_duration_s == 90


def test_searches_ask_for_newest_first_in_a_rolling_window(fake_env, icps, store, ledger):
    spy = Spy(ledger, budget=5)
    C.collect(store, spy, [icps["food"]], now=lambda: NOW)
    endpoint, body = spy.log[0]
    assert endpoint == "/free/tiktok/search"
    assert body == {"query": "easy recipe", "sortBy": "date-posted", "postedWithin": "this-week", "limit": 20}
    assert all(b.get("sortBy") != "most-liked" for _, b in spy.log)


def test_collect_stays_in_budget_and_fills_every_icp(fake_env, icps, store, ledger):
    spy = Spy(ledger, budget=40)
    report = C.collect(store, spy, list(icps.values()), now=lambda: NOW)
    assert spy.calls_made <= 40 and report["calls"] == spy.calls_made
    searches = [b["query"] for e, b in spy.log if e == "/free/tiktok/search"]
    per_icp = {name: sum(q in icp.queries for q in searches) for name, icp in icps.items()}
    assert len(set(per_icp.values())) == 1 and min(per_icp.values()) >= 1  # whole rounds only
    status = store.status()
    assert set(status) == set(icps) and all(s["videos"] > 0 for s in status.values())
    assert sum(r["creators_baselined"] for r in report["icps"].values()) >= 1


def test_long_videos_are_skipped(fake_env, icps, store, ledger):
    report = C.collect(store, Spy(ledger, budget=1), [icps["food"]], now=lambda: NOW)
    assert report["icps"]["food"]["skipped_long"] > 0
    assert all(v["duration_s"] <= 90 for v in store.videos(icp="food"))


def test_each_search_hit_gets_a_snapshot_with_collected_at(fake_env, icps, store, ledger):
    C.collect(store, Spy(ledger, budget=1), [icps["food"]], now=lambda: NOW)
    v = store.videos(icp="food")[0]
    s = store.snapshots(v["video_id"])
    assert len(s) == 1 and s[0]["source"] == "search" and s[0]["collected_at"] == iso(NOW)


def test_creators_get_a_feed_baseline_and_a_profile(fake_env, icps, store, ledger):
    C.collect(store, Spy(ledger, budget=4), [icps["food"]], now=lambda: NOW)
    baselined = [c for c in {v["creator_id"] for v in store.videos(icp="food")}
                 if store.last_fetch(c, "videos")]
    assert baselined
    cid = baselined[0]
    assert len(store.creator_videos(cid)) > 1
    assert store.creator_snapshots(cid)[0]["followers"] > 0


def test_a_second_run_does_not_refetch_baselined_creators(fake_env, icps, store, ledger):
    first = Spy(ledger, budget=5)
    C.collect(store, first, [icps["food"]], now=lambda: NOW)
    done = {b["handle"] for e, b in first.log if e == "/free/tiktok/videos"}
    second = Spy(ledger, budget=5)
    C.collect(store, second, [icps["food"]], now=lambda: NOW)
    again = {b["handle"] for e, b in second.log if e == "/free/tiktok/videos"}
    assert done and not (done & again)


def test_missing_creators_are_recorded_and_not_retried(fake_env, icps, store, ledger):
    C.collect(store, Spy(ledger, budget=1), [icps["food"]], now=lambda: NOW)
    cid = store.creators_needing_baseline("food")[0]
    handle = store.handle(cid)
    C.collect(store, Spy(ledger, budget=1, missing={handle}), [icps["food"]], now=lambda: NOW,
              max_queries=0)
    assert store.last_fetch(cid, "videos") and cid not in store.creators_needing_baseline("food")


def test_due_rechecks_run_before_new_searches(fake_env, icps, store, ledger):
    store.add_video({"video_id": "old1", "handle": "fake_creator_05", "url": "u", "caption": "c",
                     "duration_s": 20, "posted_at": iso(NOW - timedelta(days=3, hours=4))},
                    NOW - timedelta(days=3), icp="food", query="easy recipe")
    spy = Spy(ledger, budget=8)
    report = C.collect(store, spy, [icps["food"]], now=lambda: NOW)
    assert spy.log[0] == ("/free/tiktok/videos", {"handle": "fake_creator_05", "limit": 10})
    assert report["rechecks"] == 1


def test_hitting_a_cap_stops_cleanly_with_a_reason(fake_env, icps, store, tmp_path):
    full = CallLedger(tmp_path / "full.jsonl", hourly=2)
    report = C.collect(store, Spy(full, budget=10), list(icps.values()), now=lambda: NOW)
    assert report["calls"] == 2 and "hourly" in report["stopped"]
