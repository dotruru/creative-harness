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
def topics():
    return C.load_topics(ROOT / "corpus" / "topics.yaml")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


@pytest.fixture
def ledger(tmp_path):
    return CallLedger(tmp_path / "calls.jsonl")


def test_starter_config_has_five_topics_collected_newest_first(topics):
    assert set(topics) == {"skincare", "devtools", "fitness", "personal_finance", "food"}
    for topic in topics.values():
        assert len(topic.queries) >= 3
        assert topic.sort_by == "date-posted" and topic.max_duration_s == 90
    # wave 1 centres on food: it is sampled deeper than the other topics
    assert topics["food"].weight >= 3 and len(topics["food"].queries) >= 12
    assert all(t.weight == 1 for n, t in topics.items() if n != "food")


def test_searches_ask_for_newest_first_in_a_rolling_window(fake_env, topics, store, ledger):
    spy = Spy(ledger, budget=5)
    C.collect(store, spy, [topics["food"]], now=lambda: NOW)
    endpoint, body = spy.log[0]
    assert endpoint == "/free/tiktok/search"
    assert body == {"query": "easy recipe", "sortBy": "date-posted", "postedWithin": "this-week", "limit": 20}
    assert all(b.get("sortBy") != "most-liked" for _, b in spy.log)


def test_collect_stays_in_budget_and_fills_every_topic(fake_env, topics, store, ledger):
    spy = Spy(ledger, budget=40)
    report = C.collect(store, spy, list(topics.values()), now=lambda: NOW)
    assert spy.calls_made <= 40 and report["calls"] == spy.calls_made
    searches = [b["query"] for e, b in spy.log if e == "/free/tiktok/search"]
    per_topic = {name: sum(q in topic.queries for q in searches) for name, topic in topics.items()}
    # whole rounds only, each topic running `weight` queries per round
    assert len({per_topic[n] // topics[n].weight for n in topics}) == 1 and min(per_topic.values()) >= 1
    assert per_topic["food"] == topics["food"].weight * per_topic["skincare"]
    status = store.status()
    assert set(status) == set(topics) and all(s["videos"] > 0 for s in status.values())
    assert sum(r["creators_baselined"] for r in report["topics"].values()) >= 1


def test_long_videos_are_skipped(fake_env, topics, store, ledger):
    report = C.collect(store, Spy(ledger, budget=1), [topics["food"]], now=lambda: NOW)
    assert report["topics"]["food"]["skipped_long"] > 0
    assert all(v["duration_s"] <= 90 for v in store.videos(topic="food"))


def test_each_search_hit_gets_a_snapshot_with_collected_at(fake_env, topics, store, ledger):
    C.collect(store, Spy(ledger, budget=1), [topics["food"]], now=lambda: NOW)
    v = store.videos(topic="food")[0]
    s = store.snapshots(v["video_id"])
    assert len(s) == 1 and s[0]["source"] == "search" and s[0]["collected_at"] == iso(NOW)


def test_creators_get_a_feed_baseline_and_a_profile(fake_env, topics, store, ledger):
    C.collect(store, Spy(ledger, budget=4), [topics["food"]], now=lambda: NOW)
    baselined = [c for c in {v["creator_id"] for v in store.videos(topic="food")}
                 if store.last_fetch(c, "videos")]
    assert baselined
    cid = baselined[0]
    assert len(store.creator_videos(cid)) > 1
    assert store.creator_snapshots(cid)[0]["followers"] > 0


def test_a_second_run_does_not_refetch_baselined_creators(fake_env, topics, store, ledger):
    first = Spy(ledger, budget=5)
    C.collect(store, first, [topics["food"]], now=lambda: NOW)
    done = {b["handle"] for e, b in first.log if e == "/free/tiktok/videos"}
    second = Spy(ledger, budget=5)
    C.collect(store, second, [topics["food"]], now=lambda: NOW)
    again = {b["handle"] for e, b in second.log if e == "/free/tiktok/videos"}
    assert done and not (done & again)


def test_missing_creators_are_recorded_and_not_retried(fake_env, topics, store, ledger):
    C.collect(store, Spy(ledger, budget=1), [topics["food"]], now=lambda: NOW)
    cid = store.creators_needing_baseline("food")[0]
    handle = store.handle(cid)
    C.collect(store, Spy(ledger, budget=1, missing={handle}), [topics["food"]], now=lambda: NOW,
              max_rounds=0)
    assert store.last_fetch(cid, "videos") and cid not in store.creators_needing_baseline("food")


def test_due_rechecks_run_before_new_searches(fake_env, topics, store, ledger):
    store.add_video({"video_id": "old1", "handle": "fake_creator_05", "url": "u", "caption": "c",
                     "duration_s": 20, "posted_at": iso(NOW - timedelta(days=3, hours=4))},
                    NOW - timedelta(days=3), topic="food", query="easy recipe")
    spy = Spy(ledger, budget=8)
    report = C.collect(store, spy, [topics["food"]], now=lambda: NOW)
    assert spy.log[0] == ("/free/tiktok/videos", {"handle": "fake_creator_05", "limit": 10})
    assert report["rechecks"] == 1


def test_hitting_a_cap_stops_cleanly_with_a_reason(fake_env, topics, store, tmp_path):
    full = CallLedger(tmp_path / "full.jsonl", hourly=2)
    report = C.collect(store, Spy(full, budget=10), list(topics.values()), now=lambda: NOW)
    assert report["calls"] == 2 and "hourly" in report["stopped"]


def test_food_gets_more_creators_than_any_other_topic(fake_env, topics, store, ledger):
    report = C.collect(store, Spy(ledger, budget=40), list(topics.values()), now=lambda: NOW)
    food = report["topics"]["food"]["creators_baselined"]
    assert all(food > r["creators_baselined"] for n, r in report["topics"].items() if n != "food")


def test_every_item_carries_creator_time_and_embed_ids(fake_env, topics, store, ledger):
    C.collect(store, Spy(ledger, budget=6), [topics["food"]], now=lambda: NOW)
    for v in store.videos():
        assert v["creator_id"] and v["collected_at"] == iso(NOW) and v["posted_at"]
        assert v["embed_id"] == v["video_id"] and v["video_id"].isdigit()
        assert v["first_source"] in {"search", "creator_feed"}
