import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from harness.corpus.store import Store, iso

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def video(vid="v1", handle="fake_creator_01", posted=T0, duration=30):
    return {"video_id": vid, "platform": "tiktok", "handle": handle, "caption": "hi",
            "duration_s": duration, "posted_at": iso(posted)}


def counts(views=100, likes=10, comments=1, shares=0):
    return {"views": views, "likes": likes, "comments": comments, "shares": shares}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


def test_video_is_stored_once_and_linked_to_each_topic(store):
    assert store.add_video(video(), T0, topic="food", query="easy recipe") is True
    assert store.add_video(video(), T0, topic="food", query="easy recipe") is False
    assert store.add_video(video(), T0, topic="fitness", query="home workout") is False
    assert [v["video_id"] for v in store.videos()] == ["v1"]
    assert store.topics_for("v1") == {"food", "fitness"}


def test_snapshots_append_in_time_order_and_dedupe_same_moment(store):
    store.add_video(video(), T0, topic="food", query="q")
    store.add_snapshot("v1", T0 + timedelta(days=3), counts(views=900), source="creator_feed")
    store.add_snapshot("v1", T0 + timedelta(days=1), counts(views=500), source="creator_feed")
    store.add_snapshot("v1", T0 + timedelta(days=1), counts(views=999), source="creator_feed")
    snaps = store.snapshots("v1")
    assert [s["views"] for s in snaps] == [500, 900]
    assert snaps[0]["collected_at"] == iso(T0 + timedelta(days=1))


def test_handles_are_pseudonymised_with_a_persistent_salt(tmp_path):
    a = Store(tmp_path / "data")
    a.add_video(video(), T0, topic="food", query="q")
    cid = a.videos()[0]["creator_id"]
    assert cid != "fake_creator_01" and "fake_creator" not in cid
    assert Store(tmp_path / "data").creator_id("fake_creator_01") == cid
    assert Store(tmp_path / "other").creator_id("fake_creator_01") != cid
    assert a.handle(cid) == "fake_creator_01"


def test_only_the_creators_table_holds_the_handle(store):
    store.add_video(video(), T0, topic="food", query="q")
    store.add_snapshot("v1", T0, counts(), source="search")
    db = sqlite3.connect(store.db_path)
    for table in ("videos", "video_topics", "snapshots", "creator_snapshots", "fetches", "audience_items"):
        assert "fake_creator_01" not in str(db.execute(f"select * from {table}").fetchall())


def test_due_rechecks_follow_day_1_3_7_and_stop_after_a_feed_fetch(store):
    store.add_video(video(posted=T0), T0, topic="food", query="q")
    cid = store.creator_id("fake_creator_01")
    assert store.due_rechecks(T0 + timedelta(hours=12)) == {}
    assert store.due_rechecks(T0 + timedelta(days=1, hours=1)) == {cid: 1}
    store.add_snapshot("v1", T0 + timedelta(days=1, hours=1), counts(), source="creator_feed")
    assert store.due_rechecks(T0 + timedelta(days=2)) == {}
    assert store.due_rechecks(T0 + timedelta(days=3, hours=1)) == {cid: 3}
    # the feed was fetched after day 3 but no longer listed the video: not due again until day 7
    store.record_fetch(cid, "videos", T0 + timedelta(days=3, hours=2), ok=True)
    assert store.due_rechecks(T0 + timedelta(days=4)) == {}
    assert store.due_rechecks(T0 + timedelta(days=8)) == {cid: 7}


def test_creators_needing_a_baseline(store):
    store.add_video(video("v1", "fake_creator_01"), T0, topic="food", query="q")
    store.add_video(video("v2", "fake_creator_02"), T0, topic="food", query="q")
    store.add_video(video("v3", "fake_creator_03"), T0, topic="fitness", query="q")
    store.record_fetch(store.creator_id("fake_creator_01"), "videos", T0, ok=True)
    assert store.creators_needing_baseline("food") == [store.creator_id("fake_creator_02")]


def test_creator_snapshots_keep_follower_history(store):
    store.add_video(video(), T0, topic="food", query="q")
    cid = store.creator_id("fake_creator_01")
    store.add_creator_snapshot(cid, T0, {"followers": 10, "following": 1, "posts": 5, "total_likes": 50,
                                         "verified": False})
    store.add_creator_snapshot(cid, T0 + timedelta(days=7), {"followers": 20, "following": 1, "posts": 6,
                                                             "total_likes": 70, "verified": False})
    assert [s["followers"] for s in store.creator_snapshots(cid)] == [10, 20]


def test_forget_removes_a_creator_and_blocks_recollection(store):
    store.add_video(video("v1"), T0, topic="food", query="q")
    store.add_snapshot("v1", T0, counts(), source="search")
    store.add_video(video("v9", "fake_creator_09"), T0, topic="food", query="q")
    assert store.forget("@fake_creator_01") == 1
    assert [v["video_id"] for v in store.videos()] == ["v9"]
    assert store.snapshots("v1") == []
    assert store.add_video(video("v2"), T0, topic="food", query="q") is False
    assert store.videos(topic="food")[0]["video_id"] == "v9"


def test_status_counts_per_topic(store):
    store.add_video(video("v1", "fake_creator_01"), T0, topic="food", query="q")
    store.add_video(video("v2", "fake_creator_01"), T0, topic="food", query="q2")
    store.add_video(video("v3", "fake_creator_02"), T0, topic="food", query="q")
    store.add_snapshot("v1", T0, counts(), source="search")
    store.record_fetch(store.creator_id("fake_creator_01"), "videos", T0, ok=True)
    s = store.status()["food"]
    assert s == {"videos": 3, "creators": 2, "creators_with_baseline": 1, "snapshots": 1}


def test_no_page_urls_are_stored_but_they_can_be_rebuilt(store):
    store.add_video(dict(video("7717300000000000001"), url="https://www.tiktok.com/@fake_creator_01/video/x"), T0)
    cols = [r[1] for r in store.db.execute("pragma table_info(videos)")]
    assert "url" not in cols and "embed_id" in cols
    assert store.page_url("7717300000000000001") == \
        "https://www.tiktok.com/@fake_creator_01/video/7717300000000000001"


def test_audience_items_are_kept_apart_from_search_items(store):
    store.add_video(video("s1"), T0, topic="food", query="q")
    assert store.add_audience_item(video("a1", "fake_creator_07"), segment="food_18_24", batch="seed-1",
                                   imported_at=T0, submitted_at=None) is True
    assert store.add_audience_item(video("a1", "fake_creator_07"), segment="food_18_24", batch="seed-1",
                                   imported_at=T0, submitted_at=None) is False
    assert [v["video_id"] for v in store.videos(topic="food")] == ["s1"]
    assert [v["video_id"] for v in store.audience_videos("food_18_24")] == ["a1"]
    assert store.video("a1")["first_source"] == "audience_feed"
    assert "food_18_24" not in store.status()
    assert store.audience_status() == {"food_18_24": {"items": 1, "creators": 1}}
