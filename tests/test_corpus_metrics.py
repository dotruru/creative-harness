import math
from datetime import datetime, timedelta, timezone

import pytest

from harness.corpus import metrics
from harness.corpus.metrics import log_ratio, outcome
from harness.corpus.store import Store, iso

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def put(store, vid, views, likes, posted, collected=NOW, handle="fake_creator_01", topic=None):
    store.add_video({"video_id": vid, "handle": handle, "url": "u", "caption": "c", "duration_s": 30,
                     "posted_at": iso(posted)}, collected, topic=topic, query="q" if topic else None)
    store.add_snapshot(vid, collected, {"views": views, "likes": likes, "comments": 0, "shares": 0}, "creator_feed")


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "data")
    for i, (v, l) in enumerate([(1000, 100), (2000, 150), (3000, 300), (99, 9)]):
        put(s, f"b{i}", v, l, T0 + timedelta(days=i))
    return s


def test_log_ratio_is_zero_at_the_median_and_smoothed_at_zero():
    assert log_ratio(500, 500) == 0
    assert log_ratio(9999, 999) == pytest.approx(math.log(10))
    assert log_ratio(0, 0) == 0


def test_outcome_is_relative_to_the_creators_other_videos(store):
    put(store, "focal", 20000, 2000, NOW - timedelta(days=10), topic="food")
    o = outcome(store, "focal")
    # baseline = medians of b0..b3: views (99, 1000, 2000, 3000) -> 1500, likes (9, 100, 150, 300) -> 125
    assert o["baseline_n"] == 4 and o["baseline_views"] == 1500 and o["baseline_likes"] == 125
    assert o["log_views_ratio"] == pytest.approx(math.log(20001 / 1501))
    assert o["log_likes_ratio"] == pytest.approx(math.log(2001 / 126))


def test_the_focal_video_is_left_out_of_its_own_baseline(store):
    o = outcome(store, "b0")
    assert o["baseline_n"] == 3 and o["baseline_views"] == 2000


def test_no_outcome_without_enough_baseline_videos(tmp_path):
    s = Store(tmp_path / "d")
    put(s, "a", 10, 1, T0)
    put(s, "b", 20, 2, T0)
    assert outcome(s, "a") is None


def test_baseline_skips_videos_too_young_to_have_settled(store):
    put(store, "young", 5, 0, NOW - timedelta(hours=6))
    put(store, "focal", 1500, 125, NOW - timedelta(days=10), topic="food")
    assert outcome(store, "focal")["baseline_n"] == 4


def test_at_day_uses_the_first_snapshot_at_or_after_that_age(store):
    posted = NOW - timedelta(days=10)
    put(store, "focal", 300, 30, posted, collected=posted + timedelta(days=1), topic="food")
    store.add_snapshot("focal", posted + timedelta(days=3, hours=2), {"views": 900, "likes": 90}, "creator_feed")
    store.add_snapshot("focal", posted + timedelta(days=7, hours=5), {"views": 1500, "likes": 125}, "creator_feed")
    d3 = outcome(store, "focal", at_day=3)
    assert d3["views"] == 900 and d3["age_days"] == pytest.approx(3 + 2 / 24) and not d3["settled"]
    d7 = outcome(store, "focal", at_day=7)
    assert d7["views"] == 1500 and d7["settled"] and d7["log_views_ratio"] == 0
    assert outcome(store, "focal", at_day=10) is None


def test_outcome_carries_followers_as_a_covariate(store):
    put(store, "focal", 1500, 125, NOW - timedelta(days=10), topic="food")
    cid = store.creator_id("fake_creator_01")
    store.add_creator_snapshot(cid, NOW, {"followers": 4321})
    assert outcome(store, "focal")["followers"] == 4321


def test_docstring_says_it_is_a_reach_confounded_proxy():
    doc = metrics.__doc__.lower()
    assert "proxy" in doc and "not attention" in doc and "reach" in doc
