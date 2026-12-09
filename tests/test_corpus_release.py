import csv
from datetime import datetime, timedelta, timezone

from harness.corpus.release import write_release
from harness.corpus.store import Store, iso

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def test_release_holds_video_ids_but_no_handles_urls_or_captions(tmp_path):
    s = Store(tmp_path / "data")
    v = {"video_id": "7717300000000000001", "handle": "fake_creator_01", "caption": "secret caption @friend",
         "duration_s": 30, "posted_at": iso(T0)}
    s.add_video(v, T0, topic="food", query="easy recipe")
    s.add_snapshot(v["video_id"], T0 + timedelta(days=1), {"views": 10, "likes": 1}, "creator_feed")
    s.add_audience_item(dict(v, video_id="7717300000000000002"), segment="food_18_24", batch="b",
                        imported_at=T0, submitted_at=None)
    out = write_release(s, tmp_path / "release")
    text = "".join(p.read_text() for p in out)
    for banned in ("fake_creator_01", "tiktok.com", "secret caption", "@friend"):
        assert banned not in text
    videos = list(csv.DictReader((tmp_path / "release" / "videos.csv").open()))
    assert {r["video_id"] for r in videos} == {"7717300000000000001", "7717300000000000002"}
    row = next(r for r in videos if r["video_id"] == "7717300000000000001")
    assert row["topics"] == "food" and row["source"] == "search" and row["creator_key"]
    snaps = list(csv.DictReader((tmp_path / "release" / "snapshots.csv").open()))
    assert snaps[0]["views"] == "10"
