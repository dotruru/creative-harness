"""The public release of the corpus: video ids, pseudonymous creator keys, timings and counts only.

No handles, page URLs or captions (captions can name people and @-mention them). A TikTok video id
still resolves publicly to its page and creator, which PRIVACY.md states; creators who opt out are
deleted from the store and so drop out of every later release. Video files are never released.
"""
from __future__ import annotations

import csv
from pathlib import Path

from harness.corpus.store import Store

VIDEO_COLUMNS = ["video_id", "platform", "creator_key", "source", "topics", "segments", "duration_s",
                 "posted_at", "collected_at"]
SNAPSHOT_COLUMNS = ["video_id", "collected_at", "views", "likes", "comments", "shares", "source"]


def write_release(store: Store, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = store.db
    topics = {}
    for r in db.execute("select video_id, group_concat(distinct topic) t from video_topics group by video_id"):
        topics[r["video_id"]] = ";".join(sorted(r["t"].split(",")))
    segments = {}
    for r in db.execute("select video_id, group_concat(distinct segment) s from audience_items group by video_id"):
        segments[r["video_id"]] = ";".join(sorted(r["s"].split(",")))
    vpath, spath = out_dir / "videos.csv", out_dir / "snapshots.csv"
    with vpath.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(VIDEO_COLUMNS)
        for v in db.execute("select * from videos order by video_id"):
            w.writerow([v["video_id"], v["platform"], v["creator_id"], v["first_source"],
                        topics.get(v["video_id"], ""), segments.get(v["video_id"], ""), v["duration_s"],
                        v["posted_at"], v["collected_at"]])
    with spath.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SNAPSHOT_COLUMNS)
        for s in db.execute("select * from snapshots order by video_id, collected_at"):
            w.writerow([s[c] for c in SNAPSHOT_COLUMNS])
    return [vpath, spath]
