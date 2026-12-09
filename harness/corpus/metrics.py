"""Creator-relative outcome for the attention corpus. This is a reach-confounded proxy, not attention.

What it measures: how a video's views and likes compare with the same creator's other videos,

    log_views_ratio = ln((views + 1) / (creator median views + 1))
    log_likes_ratio = ln((likes + 1) / (creator median likes + 1))

where the creator median is taken over their other videos (leave-one-out), each at its latest
snapshot and at least BASELINE_MIN_AGE_DAYS old, so fresh uploads with unsettled counts don't drag
it down. 0 means "typical for this creator"; +0.69 means about twice their typical count.

Why creator-relative: raw views mostly measure reach. Follower count was the strongest predictor
in every observational study that included it (Ling et al. 2021, https://arxiv.org/abs/2111.02452;
Paekivi & Karjus, where log followers had beta = 0.50 on likes), so comparing a video with its own
creator's baseline, the within-creator design those studies recommend, removes audience size and
much of the account-level variance. The attention-study notes (DATA-ACCESS.md, "Is a per-topic
corpus feasible?", and LITERATURE.md, "Pitfalls") set this as the field outcome.

Why it is still not attention:
- Views count the platform's distribution decision, not anyone's watch time. Recommender data
  is algorithmically confounded (Chaney, Stewart & Engelhardt, RecSys 2018,
  https://arxiv.org/abs/1710.11214): a high ratio can mean the algorithm pushed the video to a
  new audience, a trending sound, or paid promotion, as much as that people kept watching.
- Likes are evaluation and social signalling, a weak proxy for attention with predictors of
  their own (Paekivi & Karjus).
- Counts depend on age. Compare at a fixed age (`at_day`, ideally 7, where `settled` is True),
  never a fresh video's latest count against settled baselines.
- Watch time, completion and skips are not public for other people's videos on any platform
  (DATA-ACCESS.md, "The short answer"); only datasets that ship them, owned accounts and a
  feed lab can measure attention directly. Use this outcome to generate hypotheses and test them
  there.

`followers` (latest profile snapshot) is returned as a covariate, since within-creator ratios still
differ between large and small accounts.
"""
from __future__ import annotations

import math
from datetime import datetime
from statistics import median

from harness.corpus.store import Store, parse

BASELINE_MIN_AGE_DAYS = 3
MIN_BASELINE_VIDEOS = 3
SETTLED_DAYS = 7


def log_ratio(x: float, baseline: float) -> float:
    """ln((x + 1) / (baseline + 1)); the +1 keeps zero counts finite."""
    return math.log((x + 1) / (baseline + 1))


def _age_days(posted: datetime, at: datetime) -> float:
    return (at - posted).total_seconds() / 86400


def creator_baseline(store: Store, creator_id: str, exclude: str | None = None) -> dict | None:
    """Median views and likes over the creator's other videos, each at its latest snapshot."""
    views, likes = [], []
    for v in store.creator_videos(creator_id):
        if v["video_id"] == exclude or not v["posted_at"]:
            continue
        s = store.latest_snapshot(v["video_id"])
        if not s or s["views"] is None:
            continue
        if _age_days(parse(v["posted_at"]), parse(s["collected_at"])) < BASELINE_MIN_AGE_DAYS:
            continue
        views.append(s["views"])
        likes.append(s["likes"] or 0)
    if len(views) < MIN_BASELINE_VIDEOS:
        return None
    return {"n": len(views), "views": median(views), "likes": median(likes)}


def _snapshot(store: Store, video_id: str, posted: datetime, at_day: float | None) -> dict | None:
    snaps = store.snapshots(video_id)
    if at_day is None:
        return snaps[-1] if snaps else None
    return next((s for s in snaps if _age_days(posted, parse(s["collected_at"])) >= at_day), None)


def outcome(store: Store, video_id: str, at_day: float | None = None) -> dict | None:
    """The creator-relative outcome for one video, or None if the video, its snapshot at
    `at_day` (first snapshot at or after that age; latest if None) or a baseline of at least
    MIN_BASELINE_VIDEOS other settled videos is missing."""
    v = store.video(video_id)
    if not v or not v["posted_at"]:
        return None
    posted = parse(v["posted_at"])
    snap = _snapshot(store, video_id, posted, at_day)
    base = creator_baseline(store, v["creator_id"], exclude=video_id)
    if snap is None or snap["views"] is None or base is None:
        return None
    age = _age_days(posted, parse(snap["collected_at"]))
    profiles = store.creator_snapshots(v["creator_id"])
    return {
        "video_id": video_id, "creator_id": v["creator_id"],
        "views": snap["views"], "likes": snap["likes"], "collected_at": snap["collected_at"],
        "age_days": age, "settled": age >= SETTLED_DAYS,
        "baseline_n": base["n"], "baseline_views": base["views"], "baseline_likes": base["likes"],
        "log_views_ratio": log_ratio(snap["views"], base["views"]),
        "log_likes_ratio": log_ratio(snap["likes"] or 0, base["likes"]),
        "followers": profiles[-1]["followers"] if profiles else None,
    }
