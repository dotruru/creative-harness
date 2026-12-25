"""SegMM log -> exposure rows with each viewer's history, sessions and outcome.

Follows the SegMM section of docs/framework.md:
- Every row of the log is a candidate row. There is no random-exposure flag: the recommender
  chose every video.
- History `H` of a row is every distinct video the viewer was shown at a strictly earlier
  `time_ms`, from the start of the log. `time_ms` is shared by a batch of videos and the order
  inside a batch is not recorded, so a row never has a video of its own batch in its history.
- A session ends at a gap of 30 minutes or more.
- `y` = 1 if `playing_time` >= 3000.
- A row is dropped if the viewer was already shown that video, or if `H` holds fewer than 30
  videos. Both counts are reported.
- Development viewers are fixed by a hash of the viewer id, before any outcome is read.

Column names are the ones in SegMM.md of github.com/hezy18/SegMMInterest (read 25 December
2026). `photo_id` and `playing_time` are renamed to `video_id` and `play_time_ms` on reading, so
the shared code in harness/kuairand takes the table as it is.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from harness.kuairand import loader as shared
from harness.kuairand.loader import LENGTH_BINS, MIN_HISTORY, SESSION_GAP_MS, STAY_MS  # the framework's numbers
from harness.segmm import paths

RAW_COLS = ["user_id", "time_ms", "photo_id", "duration_ms", "playing_time", "wtd_effective_view"]
LOG_COLS = ["user_id", "video_id", "time_ms", "play_time_ms", "duration_ms", "wtd_effective_view"]
DEV_VIEWERS = 1000                       # development viewers; the rest are held out
DEV_SALT = "segmm-development-v1"        # changing this changes who is held out
MIN_OTHER_VIEWER_ROWS = 5                # main analysis: the video control rests on at least this many outcomes
OTHER_VIEWER_LEVELS = (1, 5, 10, 20)

annotate = shared.annotate               # pos, lo, session, first, seen_before, depth: the same rules
viewer_arrays = shared.viewer_arrays


def read_log(path: Path | None = None) -> pd.DataFrame:
    """The interaction file as one table, sorted by viewer and time. Exact repeats of
    (viewer, video, time) are dropped."""
    log = pd.read_csv(Path(path or paths.LOG), usecols=RAW_COLS)
    log = log.rename(columns={"photo_id": "video_id", "playing_time": "play_time_ms"})[LOG_COLS]
    log = log.drop_duplicates(["user_id", "video_id", "time_ms"], keep="first")
    return log.sort_values(["user_id", "time_ms"], kind="stable").reset_index(drop=True)


def development_viewers(user_ids, n: int = DEV_VIEWERS, salt: str = DEV_SALT) -> np.ndarray:
    """The `n` viewers whose salted id hashes lowest, as a sorted array. Depends on the set of
    ids and nothing else: no row, score or outcome is read."""
    ids = np.unique(np.asarray(user_ids, dtype=np.int64))
    keys = [hashlib.sha256(f"{salt}:{int(u)}".encode()).hexdigest() for u in ids]
    order = np.argsort(np.array(keys), kind="stable")
    return np.sort(ids[order[:n]])


def exposure_rows(log: pd.DataFrame, viewers=None, min_history: int = MIN_HISTORY,
                  length_bins: int = LENGTH_BINS) -> tuple[pd.DataFrame, dict]:
    """Every row of the given viewers with its outcome and drop flags, plus the drop counts.

    `log` must come from `annotate`. `viewers` restricts the rows (history is each viewer's own,
    so nothing else changes). `watch_rank` is the secondary outcome: the rank (0 to 1] of the
    watch ratio among these rows whose video length falls in the same quantile bin."""
    n_all = len(log)
    rows = log if viewers is None else log[log["user_id"].isin(np.asarray(list(viewers)))]
    rows = rows.copy()
    rows["y"] = (rows["play_time_ms"] >= STAY_MS).astype(np.int64)
    rows["watch_ratio"] = rows["play_time_ms"] / rows["duration_ms"].clip(lower=1)
    if len(rows):
        bins = pd.qcut(rows["duration_ms"].rank(method="first"), q=min(length_bins, len(rows)), labels=False)
        rows["watch_rank"] = rows.groupby(bins)["watch_ratio"].rank(pct=True)
    else:
        rows["watch_rank"] = np.nan
    rows["drop_seen"] = rows["seen_before"]
    rows["drop_short"] = ~rows["drop_seen"] & (rows["depth"] < min_history)
    rows["keep"] = ~rows["drop_seen"] & ~rows["drop_short"]
    counts = {"rows_all_viewers": int(n_all), "rows_held_out_viewers": int(n_all - len(rows)),
              "rows": int(len(rows)), "dropped_seen_before": int(rows["drop_seen"].sum()),
              "dropped_short_history": int(rows["drop_short"].sum()), "kept": int(rows["keep"].sum())}
    return rows, counts


def other_viewer_rows(log: pd.DataFrame) -> pd.Series:
    """For each row, how many rows of the same video belong to other viewers. This is the number
    of outcomes behind the video control (the video's stay rate among other viewers)."""
    per_video = log.groupby("video_id")["user_id"].transform("size")
    per_pair = log.groupby(["user_id", "video_id"])["time_ms"].transform("size")
    return (per_video - per_pair).astype(np.int64)


def describe(log: pd.DataFrame) -> dict:
    """What the log holds, before any score exists. `log` must come from `annotate`."""
    n = max(len(log), 1)
    per_viewer = log.groupby("user_id").size()
    batch = log.groupby(["user_id", "time_ms"])["video_id"].transform("size")
    viewers_per_video = log.groupby("video_id")["user_id"].nunique()
    others = other_viewer_rows(log)
    play, dur = log["play_time_ms"].to_numpy(), log["duration_ms"].to_numpy()
    stay = play >= STAY_MS
    out = {
        "rows": int(len(log)), "viewers": int(log["user_id"].nunique()), "videos": int(log["video_id"].nunique()),
        "days": float((log["time_ms"].max() - log["time_ms"].min()) / 86_400_000) if len(log) else 0.0,
        "stay_share": float(stay.mean()) if len(log) else float("nan"),
        "zero_play_rows": int((play <= 0).sum()), "min_play_ms": int(play.min()) if len(log) else 0,
        "share_play_longer_than_video": float((play > dur).mean()) if len(log) else float("nan"),
        "duration_ms_min": int(dur.min()) if len(log) else 0, "duration_ms_max": int(dur.max()) if len(log) else 0,
        "rows_per_viewer_median": float(per_viewer.median()), "rows_per_viewer_p10": float(per_viewer.quantile(0.1)),
        "share_rows_in_shared_batch": float((batch > 1).sum() / n), "median_batch": float(batch.median()),
        "sessions": int(log.groupby("user_id")["session"].nunique().sum()),
        "sessions_per_viewer_median": float(log.groupby("user_id")["session"].nunique().median()),
        "share_videos_one_viewer": float((viewers_per_video == 1).mean()),
        "share_rows_by_other_viewers": {str(m): float((others >= m).sum() / n) for m in OTHER_VIEWER_LEVELS},
        "repeat_views": int(log["seen_before"].sum()),
        "share_rows_history_at_least_min": float((log["depth"] >= MIN_HISTORY).sum() / n),
        "median_depth": float(log["depth"].median()),
    }
    if "wtd_effective_view" in log:
        eff = log["wtd_effective_view"].to_numpy() == 1
        out["effective_view_share"] = float(eff.mean())
        out["effective_view_agrees_with_stay"] = float((eff == stay).mean())
        out["effective_view_without_stay"] = int((eff & ~stay).sum())
    return out
