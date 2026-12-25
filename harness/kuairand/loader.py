"""KuaiRand logs -> random-exposure rows with each viewer's history, sessions and outcome.

Follows "Setup" in docs/framework.md:
- History `H` of a row is every distinct video the viewer was shown strictly before it, from the
  first log day. Standard and random logs are merged; an earlier random video is part of history.
- A session ends at a gap of 30 minutes or more (the logs carry no session id).
- `y` = 1 if `play_time_ms` >= 3000.
- A random row is dropped if the viewer was already shown that video, or if `H` holds fewer than
  30 videos. Both counts are reported.

Column names are the ones on https://kuairand.com/ (read 22 December 2026).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from harness.kuairand import paths

STAY_MS = 3000
SESSION_GAP_MS = 30 * 60 * 1000
MIN_HISTORY = 30
LENGTH_BINS = 10  # videos of "similar length" for the secondary outcome: deciles of duration
LOG_COLS = ["user_id", "video_id", "time_ms", "is_click", "play_time_ms", "duration_ms", "is_rand", "tab"]

# Screen rule for Gate 0 (docs/framework.md, change 3). On the full-screen feed a video plays
# without a tap, so untapped rows (`is_click` = 0) show play time; on the two-column grid a video
# plays only after a tap, so they do not. The first rule, fixed before the data was opened, asked
# `is_click` to equal the dataset page's valid-play formula in 99% of a tab's rows; no tab with
# random rows met it. This rule was set after seeing the tab table of the development viewers.
# It uses play time per tab and no score. The agreement with the valid-play formula is still
# reported.
FULL_SCREEN_MIN_UNTAPPED_PLAY = 0.90   # a tab is full-screen when at least this share of untapped rows show play time
GRID_MAX_UNTAPPED_PLAY = 0.05          # and a grid when at most this share do
CLEAN_MAX_MIXED_SHARE = 0.05           # share of random rows allowed in tabs that fit neither


def read_logs(data_dir: Path | None = None, files: list[str] | None = None) -> pd.DataFrame:
    """The three log files as one table, sorted by viewer and time. Exact repeats of
    (viewer, video, time) are dropped."""
    data_dir = Path(data_dir or paths.DATA_1K)
    frames = [pd.read_csv(data_dir / f, usecols=LOG_COLS) for f in (files or paths.LOG_FILES)]
    log = pd.concat(frames, ignore_index=True)[LOG_COLS]
    log = log.drop_duplicates(["user_id", "video_id", "time_ms"], keep="first")
    return log.sort_values(["user_id", "time_ms"], kind="stable").reset_index(drop=True)


def annotate(log: pd.DataFrame, gap_ms: int = SESSION_GAP_MS) -> pd.DataFrame:
    """Adds, per exposure: `pos` (place in the viewer's sequence), `lo` (place of the first
    exposure at the same millisecond: everything before `lo` is strictly earlier), `session`,
    `session_start` (place of the session's first row), `first` (first showing of this video to
    this viewer), `seen_before` (shown at a strictly earlier time) and `depth` (distinct videos
    shown strictly earlier)."""
    log = log.copy()
    g = log.groupby("user_id", sort=False)
    log["pos"] = g.cumcount()
    gap = g["time_ms"].diff()
    log["session"] = (gap >= gap_ms).astype(np.int64).groupby(log["user_id"], sort=False).cumsum()
    log["session_start"] = log.groupby(["user_id", "session"], sort=False)["pos"].transform("min")
    log["first"] = ~log.duplicated(["user_id", "video_id"], keep="first")
    first_time = log.groupby(["user_id", "video_id"], sort=False)["time_ms"].transform("min")
    log["seen_before"] = first_time < log["time_ms"]
    firsts_before_row = log["first"].astype(np.int64).groupby(log["user_id"], sort=False).cumsum() - log["first"]
    same_ms = [log["user_id"], log["time_ms"]]
    log["depth"] = firsts_before_row.groupby(same_ms, sort=False).transform("min")
    log["lo"] = log["pos"].groupby(same_ms, sort=False).transform("min")
    return log


def random_rows(log: pd.DataFrame, min_history: int = MIN_HISTORY, length_bins: int = LENGTH_BINS,
                tabs: list[int] | None = None) -> tuple[pd.DataFrame, dict]:
    """Every random-exposure row with its outcome and drop flags, plus the drop counts.

    `log` must come from `annotate`. `tabs` restricts the rows to those screens (history is
    never restricted). `watch_rank` is the secondary outcome: the rank (0 to 1] of the watch
    ratio among random rows whose video length falls in the same quantile bin.
    """
    rows = log[log["is_rand"] == 1].copy()
    n_all = len(rows)
    if tabs is not None:
        rows = rows[rows["tab"].isin(tabs)]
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
    counts = {"random_rows_all_screens": int(n_all), "dropped_other_screen": int(n_all - len(rows)),
              "random_rows": int(len(rows)), "dropped_seen_before": int(rows["drop_seen"].sum()),
              "dropped_short_history": int(rows["drop_short"].sum()), "kept": int(rows["keep"].sum())}
    return rows, counts


def valid_play(play_ms: np.ndarray, duration_ms: np.ndarray) -> np.ndarray:
    """The single-column meaning of `is_click` on the dataset page."""
    play_ms, duration_ms = np.asarray(play_ms), np.asarray(duration_ms)
    return np.where(duration_ms <= 7000, play_ms >= duration_ms, play_ms > 7000)


def tab_table(log: pd.DataFrame) -> pd.DataFrame:
    """One line per `tab` value: row counts, how often `is_click` equals the valid-play rule, how
    often an untapped row still has play time, and the screen that implies. A tab with no
    untapped row fits neither screen."""
    out = []
    agree = valid_play(log["play_time_ms"].to_numpy(), log["duration_ms"].to_numpy()) == (log["is_click"].to_numpy() == 1)
    for tab, idx in log.groupby("tab").indices.items():
        sub = log.iloc[idx]
        untapped = sub["is_click"] == 0
        untapped_play = float((sub.loc[untapped, "play_time_ms"] > 0).mean()) if untapped.any() else float("nan")
        agreement = float(agree[idx].mean())
        if untapped_play >= FULL_SCREEN_MIN_UNTAPPED_PLAY:
            screen = "full_screen"
        elif untapped_play <= GRID_MAX_UNTAPPED_PLAY:
            screen = "grid"
        else:
            screen = "mixed"
        out.append({"tab": int(tab), "rows": int(len(sub)), "random_rows": int((sub["is_rand"] == 1).sum()),
                    "valid_play_agreement": agreement, "untapped_with_play": untapped_play, "screen": screen})
    return pd.DataFrame(out)


def screen_decision(table: pd.DataFrame) -> dict:
    """Gate 0, screen part. Clean if at most 5% of random rows sit in tabs that fit neither
    screen. If clean, the test uses the full-screen tabs; if not, every tab, reported as a limit."""
    total = max(int(table["random_rows"].sum()), 1)
    share = {k: float(table.loc[table["screen"] == k, "random_rows"].sum() / total)
             for k in ("full_screen", "grid", "mixed")}
    clean = share["mixed"] <= CLEAN_MAX_MIXED_SHARE and share["full_screen"] > 0
    tabs = sorted(table.loc[table["screen"] == "full_screen", "tab"].tolist()) if clean else None
    return {"clean": bool(clean), "random_row_share": share, "tabs_used": tabs}


def viewer_arrays(log: pd.DataFrame) -> dict[int, dict[str, np.ndarray]]:
    """Per viewer, plain arrays for scoring. `first_videos` lists the distinct videos in order
    of first showing with `first_times`; `first_before[i]` says how many of them were shown
    strictly before exposure i, so the history of exposure i is `first_videos[:first_before[i]]`.
    A log with no `is_rand` column (SegMM) has no random row."""
    out = {}
    for user, idx in log.groupby("user_id", sort=False).indices.items():
        sub = log.iloc[idx]
        first = sub["first"].to_numpy()
        out[int(user)] = {
            "video": sub["video_id"].to_numpy(), "time": sub["time_ms"].to_numpy(),
            "is_rand": sub["is_rand"].to_numpy() == 1 if "is_rand" in sub else np.zeros(len(sub), dtype=bool),
            "lo": sub["lo"].to_numpy(),
            "session_start": sub["session_start"].to_numpy(),
            "first_before": sub["depth"].to_numpy(),
            "first_videos": sub["video_id"].to_numpy()[first], "first_times": sub["time_ms"].to_numpy()[first],
        }
    return out
