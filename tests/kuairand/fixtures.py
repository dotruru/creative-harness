"""Tiny KuaiRand-shaped files for unit tests. Column names follow https://kuairand.com/."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MIN = 60_000
T0 = 1_650_000_000_000  # an arbitrary start, in ms

LOG_COLUMNS = ["user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like", "is_follow",
               "is_comment", "is_forward", "is_hate", "long_view", "play_time_ms", "duration_ms",
               "profile_stay_time", "comment_stay_time", "is_profile_enter", "is_rand", "tab"]


def log_row(user, video, minute, play_ms=5000, duration_ms=10_000, is_rand=0, tab=1, is_click=None):
    if is_click is None:  # the single-column rule from the dataset page
        is_click = int(play_ms >= duration_ms if duration_ms <= 7000 else play_ms > 7000)
    row = dict.fromkeys(LOG_COLUMNS, 0)
    row.update(user_id=user, video_id=video, date=20220422, hourmin=0, time_ms=T0 + int(minute * MIN),
               is_click=is_click, play_time_ms=play_ms, duration_ms=duration_ms, is_rand=is_rand, tab=tab)
    return row


def write_dataset(root: Path, standard_early, standard_late, random, captions=None, authors=None) -> Path:
    """Writes the three log files (lists of log_row dicts), the basic video features and the
    captions file under `root`, in the layout harness.kuairand.paths expects. Returns root."""
    data = root / "raw" / "KuaiRand-1K"
    data.mkdir(parents=True, exist_ok=True)
    for name, rows in [("log_standard_4_08_to_4_21_1k.csv", standard_early),
                       ("log_standard_4_22_to_5_08_1k.csv", standard_late),
                       ("log_random_4_22_to_5_08_1k.csv", random)]:
        pd.DataFrame(rows, columns=LOG_COLUMNS).to_csv(data / name, index=False)
    vids = sorted({r["video_id"] for rows in (standard_early, standard_late, random) for r in rows})
    authors = authors or {}
    pd.DataFrame({"video_id": vids, "author_id": [authors.get(v, v % 7) for v in vids],
                  "video_type": "NORMAL", "upload_dt": "2022-04-01", "upload_type": "ShortImport",
                  "visible_status": 1, "video_duration": 10_000.0, "server_width": 720,
                  "server_height": 1280, "music_id": 1, "music_type": 4, "tag": "1"}
                 ).to_csv(data / "video_features_basic_1k.csv", index=False)
    if captions is None:
        captions = {v: (f"caption {v}", f"cover {v}") for v in vids}
    cap_dir = root / "raw" / "captions"
    cap_dir.mkdir(parents=True, exist_ok=True)
    extra = {10_000_000 + i: (f"other video {i}", "") for i in range(5)}  # videos only 27K has
    allcaps = {**captions, **extra}
    pd.DataFrame({"final_video_id": list(allcaps), "caption": [c for c, _ in allcaps.values()],
                  "show_cover_text": [t for _, t in allcaps.values()], "duration": 10_000.0}
                 ).to_csv(cap_dir / "kuairand_video_captions.csv", index=False)
    return root


def synthetic_dataset(root: Path, n_users=40, n_pool=60, n_hist=80, rand_per_user=12, seed=0) -> Path:
    """A random but well-formed dataset: each user sees `n_hist` standard videos in sessions of
    10, then random-pool videos mixed into later sessions. Captions carry a topic word so fake
    embeddings cluster by topic."""
    rng = np.random.default_rng(seed)
    topics = ["food", "dance", "game", "pets", "cars", "news"]
    early, late, rand, captions = [], [], [], {}
    pool = list(range(n_pool))
    next_vid = 1000
    for v in pool:
        captions[v] = (f"{topics[v % len(topics)]} clip {v}", "")
    for u in range(n_users):
        fav = rng.choice(len(topics), size=2, replace=False)
        minute = 0.0
        for i in range(n_hist):
            minute += 1.0 if i % 10 else 45.0
            vid = next_vid; next_vid += 1
            topic = topics[fav[rng.integers(2)]] if rng.random() < 0.8 else topics[rng.integers(len(topics))]
            captions[vid] = (f"{topic} clip {vid}", f"{topic}")
            (early if i < n_hist // 2 else late).append(
                log_row(u, vid, minute, play_ms=int(rng.integers(0, 12_000)), duration_ms=int(rng.integers(5000, 60_000))))
        for j, vid in enumerate(rng.choice(pool, size=rand_per_user, replace=False)):
            minute += 1.0 if j % 4 else 45.0
            rand.append(log_row(u, int(vid), minute, play_ms=int(rng.integers(0, 9000)),
                                duration_ms=int(rng.integers(5000, 60_000)), is_rand=1))
            minute += 1.0
            vid2 = next_vid; next_vid += 1
            captions[vid2] = (f"{topics[fav[0]]} clip {vid2}", "")
            late.append(log_row(u, vid2, minute, play_ms=int(rng.integers(0, 12_000)),
                                duration_ms=int(rng.integers(5000, 60_000))))
    return write_dataset(root, early, late, rand, captions)
