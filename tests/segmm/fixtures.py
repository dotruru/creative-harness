"""Tiny SegMM-shaped files for unit tests. Column names follow SegMM.md in
github.com/hezy18/SegMMInterest (read 25 December 2026)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MIN = 60_000
LOG_COLUMNS = ["user_id", "time_ms", "photo_id", "duration_ms", "playing_time", "wtd_effective_view"]
DIM = 16


def row(user, photo, minute, play_ms=5000, duration_ms=20_000):
    return dict(user_id=user, time_ms=int(minute * MIN), photo_id=photo, duration_ms=duration_ms,
                playing_time=play_ms, wtd_effective_view=float(play_ms >= duration_ms))


def write_log(root: Path, rows) -> Path:
    path = root / "raw" / "inter" / "SegMM_inter.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=LOG_COLUMNS).to_csv(path, index=False)
    return path


def write_features(root: Path, segments: dict[int, np.ndarray], part_rows: list[int], seed: int = 0,
                   extra_lines: int = 0) -> tuple[list[Path], Path, np.ndarray]:
    """Writes the feature matrix as float64 parts of `part_rows` lines each and the index json
    ("photo-segment" -> line). `segments` maps a photo id to its (n_segments, DIM) vectors. Lines
    are dealt out in a shuffled order, so a photo's segments are scattered across parts.
    `extra_lines` lines belong to no photo. Returns the part paths, the index path and the matrix."""
    rng = np.random.default_rng(seed)
    keys = [(p, s) for p, vecs in segments.items() for s in range(len(vecs))]
    total = len(keys) + extra_lines
    assert sum(part_rows) == total, "part_rows must add up to the number of lines"
    lines = rng.permutation(total)[:len(keys)]
    full = rng.normal(size=(total, DIM))
    index = {}
    for (p, s), line in zip(keys, lines):
        full[line] = segments[p][s]
        index[f"{p}-{s + 1}"] = int(line)
    feat = root / "raw" / "feat"
    feat.mkdir(parents=True, exist_ok=True)
    parts, at = [], 0
    for i, n in enumerate(part_rows):
        path = feat / f"SegMM_feat_memmap_part{i + 1}"
        full[at:at + n].astype(np.float64).tofile(path)
        parts.append(path)
        at += n
    idx = root / "raw" / "index" / "SegMM_photoidframeid2lineid.json"
    idx.parent.mkdir(parents=True, exist_ok=True)
    idx.write_text(json.dumps(index))
    return parts, idx, full


def synthetic_log(n_users=40, n_videos=300, per_user=80, seed=0) -> list[dict]:
    """A random, well-formed log: each viewer gets batches of 4 videos a few minutes apart, with
    a long gap now and then. Popular videos are shown to many viewers, most to few."""
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, n_videos + 1)
    weights /= weights.sum()
    rows = []
    for u in range(1, n_users + 1):
        vids = rng.choice(n_videos, size=per_user, replace=False, p=weights) + 1
        minute = float(rng.integers(0, 600))
        for i, v in enumerate(vids):
            if i % 4 == 0:
                minute += 45 if rng.random() < 0.1 else 3
            dur = int(rng.integers(6, 120)) * 1000
            rows.append(row(u, int(v), minute, play_ms=int(rng.exponential(12_000)) + 1, duration_ms=dur))
    return rows
