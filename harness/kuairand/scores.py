"""Score every random-exposure row against the viewer's history.

Every number here comes from a function in harness/taste.py (rule in CLAUDE.md): step is
`taste.novelty`, nearby exposure is `taste.familiarity`, recent similarity is
`taste.recent_similarity`. This file only decides which vectors go in.

Readings of docs/framework.md that this file fixes (each is listed in the report):
- History holds the distinct videos shown strictly before the row that have caption or cover
  text. A video with no text has no vector and cannot enter a score.
- A row needs at least `min_history` such videos, and its own video needs text.
- Recent similarity uses the videos shown earlier in the same session (the last 5 with text).
- The other-viewer scores (H1) use the partner's history before the same moment, without the
  row's own video.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from harness import config, taste
from harness.kuairand.embed_text import Store
from harness.kuairand.loader import MIN_HISTORY

RECENT_HISTORY = 10   # the Gate 1 fallback looks at the 10 most recent history videos
REC_COLS = [f"rec{i}" for i in range(RECENT_HISTORY)]
OUT_COLS = ["s", "f", "r", "r1", "n_emb", "n_session", "has_text"] + REC_COLS

_E = None  # the embedding matrix, opened once per process


def _matrix(store_path: str):
    global _E
    if _E is None or _E[0] != store_path:
        _E = (store_path, Store(store_path).matrix())
    return _E[1]


def score_viewer(task: dict) -> np.ndarray:
    """One viewer's rows -> array of OUT_COLS. `task` holds plain arrays (see `_tasks`).

    Step and nearby exposure come from `taste.prefix_scores`, which gives the same values as
    `taste.novelty` and `taste.familiarity` on each row's history and normalises the viewer's
    history once instead of once per row."""
    E = _matrix(task["store"])
    hist = task["hist_rows"]                      # embedding row per history video, -1 without text
    ok = hist >= 0
    emb_before = np.concatenate([[0], np.cumsum(ok)])   # embedded history videos among the first j
    H_all = np.asarray(E[hist[ok]], dtype=np.float32) if ok.any() else np.zeros((0, E.shape[1]), np.float32)
    hist_video_emb = task["hist_videos"][ok]
    where = {int(v): j for j, v in enumerate(hist_video_emb)} if task["exclude_video"] is not None else None
    expo = task.get("expo_rows")
    n_rows = len(task["x_rows"])
    out = np.full((n_rows, len(OUT_COLS)), np.nan)
    n_hist = emb_before[task["n_before"]].astype(np.int64)
    exclude = np.full(n_rows, -1, dtype=np.int64)
    if where is not None:                         # partner history: the row's own video is left out
        pos = np.array([where.get(int(v), -1) for v in task["exclude_video"]], dtype=np.int64)
        exclude = np.where((pos >= 0) & (pos < n_hist), pos, -1)
    n_emb = n_hist - (exclude >= 0)
    out[:, OUT_COLS.index("has_text")] = (task["x_rows"] >= 0).astype(float)
    out[:, OUT_COLS.index("n_emb")] = n_emb
    scorable = (task["x_rows"] >= 0) & (n_emb >= task["min_history"]) & (n_emb > 0)
    if scorable.any():
        X = np.asarray(E[task["x_rows"][scorable]], dtype=float)
        out[scorable, 0], out[scorable, 1] = taste.prefix_scores(X, H_all, n_hist[scorable], exclude=exclude[scorable])
    if expo is None:
        return out
    for i, x_row in enumerate(task["x_rows"]):
        lo, start = int(task["lo"][i]), int(task["session_start"][i])
        sess = expo[start:lo]
        sess = sess[sess >= 0]
        n_session = len(sess)
        S = sess[-config.RECENT_K:]
        before = expo[max(0, lo - 4 * RECENT_HISTORY):lo]
        before = before[before >= 0]
        if len(before) < RECENT_HISTORY and lo > 4 * RECENT_HISTORY:
            before = expo[:lo][expo[:lo] >= 0]
        R = before[-RECENT_HISTORY:]
        out[i, OUT_COLS.index("n_session")] = n_session
        if not scorable[i]:
            continue
        x = np.asarray(E[x_row], dtype=float)
        S_vec = np.asarray(E[S], dtype=float) if n_session else np.zeros((0, E.shape[1]))
        out[i, 2] = taste.recent_similarity(x, S_vec)
        out[i, 3] = taste.recent_similarity(x, S_vec, k=1)
        if len(R):
            sims = taste.cosine_to_each(x, np.asarray(E[R], dtype=float))
            out[i, len(OUT_COLS) - RECENT_HISTORY:len(OUT_COLS) - RECENT_HISTORY + len(sims)] = sims
    return out


def _tasks(rows: pd.DataFrame, va: dict, store: Store, shuffle_seed, partner, min_history) -> list[dict]:
    lookup = lambda ids: store.rows_for(ids, shuffle_seed=shuffle_seed)
    tasks = []
    for user, idx in rows.groupby("user_id", sort=False).indices.items():
        sub = rows.iloc[idx]
        own = va[int(user)]
        pos = sub["pos"].to_numpy()
        task = {"store": str(store.path), "index": sub.index.to_numpy(), "min_history": int(min_history),
                "x_rows": lookup(sub["video_id"].to_numpy()), "exclude_video": None}
        if partner is None:
            task.update(hist_videos=own["first_videos"], hist_rows=lookup(own["first_videos"]),
                        n_before=own["first_before"][pos], expo_rows=lookup(own["video"]),
                        lo=own["lo"][pos], session_start=own["session_start"][pos])
        else:
            other = va[int(partner[int(user)])]
            task.update(hist_videos=other["first_videos"], hist_rows=lookup(other["first_videos"]),
                        n_before=np.searchsorted(other["first_times"], sub["time_ms"].to_numpy(), side="left"),
                        exclude_video=sub["video_id"].to_numpy())
        tasks.append(task)
    return tasks


def score_rows(rows: pd.DataFrame, va: dict, store: Store, *, shuffle_seed: int | None = None,
               partner: dict[int, int] | None = None, n_jobs: int = 1,
               min_history: int = MIN_HISTORY) -> pd.DataFrame:
    """Scores for each row of `rows` (from loader.random_rows), indexed like `rows`.

    `shuffle_seed` deals the vectors out again across videos (Gate 3 placebo). `partner` maps
    each viewer to the viewer whose history replaces their own (H1); recent similarity is then
    left empty, because a session belongs to the viewer who watched it.
    """
    tasks = _tasks(rows, va, store, shuffle_seed, partner, min_history)
    if n_jobs > 1 and len(tasks) > 1:
        saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
        os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")   # one BLAS thread per worker
        try:
            order = np.argsort([-len(t["hist_rows"]) for t in tasks])        # longest histories first
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                done = list(pool.map(score_viewer, [tasks[i] for i in order], chunksize=1))
            results = [None] * len(tasks)
            for i, res in zip(order, done):
                results[i] = res
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    else:
        results = [score_viewer(t) for t in tasks]
    if not tasks:
        return pd.DataFrame(columns=OUT_COLS, index=rows.index[:0])
    out = pd.DataFrame(np.concatenate(results), columns=OUT_COLS,
                       index=np.concatenate([t["index"] for t in tasks]))
    out = out.loc[rows.index]
    out["has_text"] = out["has_text"] == 1.0
    out["n_emb"] = out["n_emb"].astype(np.int64)
    out["n_session"] = out["n_session"].fillna(0).astype(np.int64)
    return out


def nearest_depth_partners(depth: dict[int, int], seed: int = 0) -> dict[int, int]:
    """For each viewer, the other viewer whose depth is nearest. Ties are broken with a fixed
    seed. Depth here is the number of distinct videos the viewer was shown over the whole log."""
    users = np.array(sorted(depth))
    d = np.array([depth[u] for u in users], dtype=float)
    rng = np.random.default_rng(seed)
    out = {}
    for i, u in enumerate(users):
        gap = np.abs(d - d[i])
        gap[i] = np.inf
        best = np.flatnonzero(gap == gap.min())
        out[int(u)] = int(users[rng.choice(best)])
    return out
