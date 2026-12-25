"""One command for the SegMM picture run: `python -m harness.segmm dev`.

The order is fixed by the SegMM section of docs/framework.md:
  log and drops -> development viewers -> video vectors -> scores -> freeze -> join to outcomes
  -> Gates 1 and 2 -> the four rules -> the fixed checks -> Gate 3 -> Gate 4 -> report.
Nothing here downloads a file. The statistics, rules and gates are the ones in harness/kuairand,
called as they are. Every estimate is descriptive: the recommender chose every row.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from harness import config
from harness.kuairand import analysis, gates, scores, stats
from harness.kuairand import paths as caption_paths
from harness.kuairand import pipeline as shared
from harness.segmm import loader, paths, report, store

PART_BYTES = 8_223_956_992          # each of the five feature files: 1,003,901 lines of 1024 float64 numbers
VECTOR_MIN_COVERAGE = 0.90          # Gate 0: share of videos in the log that have a vector
SHUFFLE_SEED = 20261225             # the first placebo shuffle; shuffle i uses SHUFFLE_SEED + i
PAIR_SAMPLE = 100_000               # random pairs of videos for the cosine summary
CHECK_MINIMUMS = (10, 20)           # the video control on at least this many other viewers' rows


class MissingInputs(RuntimeError):
    """A file the run needs is not there, or is still being written."""


def inputs_status(root: Path | None = None, n_parts: int = len(paths.FEAT_PARTS), part_bytes: int | None = None) -> dict:
    """Which input files are present and whole. `part_bytes` is the size a feature file must have."""
    root = Path(root or paths.ROOT)
    feat = root / "raw" / "feat"
    files = {"log": root / "raw" / "inter" / paths.LOG.name, "index": root / "raw" / "index" / paths.INDEX.name}
    files.update({name: feat / name for name in paths.FEAT_PARTS[:n_parts]})
    missing = [str(p.relative_to(root)) for p in files.values() if not p.exists()]
    incomplete = []
    if part_bytes is not None:
        for name in paths.FEAT_PARTS[:n_parts]:
            p = feat / name
            if p.exists() and p.stat().st_size != part_bytes:
                incomplete.append(f"{p.relative_to(root)}: {p.stat().st_size:,} of {part_bytes:,} bytes")
    return {"ready": not missing and not incomplete, "missing": missing, "incomplete": incomplete,
            "files": {k: (v.stat().st_size if v.exists() else None) for k, v in files.items()}}


def _pair_cosines(st, seed: int) -> dict:
    """Cosine of random pairs of video vectors. Uses the vectors alone."""
    n = len(st)
    if n < 2:
        return {}
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, n, PAIR_SAMPLE), rng.integers(0, n, PAIR_SAMPLE)
    keep = a != b
    M = st.matrix()
    order = np.argsort(a[keep], kind="stable")
    A, B = np.asarray(M[np.sort(a[keep])], dtype=np.float32), np.asarray(M[b[keep][order]], dtype=np.float32)
    cos = (A * B).sum(axis=1)
    q = np.quantile(cos, [0.01, 0.5, 0.99])
    return {"mean": float(cos.mean()), "p01": float(q[0]), "p50": float(q[1]), "p99": float(q[2]), "pairs": int(keep.sum())}


def _write_freeze(cache: Path, entry: dict) -> dict:
    """Append the freeze to cache/freeze.json unless the same scores are already frozen there.
    An earlier freeze is never overwritten: a change of scores shows as a second entry."""
    f = cache / "freeze.json"
    doc = json.loads(f.read_text()) if f.exists() else {"freezes": []}
    same = [e for e in doc["freezes"] if e["score_file_sha256"] == entry["score_file_sha256"]
            and e["partner_score_file_sha256"] == entry["partner_score_file_sha256"]]
    if same:
        return dict(same[-1], freezes_on_file=len(doc["freezes"]))
    doc["freezes"].append(entry)
    f.write_text(json.dumps(doc, indent=1))
    return dict(entry, freezes_on_file=len(doc["freezes"]))


def _caption_run(path: Path | None) -> dict | None:
    """The numbers of the KuaiRand caption run that the side-by-side table shows, from its saved
    results. None if that run's results are not on this machine."""
    if path is None or not Path(path).exists():
        return None
    r = json.loads(Path(path).read_text())
    if r.get("fake"):
        return None
    keep = {k: r.get(k) for k in ("commit", "gate1", "gate2", "h1", "h5", "h7", "probe_auc_in_table")}
    keep["counts"] = {k: (r.get("counts") or {}).get(k) for k in ("analysed", "viewers_analysed", "videos_analysed", "stay_rate", "median_depth")}
    keep["gate3"] = {"pass": (r.get("gate3") or {}).get("pass")}
    g4 = r.get("gate4") or {}
    keep["gate4"] = {"pass": g4.get("pass"), "power_by_direction": g4.get("power_by_direction")}
    h2 = r.get("h2") or {}
    keep["h2"] = {k: h2.get(k) for k in ("reading", "pooled_slope", "pooled_ci95", "pooled_slope_with_f")}
    keep["score_between"] = {"s": ((r.get("score_between") or {}).get("s"))}
    keep["source"] = str(path)
    return keep


def write_report(root: Path | None = None, results_dir: Path | None = None, log=print) -> Path:
    """Write the report again from the results the last run saved. Computes nothing."""
    saved = Path(root or paths.ROOT) / "cache" / "results.json"
    out = Path(results_dir or paths.RESULTS) / "segmm-dev.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.render(json.loads(saved.read_text())))
    log(f"report written to {out} from {saved}")
    return out


def run(root: Path | None = None, results_dir: Path | None = None, n_jobs: int = 6, n_boot: int = 1000,
        power_sims: int = 100, check_sims: int = 0, seed: int = 0, log=print, check_boot: int = 100,
        n_shuffles: int = gates.PLACEBO_SHUFFLES, dev_viewers: int = loader.DEV_VIEWERS,
        min_others: int = loader.MIN_OTHER_VIEWER_ROWS, dim: int = store.FEATURE_DIM,
        n_parts: int = len(paths.FEAT_PARTS), caption_results: Path | None = caption_paths.CACHE / "results.json") -> dict:
    root = Path(root or paths.ROOT)
    results_dir = Path(results_dir or paths.RESULTS)
    status = inputs_status(root, n_parts, None if config.FAKE else PART_BYTES)
    if not status["ready"]:
        raise MissingInputs("the SegMM run cannot start. Missing: " + (", ".join(status["missing"]) or "nothing")
                            + ". Not whole: " + ("; ".join(status["incomplete"]) or "nothing") + ".")
    run_ = shared.Run(root, log)
    started = time.time()
    res: dict = {"fake": bool(config.FAKE), "seed": seed, "n_boot": n_boot, "commit": shared._git_commit()}

    # ---- log, development viewers, drops (no score exists yet)
    lg = run_.timed("read_log", lambda: loader.annotate(loader.read_log(root / "raw" / "inter" / paths.LOG.name)))
    res["log"] = loader.describe(lg)
    dev = loader.development_viewers(lg["user_id"].unique(), n=dev_viewers)
    n_viewers_all = int(lg["user_id"].nunique())
    res["split"] = {"development": int(len(dev)), "held_out": n_viewers_all - int(len(dev)),
                    "rule": f"the {dev_viewers:,} viewer ids whose SHA-256 of '{loader.DEV_SALT}:<id>' sorts lowest"}
    rows, counts = loader.exposure_rows(lg, viewers=dev)
    res["counts"] = dict(counts, min_history=loader.MIN_HISTORY, min_other_viewer_rows=int(min_others))
    kept = rows[rows["keep"]]
    tag = hashlib.sha1(kept.index.to_numpy(np.int64).tobytes()).hexdigest()[:8]

    # ---- video vectors: pooled from the segment features, centred (main) and as shipped (check)
    parts = [root / "raw" / "feat" / name for name in paths.FEAT_PARTS[:n_parts]]
    index = root / "raw" / "index" / paths.INDEX.name
    photo_ids = lg["video_id"].unique()
    t0 = time.time()
    st = store.pool_segments(parts, index, run_.cache / "store-centred", dim=dim, photo_ids=photo_ids, centre=True, log=log)
    st_raw = store.pool_segments(parts, index, run_.cache / "store-as-shipped", dim=dim, photo_ids=photo_ids, centre=False, log=log)
    run_.timings.setdefault("pool_vectors", round(st.meta["pool_seconds"] + st_raw.meta["pool_seconds"], 1))
    has_vec = st.rows_for(photo_ids) >= 0
    exposure_has = st.rows_for(lg["video_id"].to_numpy()) >= 0
    res["gate0"] = {"videos": int(len(photo_ids)), "vector_coverage": float(has_vec.mean()),
                    "vector_coverage_exposures": float(exposure_has.mean()),
                    "vector_pass": bool(has_vec.mean() >= VECTOR_MIN_COVERAGE), "needed": VECTOR_MIN_COVERAGE}
    res["vectors"] = {"store": dict(st.meta, bytes=st.size_bytes()),
                      "as_shipped": {k: st_raw.meta.get(k) for k in ("fingerprint", "pooling", "shared_direction_norm", "videos")},
                      "pair_cosine": {"centred": _pair_cosines(st, seed), "as_shipped": _pair_cosines(st_raw, seed)},
                      "seconds_this_call": round(time.time() - t0, 1)}
    log(f"Gate 0: {res['gate0']['vector_coverage']:.3f} of videos have a vector; "
        f"random pairs: cosine {res['vectors']['pair_cosine']['as_shipped'].get('mean', float('nan')):.3f} as shipped, "
        f"{res['vectors']['pair_cosine']['centred'].get('mean', float('nan')):.3f} centred")

    # ---- scores, saved and frozen before any outcome is joined
    dev_log = lg[lg["user_id"].isin(dev)]
    va = loader.viewer_arrays(dev_log)
    partner = scores.nearest_depth_partners({u: len(a["first_videos"]) for u, a in va.items()}, seed=seed)

    def scored_rows(name: str, which: pd.DataFrame, the_store, **kw) -> pd.DataFrame:
        return run_.cached(f"scores-{name}-{tag}", lambda: scores.score_rows(which, va, the_store, n_jobs=n_jobs, **kw))

    own = scored_rows("centred-own", kept, st)
    other = scored_rows("centred-partner", kept, st, partner=partner)
    res["freeze"] = _write_freeze(run_.cache, {
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "commit": res["commit"], "parts": st.meta["parts"], "index_sha256": st.meta["index_sha256"],
        "pooling": st.meta["pooling"], "store_fingerprint": st.meta["fingerprint"],
        "as_shipped_store_fingerprint": st_raw.meta["fingerprint"],
        "score_file_sha256": shared._file_hash(own), "partner_score_file_sha256": shared._file_hash(other),
        "development_viewers": int(len(dev)),
        "development_viewers_sha256": hashlib.sha256(np.asarray(dev, dtype=np.int64).tobytes()).hexdigest(),
        "min_history": loader.MIN_HISTORY, "min_other_viewer_rows": int(min_others), "row_set": tag})
    log(f"freeze written: score file {res['freeze']['score_file_sha256'][:12]}…")

    # ---- join to outcomes. The two stay-rate controls use every viewer in the log.
    rows_all, _ = loader.exposure_rows(lg)
    ctl = analysis.add_controls(rows_all)
    others = loader.other_viewer_rows(lg)

    def table(own_scores: pd.DataFrame, other_scores: pd.DataFrame, index) -> pd.DataFrame:
        t = ctl.loc[index, ["user_id", "video_id", "y", "depth", "video_rate_missing"] + analysis.CONTROLS].copy()
        t["watch_rank"] = rows.loc[index, "watch_rank"]            # ranked among the development viewers' rows
        t["others"] = others.loc[index]
        t = t.join(own_scores[["s", "f", "r", "r1", "n_emb", "n_session", "has_text"] + scores.REC_COLS])
        t["s_other"], t["f_other"] = other_scores["s"], other_scores["f"]
        return t

    full = table(own, other, kept.index)
    scored = np.isfinite(full["s"].to_numpy(float)) & np.isfinite(full["f"].to_numpy(float))
    main = scored & (full["others"].to_numpy() >= min_others)
    res["counts"].update(
        dropped_video_without_vector=int((~full["has_text"]).sum()),
        dropped_short_vector_history=int((full["has_text"] & ~scored).sum()),
        scored=int(scored.sum()), dropped_few_other_viewers=int((scored & ~main).sum()),
        analysed=int(main.sum()), viewers_analysed=int(full.loc[main, "user_id"].nunique()),
        videos_analysed=int(full.loc[main, "video_id"].nunique()),
        video_rate_missing=int(full.loc[main, "video_rate_missing"].sum()),
        stay_rate=float(full.loc[main, "y"].mean()), stay_rate_scored=float(full.loc[scored, "y"].mean()),
        median_depth=float(full.loc[main, "depth"].median()), median_vector_history=float(full.loc[main, "n_emb"].median()),
        median_other_viewer_rows=float(full.loc[main, "others"].median()))

    def with_folds(t: pd.DataFrame) -> pd.DataFrame:
        t = t.copy()
        t["fold"] = stats.viewer_folds(t["user_id"].to_numpy(), analysis.N_FOLDS, seed)
        return t

    df = with_folds(full[main])
    E_main = np.asarray(st.matrix()[st.rows_for(df["video_id"].to_numpy())], dtype=np.float32)
    probe_choice = run_.cached(f"probe-C-{tag}-m{min_others}", lambda: analysis.choose_model(
        {"clip": E_main}, df["y"].to_numpy(), df["user_id"].to_numpy(), seed=seed))
    C = probe_choice["best_C"]["clip"]
    res["vectors"]["probe"] = {"auc": probe_choice["auc"]["clip"], "best_C": C, "auc_by_C": probe_choice["auc_by_C"]["clip"]}
    del E_main

    def with_probe(t: pd.DataFrame, the_store, shuffle_seed=None):
        E = np.asarray(the_store.matrix()[the_store.rows_for(t["video_id"].to_numpy(), shuffle_seed=shuffle_seed)], dtype=np.float32)
        return analysis.nested_probe(E, t["y"].to_numpy(), t["fold"].to_numpy(), C)

    probe_test, probe_train = run_.cached(f"probe-main-{tag}-m{min_others}", lambda: with_probe(df, st))
    df["probe"] = probe_test
    res["probe_auc_in_table"] = stats.auc(df["y"].to_numpy(), probe_test)

    # ---- Gates 1 and 2
    g1 = gates.gate1(df)
    f_col = g1["f_used"] or "f"
    if g1["fallback"] is not None:
        df["f_fallback"] = g1["fallback"].pop("values")
    res["gate1"] = g1
    res["gate2"] = gates.gate2(df, f_col)
    res["score_summary"] = {c: {"mean": float(df[c].mean()), "sd": float(df[c].std()),
                                "p10": float(df[c].quantile(0.1)), "p90": float(df[c].quantile(0.9))} for c in ("s", "f", "r")}
    res["score_rank_correlations"] = {"s_f": g1["rho"], "s_r": float(df[["s", "r"]].corr("spearman").iloc[0, 1]),
                                      "f_r": float(df[["f", "r"]].corr("spearman").iloc[0, 1]),
                                      "s_video_rate": float(df[["s", "video_rate"]].corr("spearman").iloc[0, 1]),
                                      "s_log_depth": float(df[["s", "log_depth"]].corr("spearman").iloc[0, 1])}
    res["score_between"] = {c: {by: shared._between_share(df, c, col) for by, col in (("videos", "video_id"), ("viewers", "user_id"))}
                            for c in ("s", "f", "r")}
    res["step_by_third"] = shared._step_by_third(df, f_col)
    log(f"Gate 1: rho = {g1['rho']:.3f} (pass: {g1['pass']}); Gate 2 pass: {res['gate2']['pass']}")

    # ---- the four rules on the development viewers: descriptive
    if g1["h2_testable"]:
        res["h2"] = run_.timed("h2", lambda: analysis.h2(df, f_col, n_boot=n_boot, seed=seed))
        half = np.array([zlib.crc32(str(int(v)).encode()) % 2 for v in df["video_id"]])
        res["h2_pool_halves"] = [analysis.h2(df[half == h], f_col, n_boot=n_boot, seed=seed) for h in (0, 1)]
        res["h2_watch_rank"] = analysis.h2(df, f_col, n_boot=n_boot, seed=seed, outcome="watch_rank", family="gaussian")
    else:
        res["h2"] = None
    res["h1"] = run_.timed("h1", lambda: analysis.h1(df, "f", n_boot=n_boot, seed=seed))
    res["h5"] = run_.timed("h5", lambda: analysis.h5(df, f_col, n_boot=n_boot, seed=seed))
    res["h7"] = run_.timed("h7", lambda: analysis.h7(df, f_col, n_boot=n_boot, seed=seed, probe_train=probe_train))

    # ---- the fixed checks: the same rules on other cuts of the data
    def readings(name: str, t: pd.DataFrame, the_store, shuffle_seed=None) -> dict:
        """The four rules on table `t`, as readings. Delta is bootstrapped only if both thirds have a peak."""
        t = with_folds(t)
        test, train = run_.cached(f"probe-{name}-{tag}", lambda: with_probe(t, the_store, shuffle_seed))
        t["probe"] = test
        f_t = "f"
        if f_col == "f_fallback":
            t["f_fallback"], _ = gates.fallback_exposure(t)
            f_t = "f_fallback"
        out = run_.cached(f"readings-{name}-{tag}-b{n_boot}-s{seed}",
                          lambda: gates.placebo_readings(t, f_t, n_boot=n_boot, seed=seed, probe_train=train))
        return dict(out, rank_correlations={f"{c}_{k}": float(t[[c, k]].corr("spearman").iloc[0, 1])
                                            for c in ("s", "f") for k in ("log_depth", "viewer_rate", "y")},
                    gate1_rho=float(t[["s", "f"]].corr("spearman").iloc[0, 1]), viewers=int(t["user_id"].nunique()),
                    stay_rate=float(t["y"].mean()))

    def check(name: str, label: str, t: pd.DataFrame, the_store) -> dict:
        r = run_.timed(f"check_{name}", lambda: readings(name, t, the_store))
        return {"label": label, "rows": int(len(t)), "viewers": r.pop("viewers"), "stay_rate": r.pop("stay_rate"),
                "gate1_rho": r.pop("gate1_rho"), "readings": r}

    res["checks"] = {}
    for m in CHECK_MINIMUMS:
        res["checks"][f"min_{m}"] = check(f"min{m}", f"at least {m} rows from other viewers",
                                           full[scored & (full["others"].to_numpy() >= m)], st)
    res["checks"]["all_rows"] = check("allrows", "every scored row; the overall stay rate stands in where a video has no other viewer",
                                      full[scored], st)
    main_rows = kept.loc[df.index]
    raw_own = scored_rows("asshipped-own", main_rows, st_raw)
    raw_other = scored_rows("asshipped-partner", main_rows, st_raw, partner=partner)
    raw = table(raw_own, raw_other, main_rows.index)
    raw = raw[np.isfinite(raw["s"].to_numpy(float)) & np.isfinite(raw["f"].to_numpy(float))]
    res["checks"]["as_shipped"] = check("asshipped", f"vectors as shipped, not centred; at least {min_others} rows from other viewers",
                                        raw, st_raw)

    # ---- Gate 3: the same rules on scores from vectors shuffled across videos, n_shuffles times
    def one_shuffle(i: int) -> dict:
        sseed = SHUFFLE_SEED + i
        pl = table(scored_rows(f"placebo{sseed}-own", main_rows, st, shuffle_seed=sseed),
                   scored_rows(f"placebo{sseed}-partner", main_rows, st, shuffle_seed=sseed, partner=partner), main_rows.index)
        pl = pl[np.isfinite(pl["s"].to_numpy(float)) & np.isfinite(pl["f"].to_numpy(float))]
        out = readings(f"placebo{sseed}", pl, st, shuffle_seed=sseed)
        out = dict(out, shuffle_seed=sseed)
        log(f"placebo shuffle {i + 1} of {n_shuffles}: H2 {out['h2_reading']}; H1 {out['h1_supported']}, "
            f"H5 {out['h5_supported']}, H7 {out['h7_supported']}")
        return out

    t0 = time.time()
    res["gate3"] = gates.gate3([one_shuffle(i) for i in range(n_shuffles)])
    res["gate3"]["placebo_rank_correlations"] = res["gate3"]["shuffles"][0]["rank_correlations"] if n_shuffles else {}
    res["gate3"]["wall_seconds_this_call"] = round(time.time() - t0, 1)

    # ---- Gate 4: power at the size of the held-out viewers, and the false-alarm rate
    if g1["h2_testable"]:
        n_held = max(res["split"]["held_out"], 1)
        slopes = sorted(set(shared.POWER_SLOPES) | {gates.POWER_SLOPE})
        g4 = run_.timed("gate4", lambda: gates.gate4(df, f_col, slopes, n_held, n_sims=power_sims, seed=seed,
                                                     n_jobs=n_jobs, verdict_slope=gates.POWER_SLOPE))
        if check_sims:
            g4["bootstrap_check"] = run_.timed("gate4_check", lambda: gates.gate4_check(
                df, f_col, sorted({g4["verdict_slope"], max(slopes)}), n_held, n_sims=check_sims,
                n_boot=check_boot, seed=seed, n_jobs=n_jobs))
        res["gate4"] = g4
    else:
        res["gate4"] = None

    # ---- the caption run beside it, cost, report
    res["caption_run"] = _caption_run(caption_results)
    res["timings"] = dict(run_.timings)
    res["wall_seconds_this_call"] = round(time.time() - started, 1)
    res["disk"] = {"raw_bytes": shared._dir_bytes(root / "raw"), "cache_bytes": shared._dir_bytes(run_.cache)}
    res["scoring"] = {"rows": int(len(kept)), "seconds_per_pass": run_.timings.get(f"scores-centred-own-{tag}"),
                      "n_jobs": n_jobs, "row_set": tag}
    (run_.cache / "results.json").write_text(json.dumps(shared._jsonable(res), indent=1))
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "segmm-dev.md"
    out.write_text(report.render(shared._jsonable(res)))
    log(f"report written to {out}")
    return res
