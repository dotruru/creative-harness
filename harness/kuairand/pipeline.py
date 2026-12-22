"""The development run, end to end: logs -> gates -> scores -> H2, H1, H5, H7 -> report.

Run with `python -m harness.kuairand dev`. Every slow step is cached under data/kuairand/cache,
so a second run only repeats what is missing. Nothing here reads KuaiRand-27K.

Order matters for the freeze rule in CLAUDE.md: the embedding model is chosen from the
content-only probe alone, then the scores are computed and saved, and only then are they joined
to the outcome column.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from harness import config
from harness.kuairand import analysis, embed_text, gates, loader, paths, report, scores, stats

CAPTION_MIN_COVERAGE = 0.90      # Gate 0, from the framework
POWER_SLOPES = (0.05, 0.10, 0.20, 0.50)  # log-odds per SD of step; the gate is read at gates.POWER_SLOPE
CONFIRMATORY_VIEWERS = 27_285 - 1_000
SHUFFLE_SEED = 20261222             # the first placebo shuffle; shuffle i uses SHUFFLE_SEED + i


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return None if o.size > 64 else [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


class Run:
    def __init__(self, root: Path, log=print):
        self.root = Path(root)
        self.cache = self.root / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.log = log
        tf = self.cache / "timings.json"
        self.timings = json.loads(tf.read_text()) if tf.exists() else {}

    def timed(self, key: str, fn):
        t0 = time.time()
        out = fn()
        self.timings[key] = round(time.time() - t0, 1)
        (self.cache / "timings.json").write_text(json.dumps(self.timings, indent=1))
        self.log(f"[{key}] {self.timings[key]:.0f} s")
        return out

    def cached(self, key: str, fn):
        f = self.cache / f"{key}.pkl"
        if f.exists():
            with open(f, "rb") as fh:
                return pickle.load(fh)
        out = self.timed(key, fn)
        with open(f, "wb") as fh:
            pickle.dump(out, fh, protocol=4)
        return out


def gate0(log: pd.DataFrame, caps: pd.DataFrame, rows: pd.DataFrame, tabs: pd.DataFrame, screen: dict,
          durations: pd.DataFrame) -> dict:
    """Data gate: caption coverage, the screen split, and whether the development viewers can
    be picked out of 27K."""
    vids = log["video_id"].unique()
    with_text = set(caps.loc[caps["text"].str.len() > 0, "video_id"].tolist())
    in_file = set(caps["video_id"].tolist())
    has = log["video_id"].isin(with_text)
    m = caps.merge(durations, on="video_id")
    both = m["duration"].notna() & m["video_duration"].notna()
    agree = float((np.abs(m.loc[both, "duration"] - m.loc[both, "video_duration"]) < 1).mean()) if both.any() else float("nan")
    pool = rows["video_id"].unique()
    coverage = len(with_text.intersection(vids.tolist())) / max(len(vids), 1)
    users = np.sort(log["user_id"].unique())
    return {
        "videos": int(len(vids)), "caption_coverage": float(coverage),
        "caption_coverage_exposures": float(has.mean()), "videos_in_caption_file": float(np.isin(vids, list(in_file)).mean()),
        "pool_videos": int(len(pool)), "pool_caption_coverage": float(np.isin(pool, list(with_text)).mean()),
        "caption_pass": bool(coverage >= CAPTION_MIN_COVERAGE), "repaired_caption_rows": int(caps.attrs.get("repaired_rows", 0)),
        "duration_agreement": agree, "duration_compared": int(both.sum()),
        "tabs": tabs.to_dict("records"), "screen": screen,
        "user_id_min": int(users.min()), "user_id_max": int(users.max()), "viewers": int(len(users)),
        "zero_play_share_of_history": float((log["play_time_ms"] == 0).mean()),
        "same_ms_share_random_rows": float((rows["lo"] != rows["pos"]).mean()) if len(rows) else float("nan"),
        "median_batch": float(log.groupby(["user_id", "time_ms"], sort=False).size().median()),
        # Not verified on 27K itself: that archive is not downloaded in the development run.
        "ids_shared_per_documentation": True,
    }


def _dir_bytes(p: Path) -> int:
    # symlinks are skipped: the Hugging Face cache links every snapshot file to a blob
    return sum(f.lstat().st_size for f in Path(p).rglob("*") if f.is_file() and not f.is_symlink()) if Path(p).exists() else 0


def _snapshot_bytes(repo_dir: Path) -> int:
    """Size of the files a Hugging Face cache folder's snapshots point at, each counted once.
    The snapshot entries are links into a blob store that may live outside the folder."""
    snap = Path(repo_dir) / "snapshots"
    if not snap.exists():
        return 0
    real = {f.resolve() for f in snap.rglob("*") if f.is_file()}
    return sum(f.stat().st_size for f in real if f.exists())


def _between_share(df: pd.DataFrame, col: str, by: str) -> float:
    """Share of a score's variance that lies between groups (videos or viewers)."""
    t = df[[col, by]].dropna()
    means = t.groupby(by)[col].transform("mean")
    total = float(t[col].var(ddof=0))
    return float(((means - t[col].mean()) ** 2).mean() / total) if total > 0 else float("nan")


def _step_by_third(df: pd.DataFrame, f_col: str) -> dict:
    """Where step lies inside each third of nearby exposure, in SD of step over all rows. The
    two-lines test can only put its break inside a third's own middle 80% of step, so the
    stretch the low and high thirds share bounds what the H2 rule can compare."""
    zs = analysis._z(df["s"])
    f = df[f_col].to_numpy(float)
    third = np.digitize(f, np.quantile(f[np.isfinite(f)], [1 / 3, 2 / 3]))
    out = {}
    for name, t in (("low", 0), ("middle", 1), ("high", 2)):
        q = np.quantile(zs[third == t], [0.1, 0.5, 0.9])
        out[name] = {"p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2])}
    out["shared_width"] = float(max(0.0, min(out["low"]["p90"], out["high"]["p90"]) - max(out["low"]["p10"], out["high"]["p10"])))
    out["median_gap"] = float(out["high"]["p50"] - out["low"]["p50"])
    return out


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=paths.REPO, capture_output=True, text=True)
        # code only: the report this run writes must not make its own commit look dirty
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "harness", "tests", "pyproject.toml"], cwd=paths.REPO,
                               capture_output=True, text=True).stdout.strip()
        return r.stdout.strip() + (" + uncommitted changes" if dirty else "")
    except OSError:
        return None


def _file_hash(obj: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes()).hexdigest()


def low_battery(floor: int = 25) -> str | None:
    """A reason to pause a long job: the Mac is on battery below `floor` percent. None otherwise."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if "Battery Power" not in out:
        return None
    import re

    m = re.search(r"(\d+)%", out)
    return f"on battery at {m.group(1)}%" if m and int(m.group(1)) < floor else None


def write_report(root: Path | None = None, results_dir: Path | None = None, log=print) -> Path:
    """Write the report again from the results the last run saved. Computes nothing."""
    saved = Path(root or paths.ROOT) / "cache" / "results.json"
    out = Path(results_dir or paths.RESULTS) / "kuairand-dev.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.render(json.loads(saved.read_text())))
    log(f"report written to {out} from {saved}")
    return out


def run(root: Path | None = None, results_dir: Path | None = None, n_jobs: int = 6, n_boot: int = 1000,
        power_sims: int = 100, check_sims: int = 0, seed: int = 0, log=print, stop_after: str | None = None,
        confirmatory_viewers: int = CONFIRMATORY_VIEWERS, check_boot: int = 100,
        n_shuffles: int = gates.PLACEBO_SHUFFLES) -> dict:
    root = Path(root or paths.ROOT)
    results_dir = Path(results_dir or paths.RESULTS)
    data_dir = root / "raw" / "KuaiRand-1K"
    captions_file = root / "raw" / "captions" / "kuairand_video_captions.csv"
    run_ = Run(root, log)
    started = time.time()
    res: dict = {"fake": bool(config.FAKE), "seed": seed, "n_boot": n_boot, "commit": _git_commit()}

    # ---- logs, screens, drops (no score exists yet)
    lg = run_.timed("read_logs", lambda: loader.annotate(loader.read_logs(data_dir)))
    tabs = loader.tab_table(lg)
    screen = loader.screen_decision(tabs)
    rows, counts = loader.random_rows(lg, tabs=screen["tabs_used"])
    res["counts"] = dict(counts, log_rows=int(len(lg)), viewers=int(lg["user_id"].nunique()),
                         videos=int(lg["video_id"].nunique()), min_history=loader.MIN_HISTORY)
    features = pd.read_csv(data_dir / paths.VIDEO_BASIC, usecols=["video_id", "author_id", "video_duration"])

    # ---- captions and Gate 0
    caps = run_.cached("captions", lambda: embed_text.load_captions(captions_file, lg["video_id"].unique()))
    res["gate0"] = gate0(lg, caps, rows, tabs, screen, features[["video_id", "video_duration"]])
    log(f"Gate 0: caption coverage {res['gate0']['caption_coverage']:.3f}, screen clean: {screen['clean']}")

    # ---- embedding model: content-only probe on the kept rows, nothing else
    kept = rows[rows["keep"]]
    # every cache below belongs to this set of rows; another screen rule gives another set
    tag = hashlib.sha1(kept.index.to_numpy(np.int64).tobytes()).hexdigest()[:8]
    pool_caps = caps[caps["video_id"].isin(kept["video_id"].unique())]
    pool_E, pool_ok = {}, None
    for key in embed_text.MODELS:
        st = embed_text.build_store(run_.cache / f"store-pool-{key}-{tag}", pool_caps, key, log=log)
        r_ = st.rows_for(kept["video_id"].to_numpy())
        pool_ok = r_ >= 0 if pool_ok is None else pool_ok & (r_ >= 0)
        pool_E[key] = (st, r_)
        run_.timings[f"embed_pool_{key}"] = round(st.meta["embed_seconds"], 1)
    y_kept, u_kept = kept["y"].to_numpy()[pool_ok], kept["user_id"].to_numpy()[pool_ok]
    mats = {k: np.asarray(st.matrix()[r_[pool_ok]], dtype=np.float32) for k, (st, r_) in pool_E.items()}
    choice = run_.cached(f"model_choice-{tag}", lambda: analysis.choose_model(mats, y_kept, u_kept, seed=seed))
    author_of = features.drop_duplicates("video_id").set_index("video_id")["author_id"]
    creators = kept["video_id"].map(author_of).fillna(-1).to_numpy()[pool_ok]
    choice["auc_split_by_creator"] = run_.cached(f"model_choice_creator-{tag}", lambda: {
        k: stats.auc(y_kept, analysis.probe_cv(E, y_kept, stats.viewer_folds(creators, analysis.N_FOLDS, seed), choice["best_C"][k]))
        for k, E in mats.items()})
    model = choice["chosen"]
    res["model"] = dict(choice, rows=int(pool_ok.sum()), repo=embed_text.MODELS[model]["repo"],
                        weights=None if config.FAKE else embed_text.weights_file(model),
                        other_weight_files=[] if config.FAKE else run_.cached(
                            f"weights-others-{model}", lambda: embed_text.other_weight_files(model)))
    log(f"Embedding model: {model} (probe AUC {choice['auc']})")
    del mats

    # ---- embed every history video with the chosen model
    store = embed_text.build_store(run_.cache / f"store-all-{model}", caps, model, log=log,
                                   should_pause=None if config.FAKE else low_battery)
    run_.timings["embed_all"] = round(store.meta["embed_seconds"], 1)
    res["store"] = dict(store.meta, bytes=store.size_bytes())
    if stop_after == "embed":
        return res

    # ---- scores, saved before any outcome is joined
    va = loader.viewer_arrays(lg)
    partner = scores.nearest_depth_partners({u: len(a["first_videos"]) for u, a in va.items()}, seed=seed)
    def scored_rows(name: str, **kw) -> pd.DataFrame:
        return run_.cached(f"scores2-{model}-{name}-{tag}", lambda: scores.score_rows(kept, va, store, n_jobs=n_jobs, **kw))

    sc = {"own": scored_rows("own"), "partner": scored_rows("partner", partner=partner)}
    res["score_file_sha256"] = _file_hash(sc["own"])

    # ---- join to outcomes
    ctl = analysis.add_controls(rows)
    creator_flag = analysis.seen_creator(lg, features[["video_id", "author_id"]])

    def table(own: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
        t = ctl.loc[kept.index, ["user_id", "video_id", "y", "watch_rank", "depth"] + analysis.CONTROLS].copy()
        t["seen_creator"] = creator_flag.loc[kept.index].astype(float)
        t = t.join(own[["s", "f", "r", "r1", "n_emb", "n_session", "has_text"] + scores.REC_COLS])
        t["s_other"], t["f_other"] = other["s"], other["f"]
        return t

    full = table(sc["own"], sc["partner"])
    scored = np.isfinite(full["s"].to_numpy(float)) & np.isfinite(full["f"].to_numpy(float))
    res["counts"].update(dropped_video_without_text=int((~full["has_text"]).sum()),
                         dropped_short_text_history=int((full["has_text"] & (full["n_emb"] < loader.MIN_HISTORY)).sum()),
                         analysed=int(scored.sum()), viewers_analysed=int(full.loc[scored, "user_id"].nunique()),
                         videos_analysed=int(full.loc[scored, "video_id"].nunique()),
                         video_rate_missing=int(ctl.loc[kept.index, "video_rate_missing"].to_numpy()[scored].sum()),
                         stay_rate=float(full.loc[scored, "y"].mean()),
                         median_depth=float(full.loc[scored, "depth"].median()),
                         median_text_history=float(full.loc[scored, "n_emb"].median()))
    df = full[scored].copy()
    df["fold"] = stats.viewer_folds(df["user_id"].to_numpy(), analysis.N_FOLDS, seed)
    C = choice["best_C"][model]

    def with_probe(t: pd.DataFrame, shuffle_seed=None):
        E = np.asarray(store.matrix()[store.rows_for(t["video_id"].to_numpy(), shuffle_seed=shuffle_seed)], dtype=np.float32)
        test, train = analysis.nested_probe(E, t["y"].to_numpy(), t["fold"].to_numpy(), C)
        return test, train

    probe_test, probe_train = run_.cached(f"probe-{model}-{tag}", lambda: with_probe(df))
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
                                "p10": float(df[c].quantile(0.1)), "p90": float(df[c].quantile(0.9))}
                            for c in ("s", "f", "r")}
    res["score_rank_correlations"] = {"s_f": g1["rho"],
                                      "s_r": float(df[["s", "r"]].corr("spearman").iloc[0, 1]),
                                      "f_r": float(df[["f", "r"]].corr("spearman").iloc[0, 1])}
    res["score_between"] = {c: {by: _between_share(df, c, col) for by, col in (("videos", "video_id"), ("viewers", "user_id"))}
                            for c in ("s", "f", "r")}
    res["step_by_third"] = _step_by_third(df, f_col)
    log(f"Gate 1: rho = {g1['rho']:.3f} (pass: {g1['pass']}); Gate 2 pass: {res['gate2']['pass']}")

    # ---- the four rules, development viewers: exploratory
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

    # ---- Gate 3: the same rules on scores from embeddings shuffled across videos, n_shuffles times
    def one_shuffle(i: int) -> dict:
        sseed = SHUFFLE_SEED + i
        pl = table(scored_rows(f"placebo{sseed}", shuffle_seed=sseed),
                   scored_rows(f"placebo{sseed}_partner", shuffle_seed=sseed, partner=partner))
        pl = pl[np.isfinite(pl["s"].to_numpy(float)) & np.isfinite(pl["f"].to_numpy(float))].copy()
        pl["fold"] = stats.viewer_folds(pl["user_id"].to_numpy(), analysis.N_FOLDS, seed)
        pl_test, pl_train = run_.cached(f"probe-{model}-placebo{sseed}-{tag}", lambda: with_probe(pl, sseed))
        pl["probe"] = pl_test
        f_pl = "f"
        if f_col == "f_fallback":
            pl["f_fallback"], _ = gates.fallback_exposure(pl)
            f_pl = "f_fallback"
        out = run_.cached(f"placebo-readings-{model}-{sseed}-{tag}-b{n_boot}-s{seed}",
                          lambda: gates.placebo_readings(pl, f_pl, n_boot=n_boot, seed=seed, probe_train=pl_train))
        out = dict(out, shuffle_seed=sseed, rank_correlations={
            f"{c}_{k}": float(pl[[c, k]].corr("spearman").iloc[0, 1]) for c in ("s", "f") for k in ("log_depth", "viewer_rate", "y")})
        log(f"placebo shuffle {i + 1} of {n_shuffles}: H2 {out['h2_reading']}; H1 {out['h1_supported']}, "
            f"H5 {out['h5_supported']}, H7 {out['h7_supported']}")
        return out

    t0 = time.time()
    res["gate3"] = gates.gate3([one_shuffle(i) for i in range(n_shuffles)])
    res["gate3"]["placebo_rank_correlations"] = res["gate3"]["shuffles"][0]["rank_correlations"] if n_shuffles else {}
    res["gate3"]["wall_seconds_this_call"] = round(time.time() - t0, 1)

    # ---- Gate 4: power at the confirmatory size, and the false-alarm rate, at the framework's slope
    if g1["h2_testable"]:
        dev_slope = float(np.mean([abs(res["h2"][t][b]) for t in ("low", "high") for b in ("b_low", "b_high")]))
        slopes = sorted(set(POWER_SLOPES) | {gates.POWER_SLOPE})
        g4 = run_.timed("gate4", lambda: gates.gate4(df, f_col, slopes, confirmatory_viewers, n_sims=power_sims,
                                                     seed=seed, n_jobs=n_jobs, verdict_slope=gates.POWER_SLOPE))
        g4["dev_slope"] = dev_slope
        if check_sims:
            g4["bootstrap_check"] = run_.timed("gate4_check", lambda: gates.gate4_check(
                df, f_col, sorted({g4["verdict_slope"], max(slopes)}), confirmatory_viewers, n_sims=check_sims,
                n_boot=check_boot, seed=seed, n_jobs=n_jobs))
        res["gate4"] = g4
    else:
        res["gate4"] = None

    # ---- cost
    res["timings"] = dict(run_.timings)
    res["wall_seconds_this_call"] = round(time.time() - started, 1)
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    res["disk"] = {"raw_bytes": _dir_bytes(root / "raw"), "cache_bytes": _dir_bytes(run_.cache),
                   "models_bytes": sum(_snapshot_bytes(hub / ("models--" + m["repo"].replace("/", "--")))
                                       for m in embed_text.MODELS.values())}
    res["model_snapshots"] = {}
    snap = hub / ("models--" + embed_text.MODELS[model]["repo"].replace("/", "--")) / "snapshots"
    if snap.exists():
        res["model_snapshots"] = {d.name: sorted(f.name for f in d.iterdir()) for d in snap.iterdir() if d.is_dir()}
    res["scoring"] = {"rows": int(len(kept)), "seconds_per_pass": run_.timings.get(f"scores2-{model}-own-{tag}"),
                      "n_jobs": n_jobs, "row_set": tag}
    (run_.cache / "results.json").write_text(json.dumps(_jsonable(res), indent=1))
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "kuairand-dev.md"
    out.write_text(report.render(_jsonable(res)))
    log(f"report written to {out}")
    return res
