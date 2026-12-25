"""The decision rules of docs/framework.md ("The first test: KuaiRand random rows"), as code.

Everything here takes a modelling table with one line per kept random row:
user_id, video_id, y, s (step), f (nearby exposure), r (recent similarity), the four controls
(viewer_rate, video_rate, log_len, log_depth), seen_creator and the probe score.

Where the framework leaves a detail open, the reading used is stated in the docstring and is
listed in the report under "Choices the framework does not specify".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from harness.kuairand import stats

CONTROLS = ["viewer_rate", "video_rate", "log_len", "log_depth"]
N_FOLDS = 5
MARGIN_SD = 0.25          # the fixed-sweet-spot margin in the framework
PROBE_C_GRID = (0.1, 1.0, 10.0)


# ---------------------------------------------------------------- controls and baseline inputs

def add_controls(rows: pd.DataFrame) -> pd.DataFrame:
    """Adds the framework's controls to a table of random rows (all of them, before drops):
    viewer_rate = the viewer's stay rate on their other random rows; video_rate = the video's
    stay rate among other viewers' random rows; log_len = log video length in seconds;
    log_depth = log number of distinct videos shown before. Where there is no other row, the
    overall stay rate of all other rows stands in."""
    out = rows.copy()
    y = out["y"].to_numpy(float)
    overall_others = (y.sum() - y) / max(len(y) - 1, 1)
    by_viewer = out.groupby("user_id")["y"]
    n_v, s_v = by_viewer.transform("size").to_numpy(float), by_viewer.transform("sum").to_numpy(float)
    out["viewer_rate"] = np.where(n_v > 1, (s_v - y) / np.maximum(n_v - 1, 1), overall_others)
    by_video = out.groupby("video_id")["y"]
    n_x, s_x = by_video.transform("size").to_numpy(float), by_video.transform("sum").to_numpy(float)
    by_pair = out.groupby(["user_id", "video_id"])["y"]
    n_p, s_p = by_pair.transform("size").to_numpy(float), by_pair.transform("sum").to_numpy(float)
    others = n_x - n_p
    out["video_rate"] = np.where(others > 0, (s_x - s_p) / np.maximum(others, 1), overall_others)
    out["video_rate_missing"] = others == 0
    out["log_len"] = np.log(np.maximum(out["duration_ms"].to_numpy(float), 100.0) / 1000.0)
    out["log_depth"] = np.log(np.maximum(out["depth"].to_numpy(float), 1.0))
    return out


def seen_creator(log: pd.DataFrame, authors: pd.DataFrame) -> pd.Series:
    """True where the viewer was shown another video by the same creator strictly earlier.
    `authors` has video_id and author_id. Indexed like `log`."""
    author = log["video_id"].map(authors.drop_duplicates("video_id").set_index("video_id")["author_id"])
    known = author.notna()
    first = log["time_ms"].groupby([log["user_id"], author.fillna(-1)], sort=False).transform("min")
    return (first < log["time_ms"]) & known


def _z(values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    sd = np.nanstd(v)
    return (v - np.nanmean(v)) / (sd if sd > 0 else 1.0)


def _folds(df: pd.DataFrame, seed: int) -> np.ndarray:
    if "fold" in df:
        return df["fold"].to_numpy()
    return stats.viewer_folds(df["user_id"].to_numpy(), N_FOLDS, seed)


def _boot_mean_ci(values: np.ndarray, users: np.ndarray, n_boot: int, seed: int, level: float = 0.95):
    """Interval for a mean of per-row values, resampling viewers."""
    boot = stats.ViewerBootstrap(users, seed)
    draws = [values[boot.draw()[0]].mean() for _ in range(n_boot)]
    return stats.interval(draws, level)


# ---------------------------------------------------------------- content-only probe

def fit_probe(X: np.ndarray, y: np.ndarray, C: float):
    """The content-only probe: logistic regression from the caption embedding to y, no history."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, max_iter=2000).fit(X, y)


def probe_cv(E: np.ndarray, y: np.ndarray, folds: np.ndarray, C: float, fit_fn=fit_probe) -> np.ndarray:
    """Held-out probe score (log-odds) for every row, from a probe fitted on the other folds."""
    out = np.empty(len(y), dtype=float)
    for k in np.unique(folds):
        test = folds == k
        out[test] = fit_fn(E[~test], y[~test], C).decision_function(E[test])
    return out


def choose_model(embeddings: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray, seed: int = 0,
                 c_grid=PROBE_C_GRID) -> dict:
    """Pick the embedding whose content-only probe has the higher held-out AUC (framework,
    "Embedding"). Folds are split by `groups` (the viewer). The probe's strength C is taken
    from a small grid by the same held-out AUC, separately for each model. Nothing here sees
    step, nearby exposure or recent similarity."""
    folds = stats.viewer_folds(groups, N_FOLDS, seed)
    by_c = {name: {float(C): stats.auc(y, probe_cv(E, y, folds, C)) for C in c_grid}
            for name, E in embeddings.items()}
    best_c = {name: max(v, key=v.get) for name, v in by_c.items()}
    best = {name: by_c[name][best_c[name]] for name in by_c}
    return {"chosen": max(best, key=best.get), "auc": best, "best_C": best_c, "auc_by_C": by_c}


def nested_probe(E: np.ndarray, y: np.ndarray, folds: np.ndarray, C: float, fit_fn=fit_probe):
    """Probe scores for the H7 baseline without leakage. Returns (test, train): `test[i]` comes
    from a probe fitted on every fold but row i's; `train[k][i]`, used when fold k is held out,
    comes from a probe that saw neither fold k nor row i's own fold (NaN for rows in fold k)."""
    ks = [int(k) for k in np.unique(folds)]
    test = np.full(len(y), np.nan)
    train = {k: np.full(len(y), np.nan) for k in ks}
    for k in ks:
        m = folds == k
        test[m] = fit_fn(E[~m], y[~m], C).decision_function(E[m])
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            k, j = ks[a], ks[b]
            held = (folds == k) | (folds == j)
            model = fit_fn(E[~held], y[~held], C)
            train[k][folds == j] = model.decision_function(E[folds == j])
            train[j][folds == k] = model.decision_function(E[folds == k])
    return test, train


# ---------------------------------------------------------------- H2

def h2_reading(low: dict, high: dict, ci95, ci90, pooled_ci, margin: float = MARGIN_SD, alpha: float = 0.05) -> str:
    """The framework's table of readings, in its order. A peak is read before a valley, so a
    peak in one third and a valley in the other reads as "partial"."""
    if low["peak"] and high["peak"]:
        if ci95[0] > 0 or ci95[1] < 0:
            return "moving step supported"
        if ci90[0] > -margin and ci90[1] < margin:
            return "fixed sweet spot fits better"
        return "inconclusive on whether it moves"
    if low["peak"] or high["peak"]:
        return "partial: a middle peak in one third only"
    if "valley" in (low.get("shape"), high.get("shape")):
        return "valley: staying is lowest at a middle step"
    slopes = [(t.get("lin_slope"), t.get("lin_p")) for t in (low, high)]
    if all(b is not None and p is not None and p < alpha for b, p in slopes) and slopes[0][0] * slopes[1][0] < 0:
        return "mixed: the thirds point opposite ways"
    if pooled_ci[1] < 0:
        return "familiar wins: staying only falls as the step grows"
    if pooled_ci[0] > 0:
        return "novel wins: staying only rises as the step grows"
    return "no relation"


def _third_test(zs, y, Z, users, lo80, hi80, family) -> dict:
    r = stats.two_lines(zs, y, Z, users, family)
    r["c_inside"] = bool(lo80 <= r["c"] <= hi80)
    r["peak"] = bool(r["shape"] == "peak" and r["c_inside"])
    line = stats.fit(np.column_stack([np.ones(len(zs)), zs, Z]), y, users, family)   # for the "mixed" reading
    r["lin_slope"] = float(line.beta[1])
    r["lin_p"] = float(2 * stats.norm.sf(abs(line.beta[1] / line.se[1]))) if line.se[1] > 0 else float("nan")
    return r


def third_gap(zf: np.ndarray, third: np.ndarray) -> float:
    """Mean nearby exposure of the high third minus that of the low third, in SD. Delta is the
    movement per SD times this, so it compares the low and high thirds as the framework says."""
    return float(zf[third == 2].mean() - zf[third == 0].mean())


def h2(df: pd.DataFrame, f_col: str = "f", n_boot: int = 1000, seed: int = 0, outcome: str = "y",
       family: str = "logit", boot_move: bool = True) -> dict:
    """The H2 rule. Step and nearby exposure are in standard deviations over all rows. Rows are
    split into thirds of nearby exposure at global cut points.

    Does a peak exist? The two-lines test runs in the low and the high third. A third has a
    middle peak when the lower slope is positive and the upper slope negative, each with a
    viewer-clustered two-sided p below 0.05, and the break lies inside the middle 80% of step
    over all rows.

    Does it move? One model on all rows (`stats.moving_break`): two lines in step whose break
    is c0 + d * nearby exposure, plus nearby exposure and the controls. Delta = d * (mean
    nearby exposure of the high third - of the low third). Its intervals come from `n_boot`
    resamples of viewers, each refitted from the full-sample estimate. `boot_move=False` skips
    that bootstrap when no reading can depend on it (not both thirds have a peak).

    `break_gap` is the old quantity, the break of the high third minus the break of the low
    third. It is kept for the record only: it follows where each third's rows are.

    Without a peak or a valley, a straight line in step in each third decides "mixed", and the
    pooled slope of step (with the controls) decides "falls", "rises" and "no relation".
    """
    df = df[np.isfinite(df[f_col].to_numpy(float)) & np.isfinite(df[outcome].to_numpy(float))]
    zs = _z(df["s"])
    y = df[outcome].to_numpy(float)
    Z = df[CONTROLS].to_numpy(float)
    users = df["user_id"].to_numpy()
    f = df[f_col].to_numpy(float)
    zf = _z(f)
    cut = np.quantile(f, [1 / 3, 2 / 3])
    third = np.digitize(f, cut)                       # 0 low, 1 middle, 2 high
    lo80, hi80 = np.quantile(zs, [0.1, 0.9])
    res = {name: _third_test(zs[third == t], y[third == t], Z[third == t], users[third == t], lo80, hi80, family)
           for name, t in (("low", 0), ("high", 2))}
    Xp = np.column_stack([np.ones(len(zs)), zs, Z])
    pooled = stats.fit(Xp, y, users, family)
    # the same pooled slope with nearby exposure in the model: how much of it is step's own
    with_f = stats.fit(np.column_stack([Xp, zf]), y, users, family)
    mv = stats.moving_break(zs, zf, y, Z, users, family)
    gap = third_gap(zf, third)
    delta = mv["d"] * gap
    need_move = bool(boot_move or (res["low"]["peak"] and res["high"]["peak"]))

    boot = stats.ViewerBootstrap(users, seed)
    deltas, pooled_draws = [], []
    for _ in range(n_boot):
        idx, cl = boot.draw()
        if need_move:
            try:
                b = stats.moving_break(zs[idx], zf[idx], y[idx], Z[idx], cl, family, start=(mv["c0"], mv["d"]))
                deltas.append(b["d"] * third_gap(zf[idx], third[idx]))
            except (np.linalg.LinAlgError, ValueError):
                deltas.append(np.nan)
        pooled_draws.append(stats.fit(Xp[idx], y[idx], None, family, start=pooled.beta if family == "logit" else None).beta[1])
    nan2 = (float("nan"), float("nan"))
    ci95, ci90 = (stats.interval(deltas, 0.95), stats.interval(deltas, 0.90)) if deltas else (nan2, nan2)
    pooled_ci = stats.interval(pooled_draws, 0.95)
    reading = h2_reading(res["low"], res["high"], ci95, ci90, pooled_ci)
    direction = None
    if reading == "moving step supported":
        direction = ("the best step grows with nearby exposure" if delta > 0
                     else "the best step shrinks with nearby exposure")
    shapes = {res["low"]["shape"], res["high"]["shape"]}
    move = dict(mv, gap=gap, delta_wald_ci95=[float(delta - 1.96 * mv["se_d"] * abs(gap)), float(delta + 1.96 * mv["se_d"] * abs(gap))],
                peak=bool(mv["b_low"] > 0 > mv["b_high"] and mv["p_low"] < 0.05 and mv["p_high"] < 0.05),
                bootstrapped=need_move)
    return {"low": res["low"], "high": res["high"], "delta": float(delta), "delta_ci95": ci95,
            "delta_ci90": ci90, "move": move, "break_gap": float(res["high"]["c"] - res["low"]["c"]),
            "pooled_slope": float(pooled.beta[1]), "pooled_ci95": pooled_ci,
            "pooled_slope_with_f": float(with_f.beta[1]),
            "pooled_with_f_ci95": [float(with_f.beta[1] - 1.96 * with_f.se[1]), float(with_f.beta[1] + 1.96 * with_f.se[1])],
            "reading": reading, "direction": direction, "valley_seen": "valley" in shapes,
            "f_cuts": [float(c) for c in cut], "step_middle80": [float(lo80), float(hi80)],
            "n": int(len(df)), "n_low": int((third == 0).sum()), "n_high": int((third == 2).sum()),
            "n_boot": int(n_boot), "outcome": outcome, "f_col": f_col,
            "boot_failed": int(np.isnan(deltas).sum()) if deltas else 0}


# ---------------------------------------------------------------- H5

def h5(df: pd.DataFrame, f_col: str = "f", n_boot: int = 1000, seed: int = 0, r_col: str = "r") -> dict:
    """Add r to the H2 model: y ~ two lines in step (break from the pooled two-lines test) +
    nearby exposure + controls + r, on rows that have an earlier video in the same session.
    Supported if the coefficient of r (per standard deviation) is negative and its 95%
    bootstrap interval excludes zero."""
    d = df[np.isfinite(df[r_col].to_numpy(float)) & np.isfinite(df[f_col].to_numpy(float))]
    zs, zf, zr = _z(d["s"]), _z(d[f_col]), _z(d[r_col])
    y, Z, users = d["y"].to_numpy(float), d[CONTROLS].to_numpy(float), d["user_id"].to_numpy()
    c = stats.two_lines(zs, y, np.column_stack([zf, Z]), users)["c"]
    hi = zs >= c
    X = np.column_stack([np.ones(len(d)), np.where(hi, 0, zs - c), np.where(hi, zs - c, 0), hi.astype(float), zf, Z, zr])
    full = stats.fit(X, y, users)
    boot = stats.ViewerBootstrap(users, seed)
    draws = []
    for _ in range(n_boot):
        idx, _cl = boot.draw()
        draws.append(stats.fit(X[idx], y[idx], None, start=full.beta).beta[-1])
    ci = stats.interval(draws, 0.95)
    return {"coef": float(full.beta[-1]), "ci95": ci, "se_clustered": float(full.se[-1]),
            "supported": bool(full.beta[-1] < 0 and ci[1] < 0), "break": float(c), "n": int(len(d)),
            "rows_without_session_history": int(len(df) - len(d))}


# ---------------------------------------------------------------- H7

def _cv_two_stage(base_cols, extra_cols, d, y, folds, probe_test, probe_train):
    """Held-out predictions for the baseline (controls + seen creator + probe) and for the
    baseline plus `extra_cols`, with the probe score built so no model sees its own viewers."""
    base = d[base_cols].to_numpy(float)
    extra = np.column_stack([_z(d[c]) for c in extra_cols])
    p_base, p_full = np.empty(len(y)), np.empty(len(y))
    for k in np.unique(folds):
        test = folds == k
        tr_probe = probe_train[int(k)][~test] if probe_train is not None else probe_test[~test]
        Xtr = np.column_stack([np.ones((~test).sum()), base[~test], tr_probe])
        Xte = np.column_stack([np.ones(test.sum()), base[test], probe_test[test]])
        p_base[test] = stats.predict(Xte, stats.fit(Xtr, y[~test]).beta)
        Xtr2, Xte2 = np.column_stack([Xtr, extra[~test]]), np.column_stack([Xte, extra[test]])
        p_full[test] = stats.predict(Xte2, stats.fit(Xtr2, y[~test]).beta)
    return p_base, p_full


def h7(df: pd.DataFrame, f_col: str = "f", n_boot: int = 1000, seed: int = 0,
       probe_train: dict | None = None, extra=("s", "f", "r")) -> dict:
    """Add s, f and r to the baseline (controls, seen-creator flag, content-only probe) and
    compare held-out log-loss over 5 folds split by viewer. Supported if the 95% bootstrap
    interval of the gain excludes zero on the positive side. The AUC gain is reported beside it.
    Rows without recent similarity (first video of a session) are left out of both models.
    A table with no `seen_creator` column (a dataset with no creator id) runs without the flag;
    the baseline used is returned."""
    extra = [f_col if c == "f" else c for c in extra]
    ok = np.isfinite(df[extra].to_numpy(float)).all(axis=1)
    d = df[ok]
    y, users = d["y"].to_numpy(float), d["user_id"].to_numpy()
    folds = _folds(d, seed)
    pt = {k: v[ok] for k, v in probe_train.items()} if probe_train is not None else None
    baseline = CONTROLS + (["seen_creator"] if "seen_creator" in d else [])
    p_base, p_full = _cv_two_stage(baseline, extra, d, y, folds, d["probe"].to_numpy(float), pt)
    gain_rows = stats.row_log_loss(y, p_base) - stats.row_log_loss(y, p_full)
    boot = stats.ViewerBootstrap(users, seed)
    g_draws, a_draws = [], []
    for _ in range(n_boot):
        idx, _cl = boot.draw()
        g_draws.append(gain_rows[idx].mean())
        a_draws.append(stats.auc(y[idx], p_full[idx]) - stats.auc(y[idx], p_base[idx]))
    ci, auc_ci = stats.interval(g_draws, 0.95), stats.interval(a_draws, 0.95)
    a0, a1 = stats.auc(y, p_base), stats.auc(y, p_full)
    return {"gain_log_loss": float(gain_rows.mean()), "ci95": ci, "supported": bool(ci[0] > 0),
            "log_loss_base": stats.log_loss(y, p_base), "log_loss_full": stats.log_loss(y, p_full),
            "auc_base": a0, "auc_full": a1, "gain_auc": float(a1 - a0), "auc_ci95": auc_ci, "n": int(len(d)),
            "added": list(extra), "baseline": list(baseline)}


# ---------------------------------------------------------------- H1

def h1(df: pd.DataFrame, f_col: str = "f", n_boot: int = 1000, seed: int = 0) -> dict:
    """Own history against another viewer's. Two models, each controls + step + nearby
    exposure, one with the viewer's own scores and one with the scores against the partner's
    history (`s_other`, `f_other`); 5 folds split by viewer. Supported if the 95% bootstrap
    interval of (log-loss with other history - log-loss with own history) lies above zero."""
    f_other = "f_other" if f_col == "f" else f"{f_col}_other"
    cols = ["s", f_col, "s_other", f_other]
    d = df[np.isfinite(df[cols].to_numpy(float)).all(axis=1)]
    y, users = d["y"].to_numpy(float), d["user_id"].to_numpy()
    folds = _folds(d, seed)
    Z = d[CONTROLS].to_numpy(float)
    ones = np.ones(len(d))
    p_own = stats.cv_predict(np.column_stack([ones, Z, d["s"], d[f_col]]).astype(float), y, folds)
    p_oth = stats.cv_predict(np.column_stack([ones, Z, d["s_other"], d[f_other]]).astype(float), y, folds)
    p_ctl = stats.cv_predict(np.column_stack([ones, Z]), y, folds)
    diff = stats.row_log_loss(y, p_oth) - stats.row_log_loss(y, p_own)
    ci = _boot_mean_ci(diff, users, n_boot, seed)
    return {"diff_log_loss": float(diff.mean()), "ci95": ci, "supported": bool(ci[0] > 0),
            "log_loss_own": stats.log_loss(y, p_own), "log_loss_other": stats.log_loss(y, p_oth),
            "log_loss_controls_only": stats.log_loss(y, p_ctl),
            "auc_own": stats.auc(y, p_own), "auc_other": stats.auc(y, p_oth), "n": int(len(d)),
            "rows_without_partner_scores": int(len(df) - len(d))}
