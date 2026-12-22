"""The gates of docs/framework.md ("Gates before the confirmatory run"), on development rows.

Gate 0 (data) is assembled in pipeline.py from the loader and the captions. This file holds
Gates 1 to 4. Thresholds that the framework does not give are constants below; each is this
project's choice and was fixed before the development outcomes were joined to any score.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from harness import taste
from harness.kuairand import analysis, stats
from harness.kuairand.scores import REC_COLS

MAX_RHO = 0.8               # Gate 1, from the framework
FALLBACK_QUANTILE = 0.75    # Gate 1 fallback: the "fixed distance" is this quantile of the pooled cosines
COVERAGE_BINS = 8           # Gate 2: equal-width bins across the middle 80% of step
COVERAGE_MIN_ROWS = 50      # Gate 2: rows each third needs in every bin
POWER_SHIFT_SD = 0.5        # Gate 4, from the framework
POWER_TARGET = 0.8          # Gate 4, from the framework
FALSE_ALARM_MAX = 0.10      # Gate 4: above this the rule is flagged as reading movement that is not there
POWER_SHIFTS = (-0.5, 0.0, 0.5)    # the peak moves down with nearby exposure, stays, or moves up (SD of step)
MIN_PEAK_SHARE = 0.20             # false alarms are measurable only if this share of no-shift samples has both peaks


# ---------------------------------------------------------------- Gate 1

def fallback_exposure(df: pd.DataFrame, quantile: float = FALLBACK_QUANTILE) -> tuple[np.ndarray, float]:
    """The one replacement Gate 1 allows: the share of the 10 most recent history videos within
    a fixed distance of the row's video. The framework does not give the distance. Here it is
    the cosine that `quantile` of all (row, recent video) pairs fall below, set from the
    embeddings alone. Returns (values, threshold)."""
    rec = df[REC_COLS].to_numpy(float)
    threshold = float(np.nanquantile(rec, quantile))
    return np.array([taste.share_within(row, threshold) for row in rec]), threshold


def gate1(df: pd.DataFrame) -> dict:
    """Separation: |Spearman(step, nearby exposure)| must be at most 0.8. If not, nearby exposure
    is replaced once by the fallback; if that also fails, H2 is not testable with these scores."""
    rho = float(spearmanr(df["s"], df["f"]).statistic)
    out = {"rho": rho, "pass": bool(abs(rho) <= MAX_RHO), "f_used": "f", "h2_testable": True, "fallback": None}
    if out["pass"]:
        return out
    values, threshold = fallback_exposure(df)
    ok = np.isfinite(values)
    rho2 = float(spearmanr(df["s"].to_numpy()[ok], values[ok]).statistic) if ok.sum() > 2 else float("nan")
    passed = bool(np.isfinite(rho2) and abs(rho2) <= MAX_RHO)
    out["fallback"] = {"rho": rho2, "pass": passed, "threshold": threshold, "values": values,
                       "rows_without_recent_history": int((~ok).sum())}
    out["f_used"] = "f_fallback" if passed else None
    out["h2_testable"] = passed
    return out


# ---------------------------------------------------------------- Gate 2

def gate2(df: pd.DataFrame, f_col: str) -> dict:
    """Coverage: each third of nearby exposure must hold rows across the middle 80% of the step
    range. Read as: at least COVERAGE_MIN_ROWS rows in each of COVERAGE_BINS equal-width bins
    between the 10th and 90th percentile of step over all rows."""
    df = df[np.isfinite(df[f_col].to_numpy(float))]
    s = df["s"].to_numpy(float)
    f = df[f_col].to_numpy(float)
    edges = np.linspace(*np.quantile(s, [0.1, 0.9]), COVERAGE_BINS + 1)
    third = np.digitize(f, np.quantile(f, [1 / 3, 2 / 3]))
    counts = {name: np.histogram(s[third == t], bins=edges)[0].tolist()
              for name, t in (("low", 0), ("middle", 1), ("high", 2))}
    min_rows = int(min(min(c) for c in counts.values()))
    return {"pass": bool(min_rows >= COVERAGE_MIN_ROWS), "min_rows": min_rows, "counts": counts,
            "edges": edges.tolist(), "needed": COVERAGE_MIN_ROWS}


# ---------------------------------------------------------------- Gate 3

def gate3(df: pd.DataFrame, f_col: str, n_boot: int = 1000, seed: int = 0, probe_train: dict | None = None) -> dict:
    """Placebo: `df` holds scores computed from embeddings shuffled across videos. Every effect
    is estimated as in the real run and its 95% interval must include zero."""
    effects = []

    def add(name, est, ci):
        lo, hi = float(ci[0]), float(ci[1])
        effects.append({"effect": name, "estimate": float(est), "ci95": (lo, hi),
                        "includes_zero": bool(np.isnan(lo) or (lo <= 0 <= hi))})

    two = analysis.h2(df, f_col, n_boot=n_boot, seed=seed)
    for third in ("low", "high"):
        for side in ("low", "high"):
            b, se = two[third][f"b_{side}"], two[third][f"se_{side}"]
            add(f"H2 slope, {third} third, {'below' if side == 'low' else 'above'} the break",
                b, (b - 1.96 * se, b + 1.96 * se))
    add("H2 pooled slope of step", two["pooled_slope"], two["pooled_ci95"])
    five = analysis.h5(df, f_col, n_boot=n_boot, seed=seed)
    add("H5 coefficient of r", five["coef"], five["ci95"])
    seven = analysis.h7(df, f_col, n_boot=n_boot, seed=seed, probe_train=probe_train)
    add("H7 gain in log-loss", seven["gain_log_loss"], seven["ci95"])
    if "s_other" in df:
        one = analysis.h1(df, "f", n_boot=n_boot, seed=seed)
        add("H1 difference in log-loss", one["diff_log_loss"], one["ci95"])
    return {"pass": bool(all(e["includes_zero"] for e in effects)), "effects": effects,
            "h2_reading": two["reading"], "n": int(len(df))}


# ---------------------------------------------------------------- Gate 4

class PlantedModel:
    """Simulated outcomes built from the development rows. The log-odds of staying keep the
    fitted effect of the controls and of nearby exposure, and gain an inverted V in step:
    -slope * |step - c|, with c at the median step for the middle third of nearby exposure,
    shift/2 lower for the low third and shift/2 higher for the high third (step in SD).
    The intercept is reset so the mean stay rate matches the development rows."""

    def __init__(self, df: pd.DataFrame, f_col: str):
        df = df[np.isfinite(df[f_col].to_numpy(float))]
        self.zs = analysis._z(df["s"])
        f = df[f_col].to_numpy(float)
        self.third = np.digitize(f, np.quantile(f, [1 / 3, 2 / 3]))
        self.Z = df[analysis.CONTROLS].to_numpy(float)
        self.users = df["user_id"].to_numpy()
        y = df["y"].to_numpy(float)
        self.rate = float(y.mean())
        X = np.column_stack([np.ones(len(df)), self.Z, analysis._z(f)])
        self.base = X @ stats.fit(X, y).beta
        self.c0 = float(np.median(self.zs))
        self.lo80, self.hi80 = (float(v) for v in np.quantile(self.zs, [0.1, 0.9]))
        self._offsets: dict = {}

    def _eta(self, slope: float, shift: float) -> np.ndarray:
        c = self.c0 + shift * (self.third - 1) / 2.0
        eta = self.base - slope * np.abs(self.zs - c)
        key = (slope, shift)
        if key not in self._offsets:
            lo, hi = -20.0, 20.0
            for _ in range(60):                     # bisection on the intercept
                mid = (lo + hi) / 2
                if stats._sigmoid(eta + mid).mean() < self.rate:
                    lo = mid
                else:
                    hi = mid
            self._offsets[key] = (lo + hi) / 2
        return eta + self._offsets[key]

    def draw(self, idx: np.ndarray, slope: float, shift: float, rng) -> np.ndarray:
        p = stats._sigmoid(self._eta(slope, shift)[idx])
        return (rng.random(len(idx)) < p).astype(float)


_MODEL: PlantedModel | None = None


def _init(model: PlantedModel) -> None:
    global _MODEL
    _MODEL = model


def _one_sim(args) -> tuple:
    slope, shift, n_viewers, seed = args
    m = _MODEL
    rng = np.random.default_rng(seed)
    idx, cl = stats.ViewerBootstrap(m.users, seed).draw(n_viewers)
    y = m.draw(idx, slope, shift, rng)
    out = []
    for t in (0, 2):
        k = m.third[idx] == t
        try:
            r = stats.two_lines(m.zs[idx][k], y[k], m.Z[idx][k], cl[k])
            out += [bool(r["shape"] == "peak" and m.lo80 <= r["c"] <= m.hi80), r["c"]]
        except (np.linalg.LinAlgError, ValueError):
            out += [False, np.nan]
    return (*out, len(idx))


def gate4(df: pd.DataFrame, f_col: str, slopes: list[float], n_viewers: int, n_sims: int = 200,
          seed: int = 0, n_jobs: int = 1, shifts=POWER_SHIFTS, verdict_slope: float | None = None) -> dict:
    """Power of the H2 rule at the confirmatory sample size, and its false-alarm rate.

    For each slope (log-odds per SD of step) and each shift (-0.5 SD = the best step shrinks
    with nearby exposure, 0 = it stays put, +0.5 SD = it grows), `n_sims` samples of
    `n_viewers` viewers are drawn from the development viewers with replacement and given
    planted outcomes. The H2 rule is applied to each: a middle peak in both thirds, and a 95%
    interval for delta that excludes zero. To keep this affordable the interval is
    delta +- 1.96 SD, with the SD of delta taken across the simulations of the same setting,
    in place of 1,000 bootstrap resamples inside every simulation. With a planted shift the
    movement must also have the planted sign. With shift 0 the share that "finds movement" is
    a false-alarm rate; it means something only if peaks are found at all, so `rule_valid` is
    None when no no-shift setting has both peaks in MIN_PEAK_SHARE of its samples.

    The framework's H2 reads either sign of delta as support for one of two accounts, so the
    gate's power is the lower of the two directions at `verdict_slope` (default: the largest).
    """
    model = PlantedModel(df, f_col)
    jobs = [(float(sl), float(sh), int(n_viewers), int(seed * 1_000_003 + i * 7919 + a * 101 + b))
            for a, sl in enumerate(slopes) for b, sh in enumerate(shifts) for i in range(n_sims)]
    if n_jobs > 1:
        saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
        os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        try:
            with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init, initargs=(model,)) as pool:
                results = list(pool.map(_one_sim, jobs, chunksize=4))
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    else:
        _init(model)
        results = [_one_sim(j) for j in jobs]
    res = pd.DataFrame(results, columns=["peak_low", "c_low", "peak_high", "c_high", "rows"])
    res["slope"], res["shift"] = [j[0] for j in jobs], [j[1] for j in jobs]
    grid = []
    for (slope, shift), g in res.groupby(["slope", "shift"], sort=True):
        both = (g["peak_low"] & g["peak_high"]).to_numpy()
        delta = (g["c_high"] - g["c_low"]).to_numpy()
        sd = float(np.nanstd(delta[both], ddof=1)) if both.sum() >= 3 else float("nan")
        moved = both & (np.abs(delta) > 1.96 * sd) if np.isfinite(sd) and sd > 0 else np.zeros(len(g), bool)
        right_sign = moved & (np.sign(delta) == np.sign(shift)) if shift != 0 else moved
        grid.append({"slope": float(slope), "shift": float(shift), "power": float(right_sign.mean()),
                     "both_peaks": float(both.mean()), "peak_low": float(g["peak_low"].mean()),
                     "peak_high": float(g["peak_high"].mean()),
                     "delta_mean": float(np.nanmean(delta[both])) if both.any() else float("nan"),
                     "delta_sd": sd, "n_sims": int(len(g))})
    vs = float(max(slopes) if verdict_slope is None else verdict_slope)
    pick = lambda shift: next((r for r in grid if r["slope"] == vs and r["shift"] == shift), None)
    by_direction = {name: (pick(sh)["power"] if pick(sh) else float("nan"))
                    for name, sh in (("shrinks", min(shifts)), ("grows", max(shifts)))}
    power = float(min(by_direction.values()))
    fixed = [r for r in grid if r["shift"] == 0.0]
    seen = [r for r in fixed if r["both_peaks"] >= MIN_PEAK_SHARE]
    at_verdict = pick(0.0)
    worst = max((r["power"] for r in seen), default=float("nan"))
    return {"grid": grid, "n_viewers": int(n_viewers), "rows_per_sim": int(res["rows"].mean()),
            "n_sims": int(n_sims), "verdict_slope": vs, "power": power, "power_by_direction": by_direction,
            "pass": bool(power >= POWER_TARGET),
            "false_alarm": {"rate": float(at_verdict["power"]) if at_verdict else float("nan"), "worst": float(worst),
                            "measurable": bool(seen), "slopes_measured": [r["slope"] for r in seen]},
            "rule_valid": (bool(worst <= FALSE_ALARM_MAX) if seen else None), "shift_sd": POWER_SHIFT_SD}


def _check_sim(args) -> str:
    slope, shift, n_viewers, n_boot, seed, f_col = args
    m = _MODEL
    idx, cl = stats.ViewerBootstrap(m.users, seed).draw(n_viewers)
    y = m.draw(idx, slope, shift, np.random.default_rng(seed))
    sim = pd.DataFrame(m.Z[idx], columns=analysis.CONTROLS)
    sim["user_id"], sim["y"], sim["s"], sim[f_col] = cl, y, m.zs[idx], m.f[idx]
    return analysis.h2(sim, f_col, n_boot=n_boot, seed=seed)["reading"]


def gate4_check(df: pd.DataFrame, f_col: str, slopes: list[float], n_viewers: int, n_sims: int = 10,
                n_boot: int = 100, seed: int = 0, n_jobs: int = 1, shifts=POWER_SHIFTS) -> dict:
    """A check on the shortcut in `gate4`: the full H2 rule, with its bootstrap over viewers,
    run on a few simulated confirmatory samples for each slope and shift. Each case gives the
    readings and the share that read "moving step supported"."""
    model = PlantedModel(df, f_col)
    model.f = df.loc[np.isfinite(df[f_col].to_numpy(float)), f_col].to_numpy(float)
    cases = [(float(sl), float(sh)) for sl in slopes for sh in shifts]
    jobs = [(sl, sh, int(n_viewers), int(n_boot), int(seed * 7 + 31 * i + 1000 * b), f_col)
            for b, (sl, sh) in enumerate(cases) for i in range(n_sims)]
    if n_jobs > 1:
        saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
        os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        try:
            with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init, initargs=(model,)) as pool:
                readings = list(pool.map(_check_sim, jobs))
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    else:
        _init(model)
        readings = [_check_sim(j) for j in jobs]
    out = []
    for b, (sl, sh) in enumerate(cases):
        rs = readings[b * n_sims:(b + 1) * n_sims]
        out.append({"slope": sl, "shift": sh, "readings": rs,
                    "moving": float(np.mean([r == "moving step supported" for r in rs]))})
    return {"n_sims": int(n_sims), "n_boot": int(n_boot), "cases": out}
