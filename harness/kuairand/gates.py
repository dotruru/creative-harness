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
POWER_SLOPE = 0.10          # Gate 4: slope of the planted peak on each side, log-odds per SD (framework, change 6)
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

PLACEBO_SHUFFLES = 20        # Gate 3, from the framework (change 5)
PLACEBO_CHANCE = 0.05        # how often a sound rule is wrong on a placebo
PLACEBO_GATE_ERROR = 0.02    # the gate may fail a sound rule at most this often


def placebo_allowed(n_shuffles: int) -> int:
    """How many of `n_shuffles` placebo runs may come out non-null for one rule. The smallest
    count that a rule wrong PLACEBO_CHANCE of the time exceeds in at most PLACEBO_GATE_ERROR of
    gates. For 20 shuffles this is 3 (exceeded in 1.6% of gates), the framework's number."""
    from scipy.stats import binom

    for k in range(n_shuffles + 1):
        if binom.sf(k, n_shuffles, PLACEBO_CHANCE) <= PLACEBO_GATE_ERROR:
            return max(k, 1)
    return n_shuffles


def placebo_readings(df: pd.DataFrame, f_col: str, n_boot: int = 1000, seed: int = 0, probe_train: dict | None = None) -> dict:
    """The four rules on one placebo table: `df` holds scores computed from embeddings shuffled
    across videos. Returns each rule's reading with its estimate and interval."""
    two = analysis.h2(df, f_col, n_boot=n_boot, seed=seed, boot_move=False)
    five = analysis.h5(df, f_col, n_boot=n_boot, seed=seed)
    seven = analysis.h7(df, f_col, n_boot=n_boot, seed=seed, probe_train=probe_train)
    out = {"h2_reading": two["reading"], "h2_null": bool(two["reading"] == "no relation"),
           "h2_pooled_slope": two["pooled_slope"], "h2_pooled_ci95": list(two["pooled_ci95"]),
           "h2_shapes": [two["low"]["shape"], two["high"]["shape"]],
           "h5_supported": bool(five["supported"]), "h5_coef": five["coef"], "h5_ci95": list(five["ci95"]),
           "h7_supported": bool(seven["supported"]), "h7_gain": seven["gain_log_loss"], "h7_ci95": list(seven["ci95"]),
           "h1_supported": None, "n": int(len(df))}
    if "s_other" in df:
        one = analysis.h1(df, "f", n_boot=n_boot, seed=seed)
        out.update(h1_supported=bool(one["supported"]), h1_diff=one["diff_log_loss"], h1_ci95=list(one["ci95"]))
    return out


def gate3(shuffles: list[dict]) -> dict:
    """Placebo: the gate is judged on readings, not on single coefficients. `shuffles` holds one
    `placebo_readings` result per shuffle of the embeddings. It passes if each of these happens
    in at most `placebo_allowed(n)` shuffles: an H2 reading other than "no relation", H1
    supported, H5 supported, H7 supported."""
    n = len(shuffles)
    allowed = placebo_allowed(n)
    hits = {"H2 reading other than no relation": sum(not r["h2_null"] for r in shuffles),
            "H1 supported": sum(bool(r["h1_supported"]) for r in shuffles),
            "H5 supported": sum(bool(r["h5_supported"]) for r in shuffles),
            "H7 supported": sum(bool(r["h7_supported"]) for r in shuffles)}
    return {"pass": bool(all(v <= allowed for v in hits.values())), "hits": hits, "allowed": int(allowed),
            "n_shuffles": int(n), "shuffles": shuffles, "needed_shuffles": PLACEBO_SHUFFLES}


# ---------------------------------------------------------------- Gate 4

class PlantedModel:
    """Simulated outcomes built from the development rows. The log-odds of staying keep the
    fitted effect of the controls and of nearby exposure, and gain an inverted V in step:
    -slope * |step - c|. The break c is a line in nearby exposure through the median step,
    steep enough that its mean in the high third is `shift` SD of step above its mean in the
    low third. That is the quantity delta estimates in the H2 rule.
    The intercept is reset so the mean stay rate matches the development rows."""

    def __init__(self, df: pd.DataFrame, f_col: str):
        df = df[np.isfinite(df[f_col].to_numpy(float))]
        self.zs = analysis._z(df["s"])
        f = df[f_col].to_numpy(float)
        self.f = f
        self.zf = analysis._z(f)
        self.third = np.digitize(f, np.quantile(f, [1 / 3, 2 / 3]))
        self.Z = df[analysis.CONTROLS].to_numpy(float)
        self.users = df["user_id"].to_numpy()
        y = df["y"].to_numpy(float)
        self.rate = float(y.mean())
        X = np.column_stack([np.ones(len(df)), self.Z, analysis._z(f)])
        self.base = X @ stats.fit(X, y).beta
        self.c0 = float(np.median(self.zs))
        self.gap = analysis.third_gap(self.zf, self.third)
        self.lo80, self.hi80 = (float(v) for v in np.quantile(self.zs, [0.1, 0.9]))
        self._offsets: dict = {}

    def _eta(self, slope: float, shift: float) -> np.ndarray:
        c = self.c0 + (shift / self.gap) * self.zf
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


SIM_COLS = ["peak_low", "c_low", "peak_high", "c_high", "delta", "delta_se", "model_peak", "rows"]


def _one_sim(args) -> tuple:
    """One simulated confirmatory sample -> the parts of the H2 rule: a peak in each third
    (two-lines test), and delta with its Wald error from the one model on all rows."""
    slope, shift, n_viewers, seed = args
    m = _MODEL
    rng = np.random.default_rng(seed)
    idx, cl = stats.ViewerBootstrap(m.users, seed).draw(n_viewers)
    y = m.draw(idx, slope, shift, rng)
    zs, zf, Z, third = m.zs[idx], m.zf[idx], m.Z[idx], m.third[idx]
    out = []
    for t in (0, 2):
        k = third == t
        try:
            r = stats.two_lines(zs[k], y[k], Z[k], cl[k])
            out += [bool(r["shape"] == "peak" and m.lo80 <= r["c"] <= m.hi80), r["c"]]
        except (np.linalg.LinAlgError, ValueError):
            out += [False, np.nan]
    try:
        mv = stats.moving_break(zs, zf, y, Z, cl)
        gap = analysis.third_gap(zf, third)
        out += [mv["d"] * gap, mv["se_d"] * abs(gap),
                bool(mv["b_low"] > 0 > mv["b_high"] and mv["p_low"] < 0.05 and mv["p_high"] < 0.05)]
    except (np.linalg.LinAlgError, ValueError):
        out += [np.nan, np.nan, False]
    return (*out, len(idx))


def gate4(df: pd.DataFrame, f_col: str, slopes: list[float], n_viewers: int, n_sims: int = 200,
          seed: int = 0, n_jobs: int = 1, shifts=POWER_SHIFTS, verdict_slope: float | None = None) -> dict:
    """Power of the H2 rule at the confirmatory sample size, and its false-alarm rate.

    For each slope (log-odds per SD of step) and each shift (-0.5 SD = the best step shrinks
    with nearby exposure, 0 = it stays put, +0.5 SD = it grows), `n_sims` samples of
    `n_viewers` viewers are drawn from the development viewers with replacement and given
    planted outcomes. The H2 rule is applied to each: a middle peak in both thirds (two-lines
    test), and a 95% interval for delta that excludes zero, with delta from the one model on
    all rows. To keep this affordable the interval is the Wald interval from the model's
    viewer-clustered error, in place of 1,000 bootstrap resamples inside every simulation;
    `gate4_check` runs the bootstrap on a few samples. With a planted shift the movement must
    also have the planted sign. With shift 0 the share that reads movement is a false alarm.

    Two parts are also reported on their own, because the rule needs both: `moved`, the share
    where delta's interval excludes zero (with the planted sign), whatever the two-lines test
    said; and `model_peak`, the share where the one model itself has a rising then falling
    slope, each significant. Neither is part of the rule.

    The gate is read at `verdict_slope` (default POWER_SLOPE when it is among `slopes`, else the
    largest). Power is the lower of the two directions, because the framework reads either sign
    of delta as support for one of two accounts. The false-alarm rate of the whole rule means
    something only if peaks are found at all: `rule_valid` is None when the no-shift samples at
    the verdict slope have both peaks in under MIN_PEAK_SHARE of cases.
    """
    model = PlantedModel(df, f_col)
    jobs = [(float(sl), float(sh), int(n_viewers), int(seed * 1_000_003 + i * 7919 + a * 101 + b))
            for a, sl in enumerate(slopes) for b, sh in enumerate(shifts) for i in range(n_sims)]
    if n_jobs > 1:
        saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
        os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        try:
            with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init, initargs=(model,)) as pool:
                results = list(pool.map(_one_sim, jobs, chunksize=2))
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    else:
        _init(model)
        results = [_one_sim(j) for j in jobs]
    res = pd.DataFrame(results, columns=SIM_COLS)
    res["slope"], res["shift"] = [j[0] for j in jobs], [j[1] for j in jobs]
    grid = []
    for (slope, shift), g in res.groupby(["slope", "shift"], sort=True):
        both = (g["peak_low"] & g["peak_high"]).to_numpy(bool)
        delta, se = g["delta"].to_numpy(float), g["delta_se"].to_numpy(float)
        excl = np.isfinite(delta) & np.isfinite(se) & (np.abs(delta) > 1.96 * se)
        moved = excl & (np.sign(delta) == np.sign(shift)) if shift != 0 else excl
        grid.append({"slope": float(slope), "shift": float(shift), "power": float((both & moved).mean()),
                     "both_peaks": float(both.mean()), "peak_low": float(g["peak_low"].mean()),
                     "peak_high": float(g["peak_high"].mean()), "moved": float(moved.mean()),
                     "model_peak": float(g["model_peak"].mean()),
                     "model_peak_and_moved": float((g["model_peak"].to_numpy(bool) & moved).mean()),
                     "delta_mean": float(np.nanmean(delta)) if np.isfinite(delta).any() else float("nan"),
                     "delta_sd": float(np.nanstd(delta, ddof=1)) if np.isfinite(delta).sum() >= 3 else float("nan"),
                     "delta_se_mean": float(np.nanmean(se)) if np.isfinite(se).any() else float("nan"),
                     "break_gap_mean": float(np.nanmean((g["c_high"] - g["c_low"]).to_numpy(float))),
                     "n_sims": int(len(g))})
    if verdict_slope is None:
        verdict_slope = POWER_SLOPE if any(abs(sl - POWER_SLOPE) < 1e-12 for sl in slopes) else max(slopes)
    vs = float(verdict_slope)
    pick = lambda shift: next((r for r in grid if r["slope"] == vs and r["shift"] == shift), None)
    by_direction = {name: (pick(sh)["power"] if pick(sh) else float("nan"))
                    for name, sh in (("shrinks", min(shifts)), ("grows", max(shifts)))}
    moved_by_direction = {name: (pick(sh)["moved"] if pick(sh) else float("nan"))
                          for name, sh in (("shrinks", min(shifts)), ("grows", max(shifts)))}
    power = float(min(by_direction.values()))
    fixed = [r for r in grid if r["shift"] == 0.0]
    at_verdict = pick(0.0)
    measurable = bool(at_verdict and at_verdict["both_peaks"] >= MIN_PEAK_SHARE)
    rate = float(at_verdict["power"]) if at_verdict else float("nan")
    return {"grid": grid, "n_viewers": int(n_viewers), "rows_per_sim": int(res["rows"].mean()),
            "n_sims": int(n_sims), "verdict_slope": vs, "power": power, "power_by_direction": by_direction,
            "moved_by_direction": moved_by_direction, "pass": bool(power >= POWER_TARGET),
            "false_alarm": {"rate": rate, "measurable": measurable,
                            "worst": float(max((r["power"] for r in fixed), default=float("nan"))),
                            "moved": float(at_verdict["moved"]) if at_verdict else float("nan"),
                            "moved_worst": float(max((r["moved"] for r in fixed), default=float("nan"))),
                            "max": FALSE_ALARM_MAX},
            "rule_valid": (bool(rate <= FALSE_ALARM_MAX) if measurable else None), "shift_sd": POWER_SHIFT_SD}


def _check_sim(args) -> str:
    slope, shift, n_viewers, n_boot, seed, f_col = args
    m = _MODEL
    idx, cl = stats.ViewerBootstrap(m.users, seed).draw(n_viewers)
    y = m.draw(idx, slope, shift, np.random.default_rng(seed))
    sim = pd.DataFrame(m.Z[idx], columns=analysis.CONTROLS)
    sim["user_id"], sim["y"], sim["s"], sim[f_col] = cl, y, m.zs[idx], m.f[idx]
    return analysis.h2(sim, f_col, n_boot=n_boot, seed=seed, boot_move=False)["reading"]


def gate4_check(df: pd.DataFrame, f_col: str, slopes: list[float], n_viewers: int, n_sims: int = 10,
                n_boot: int = 100, seed: int = 0, n_jobs: int = 1, shifts=POWER_SHIFTS) -> dict:
    """A check on the shortcut in `gate4`: the full H2 rule, with its bootstrap over viewers,
    run on a few simulated confirmatory samples for each slope and shift. Each case gives the
    readings and the share that read "moving step supported"."""
    model = PlantedModel(df, f_col)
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
