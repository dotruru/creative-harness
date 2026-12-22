"""Simulation power analysis for the attention-study feed lab (wave 1).

Data-generating model (logit scale), binary outcome = stayed past 3 s:
  eta = b0 + u_p + w_v
        + match_effect * (pool == viewer ICP)          # categorical crossover (H1a)
        + b_fam * g_p * d_v                            # continuous crossover (H1b)
        + s_p * d_v                                    # participant slope on d (noise)
        + t_v * g_p                                    # video-specific group difference (noise)
  g_p = +0.5 (ICP A) / -0.5 (ICP B); d_v = standardised (fam_A - fam_B) *within pool*.
H1b effect: per 1 SD of within-pool relative familiarity, the A-vs-B difference in log-odds is b_fam.

Analysis: min-F' (Clark 1973) combining a by-participant test (per-participant slope on d,
compared between groups) and a by-video test (per-video A-minus-B stay rate regressed on d).
min-F' is conservative relative to a crossed-random-effects GLMM, so these are lower bounds.

H2: quadratic novelty term, a between-video predictor; by-video regression of per-video logit
stay rate on z and z^2 (videos are the unit of replication for a video-level predictor).
"""
import sys
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261209)
expit = lambda x: 1 / (1 + np.exp(-x))


def sim_h1(n_part, n_vid, per_part, b_fam, match=0.4, sd_p=1.0, sd_v=1.0, sd_ps=0.2, sd_vg=0.4,
           b0=0.4, reps=1000):
    hits_minf = hits_item = hits_cat = 0
    half = n_vid // 2
    for _ in range(reps):
        g = np.where(np.arange(n_part) < n_part // 2, 0.5, -0.5)
        pool = np.where(np.arange(n_vid) < half, 0.5, -0.5)  # +0.5 = ICP A pool
        d = np.empty(n_vid)
        d[:half] = rng.standard_normal(half)
        d[half:] = rng.standard_normal(n_vid - half)
        u = rng.normal(0, sd_p, n_part)
        s = rng.normal(0, sd_ps, n_part)
        w = rng.normal(0, sd_v, n_vid)
        t = rng.normal(0, sd_vg, n_vid)
        # each participant sees per_part/2 from each pool, random subset
        seen = np.zeros((n_part, n_vid), bool)
        for i in range(n_part):
            seen[i, rng.choice(half, per_part // 2, replace=False)] = True
            seen[i, half + rng.choice(n_vid - half, per_part // 2, replace=False)] = True
        is_match = (g[:, None] * pool[None, :]) > 0
        eta = (b0 + u[:, None] + w[None, :] + match * is_match
               + b_fam * g[:, None] * d[None, :] + s[:, None] * d[None, :] + t[None, :] * g[:, None])
        y = (rng.random((n_part, n_vid)) < expit(eta)).astype(float)
        y[~seen] = np.nan
        # by-participant: slope of y on d (within-pool centring is already done) per person
        slopes = np.empty(n_part)
        for i in range(n_part):
            m = seen[i]
            dd, yy = d[m], y[i, m]
            slopes[i] = np.cov(dd, yy, bias=True)[0, 1] / dd.var()
        t1 = stats.ttest_ind(slopes[g > 0], slopes[g < 0])
        F1, df1 = t1.statistic ** 2 * np.sign(t1.statistic), n_part - 2
        # by-video: A-minus-B mean stay per video, regressed on d (and pool)
        mA = np.nanmean(y[g > 0], axis=0)
        mB = np.nanmean(y[g < 0], axis=0)
        diff = mA - mB
        X = np.column_stack([np.ones(n_vid), pool, d])
        beta, res, *_ = np.linalg.lstsq(X, diff, rcond=None)
        resid = diff - X @ beta
        df2 = n_vid - 3
        se = np.sqrt(resid @ resid / df2 * np.linalg.inv(X.T @ X)[2, 2])
        t2 = beta[2] / se
        F2 = t2 ** 2 * np.sign(t2)
        p_item = 2 * stats.t.sf(abs(t2), df2)
        if F1 > 0 and F2 > 0:
            minf = F1 * F2 / (F1 + F2)
            dfm = (F1 + F2) ** 2 / (F1 ** 2 / df2 + F2 ** 2 / df1)
            if stats.f.sf(minf, 1, dfm) < 0.05:
                hits_minf += 1
        hits_item += (p_item < 0.05) and t2 > 0
        # categorical crossover: by-video, pool coefficient on A-minus-B difference
        se_c = np.sqrt(resid @ resid / df2 * np.linalg.inv(X.T @ X)[1, 1])
        hits_cat += 2 * stats.t.sf(abs(beta[1] / se_c), df2) < 0.05
    return hits_minf / reps, hits_item / reps, hits_cat / reps


def sim_h2(n_part, n_vid, per_part, b1, b2, sd_p=1.0, sd_v=1.0, b0=0.4, r2_cov=0.0, reps=1000):
    """Quadratic novelty. Novelty sampled stratified-uniform over its range (designed stimuli).
    r2_cov: share of video-intercept variance removed by preregistered covariates."""
    hits = 0
    sd_res = sd_v * np.sqrt(1 - r2_cov)
    for _ in range(reps):
        z = (np.arange(n_vid) + rng.random(n_vid)) / n_vid  # stratified uniform
        z = (z - z.mean()) / z.std()
        w = rng.normal(0, sd_res, n_vid)
        u = rng.normal(0, sd_p, n_part)
        seen = np.zeros((n_part, n_vid), bool)
        for i in range(n_part):
            seen[i, rng.choice(n_vid, per_part, replace=False)] = True
        eta = b0 + u[:, None] + w[None, :] + b1 * z[None, :] + b2 * (z[None, :] ** 2)
        y = (rng.random((n_part, n_vid)) < expit(eta)).astype(float)
        y[~seen] = np.nan
        p = np.clip(np.nanmean(y, axis=0), 0.01, 0.99)
        ly = np.log(p / (1 - p))
        X = np.column_stack([np.ones(n_vid), z, z ** 2])
        beta, *_ = np.linalg.lstsq(X, ly, rcond=None)
        resid = ly - X @ beta
        df = n_vid - 3
        se = np.sqrt(resid @ resid / df * np.linalg.inv(X.T @ X)[2, 2])
        hits += (beta[2] < 0) and (2 * stats.t.sf(abs(beta[2] / se), df) < 0.05)
    return hits / reps


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    print("H1  n_part n_vid per_part b_fam | power_minF' power_byvideo power_categorical(match=0.4)")
    for n_part, n_vid, per in [(120, 80, 40), (140, 80, 40), (140, 120, 40), (150, 120, 40),
                               (140, 60, 40), (140, 80, 60), (300, 120, 40)]:
        for b in [0.1, 0.2, 0.3, 0.4]:
            pm, pi, pc = sim_h1(n_part, n_vid, per, b, reps=reps)
            print(f"H1  {n_part:4d} {n_vid:4d} {per:3d}  {b:.2f} | {pm:.2f} {pi:.2f} {pc:.2f}")
    print("\nH2  n_part n_vid per_part b2 r2_cov | power (one-sided direction, two-sided p)")
    for n_part, n_vid, per in [(140, 80, 40), (140, 120, 40), (300, 200, 40), (500, 300, 40)]:
        for b2 in [-0.1, -0.15, -0.25]:
            for r2 in [0.0, 0.3]:
                print(f"H2  {n_part:4d} {n_vid:4d} {per:3d} {b2:+.2f} {r2:.1f} | "
                      f"{sim_h2(n_part, n_vid, per, 0.1, b2, r2_cov=r2, reps=reps):.2f}")
