"""Simulate a Feed Accent wave-1 dataset under H1 and fit the confirmatory model in Python.

Run with the creative-harness venv:

    ~/Documents/creative-harness/.venv/bin/python analysis/simulate_and_fit.py
    ~/Documents/creative-harness/.venv/bin/python analysis/simulate_and_fit.py --calibrate 100

What it does
------------
1. Builds 80 stimuli (40 per audience pool) with a within-pool standardised relative-familiarity
   score d, a duration of 10-45 s, and toy embeddings for the H5 similarity manipulation.
2. Simulates participants on a fixed-time 8-minute feed: a pool-balanced random order with
   designed similar / dissimilar triplets (H5), two warm-up videos, two instructed checks placed
   by elapsed time, buffering, autoplay errors, and a recognition probe. Recruits until 55 per
   segment pass the preregistered exclusions. The number of videos each person sees is an
   outcome of how long they dwell, not a design constant.
3. Fits the confirmatory H1 model four ways:
   a. BinomialBayesMixedGLM (variational Bayes) with crossed variance components: participant
      intercept, participant slopes on d and pool, video intercept, video slope on viewer.
      This is the closest Python gets to the preregistered glmer model. It cannot estimate
      random-effect correlations, and mean-field VB is known to understate posterior SDs.
   b. Logistic GLM with two-way (participant and video) cluster-robust SEs. Population-averaged,
      so its coefficient is attenuated relative to the conditional GLMM coefficient.
   c. GEE clustered on participant only. Shown because it is the tempting wrong answer: it
      ignores the video crossing and is anticonservative for viewer x d.
   d. min-F' (Clark 1973), the conservative by-participant + by-video check from power-sim/.
4. Fits the secondary H5 model (similarity to the previous video) with VB.
5. With --calibrate R, repeats 1-3 R times under b = 0 and b = 0.3 and reports the rejection
   rates, so the Python approximations' type-I error can be checked rather than assumed.

Calibration result (2026-12-09, 100 waves per condition, one-sided alpha .05, ~34 videos/person):
false-positive rate VB 0.09, two-way GLM 0.04, GEE 0.06, min-F' 0.00; power at b = 0.3:
0.93, 0.89, 0.90, 0.74. VB is unbiased but its posterior SD is ~20% too small, so it is not used
for inference. The two-way cluster-robust GLM is the calibrated Python cross-check.

The preregistered primary analysis is R / lme4::glmer (analysis/confirmatory.R), because Python
has no maximum-likelihood GLMM with crossed random slopes. This script is the simulation and a
cross-check, and it writes the simulated CSV that confirmatory.R reads.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

warnings.filterwarnings("ignore")
expit = lambda x: 1.0 / (1.0 + np.exp(-x))
HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- assumptions (logit scale)
P = dict(
    n_vid=80, feed_s=480.0, per_segment=55,
    b0=0.4,            # base rate of staying past 3 s ~ 60% (pilot will re-estimate)
    match=0.4,         # H1a: own-pool advantage (manipulation check)
    sd_p=1.0, sd_v=1.0,  # participant and video intercept SDs
    sd_pd=0.2,         # participant slope on d
    sd_ppool=0.2,      # participant slope on pool
    sd_vg=0.4,         # video x viewer-group idiosyncratic taste
    b_pos=-0.005,      # drift per trial
    b_dur=-0.2,        # per SD of log duration
    b_h5=-0.15,        # H5: per SD of similarity to the previous video (habituation)
    p_inattentive=0.12,
    transition_s=0.6,
)
CHECK_TIMES = (150.0, 330.0)   # instructed checks: first slot after these elapsed seconds


# ---------------------------------------------------------------- stimuli
def make_stimuli(rng, b_fam):
    n = P["n_vid"]
    half = n // 2
    pool = np.r_[np.full(half, 0.5), np.full(n - half, -0.5)]          # +0.5 = segment A sphere
    d = np.r_[rng.standard_normal(half), rng.standard_normal(n - half)]
    d[:half] = (d[:half] - d[:half].mean()) / d[:half].std()            # within-pool standardised
    d[half:] = (d[half:] - d[half:].mean()) / d[half:].std()
    dur = np.clip(np.exp(rng.normal(np.log(24), 0.4, n)), 10, 45)
    # toy embeddings: 8 sub-topic clusters, so that near neighbours exist for H5 runs
    centres = rng.standard_normal((8, 32))
    emb = centres[rng.integers(0, 8, n)] + 0.9 * rng.standard_normal((n, 32))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    sim = emb @ emb.T
    meansim = (sim.sum(1) - 1) / (n - 1)
    return pd.DataFrame(dict(vid=np.arange(n), pool=pool, d=d, dur=dur,
                             w=rng.normal(0, P["sd_v"], n), t=rng.normal(0, P["sd_vg"], n),
                             meansim=meansim)), sim


def feed_order(rng, stim, sim):
    """Pool-balanced random order built from similar / dissimilar triplets (H5)."""
    n = len(stim)
    pool = stim.pool.values
    left = set(range(n))
    order, run_type = [], []
    nA = nB = 0

    def ok(j):
        a, b = nA + (pool[j] > 0), nB + (pool[j] < 0)
        return abs(a - b) <= 2

    while left:
        kind = rng.choice(["similar", "dissimilar"])
        for k in range(3):
            if not left:
                break
            cand = [j for j in left if ok(j)] or list(left)
            if k == 0 or not order:
                j = rng.choice(cand)
            else:
                s = np.array([sim[order[-1], c] for c in cand])
                q = max(1, len(cand) // 4)
                idx = np.argsort(s)[-q:] if kind == "similar" else np.argsort(s)[:q]
                j = cand[rng.choice(idx)]
            order.append(j); run_type.append(kind); left.discard(j)
            nA += pool[j] > 0; nB += pool[j] < 0
    return order


# ---------------------------------------------------------------- one participant session
def run_session(rng, pid, viewer, stim, sim, b_fam, simprev_mu, simprev_sd):
    attentive = rng.random() > P["p_inattentive"]
    u = rng.normal(0, P["sd_p"]); sd_ = rng.normal(0, P["sd_pd"]); sp = rng.normal(0, P["sd_ppool"])
    order = feed_order(rng, stim, sim)
    clock = 2 * (8 + P["transition_s"])           # two fixed warm-up videos, not analysed
    checks_done, checks_passed = 0, 0
    prev, rows, trial = None, [], 0
    logdur_mu, logdur_sd = np.log(stim.dur).mean(), np.log(stim.dur).std()
    for j in order:
        if clock >= P["feed_s"]:
            break
        after_check = False
        if checks_done < 2 and clock >= CHECK_TIMES[checks_done]:
            checks_passed += rng.random() < (0.97 if attentive else 0.3)
            checks_done += 1
            clock += 6 + P["transition_s"]
            after_check = True
        v = stim.iloc[j]
        simprev = np.nan if (prev is None or after_check) else sim[prev, j]
        sp_z = 0.0 if np.isnan(simprev) else (simprev - simprev_mu) / simprev_sd
        eta = (P["b0"] + u + v.w + P["match"] * (viewer * v.pool > 0)
               + b_fam * viewer * v.d          # viewer = +-0.5, so b_fam = A-minus-B gap per SD of d
               + sd_ * v.d + sp * v.pool + v.t * viewer
               + P["b_pos"] * trial + P["b_dur"] * (np.log(v.dur) - logdur_mu) / logdur_sd
               + P["b_h5"] * sp_z)
        stay = rng.random() < (expit(eta) if attentive else 0.5)
        buf = rng.exponential(0.15) + (rng.random() < 0.04) * rng.uniform(1.0, 3.0)
        autoplay_err = rng.random() < 0.01
        hidden = rng.random() < 0.01
        if not stay:
            dwell = rng.uniform(0.3, 2.99)
        elif rng.random() < 0.5:
            dwell = v.dur * (1 + (rng.random() < 0.15) * rng.uniform(0, 1))   # loops, cap 2x
        else:
            dwell = rng.uniform(3.0, v.dur)
        idle = (not attentive) and rng.random() < 0.2
        if idle:
            dwell = 2 * v.dur                                                  # auto-advance
        clock += dwell + buf + P["transition_s"]
        rows.append(dict(pid=pid, viewer=viewer, vid=int(v.vid), pool=v.pool, d=v.d, dur=v.dur,
                         trial=trial, stay3=int(stay), dwell=dwell, buffer_first3=min(buf, 3.0),
                         autoplay_error=int(autoplay_err), hidden=int(hidden),
                         auto_advanced=int(idle), simprev=simprev, meansim=v.meansim))
        prev = j; trial += 1
    rec_acc = 0.85 if attentive else 0.5
    recog = rng.binomial(8, rec_acc)
    excluded = (checks_passed == 0) or (recog <= 4)
    return rows, dict(pid=pid, viewer=viewer, attentive=attentive, checks_passed=checks_passed,
                      recognition=recog, excluded=excluded, n_trials=len(rows))


def simulate(seed, b_fam):
    rng = np.random.default_rng(seed)
    stim, sim = make_stimuli(rng, b_fam)
    iu = np.triu_indices(len(stim), 1)
    simprev_mu, simprev_sd = sim[iu].mean(), sim[iu].std()   # b_h5 is per SD of random-pair similarity
    rows, people, pid = [], [], 0
    for viewer in (0.5, -0.5):
        kept = 0
        while kept < P["per_segment"]:
            r, info = run_session(rng, pid, viewer, stim, sim, b_fam, simprev_mu, simprev_sd)
            people.append(info)
            if not info["excluded"]:
                rows += r; kept += 1
            pid += 1
    df = pd.DataFrame(rows)
    ppl = pd.DataFrame(people)
    # preregistered trial-level exclusions
    df["excluded_trial"] = ((df.autoplay_error == 1) | (df.hidden == 1) | (df.buffer_first3 > 1.0)
                            | (df.auto_advanced == 1)).astype(int)
    a = df[df.excluded_trial == 0].copy()
    a["pos_z"] = (a.trial - a.trial.mean()) / a.trial.std()
    a["logdur_z"] = (np.log(a.dur) - np.log(a.dur).mean()) / np.log(a.dur).std()
    a["simprev_z"] = (a.simprev - a.simprev.mean()) / a.simprev.std()
    a["meansim_z"] = (a.meansim - a.meansim.mean()) / a.meansim.std()
    a.attrs["h5_true_per_sd"] = P["b_h5"] * a.simprev.std() / simprev_sd  # designed runs widen the spread
    return df, a, ppl


# ---------------------------------------------------------------- fits
FORMULA = "stay3 ~ viewer * d + viewer * pool + pos_z + logdur_z"


def fit_vb(a):
    vc = {"pid": "0 + C(pid)", "pid_d": "0 + C(pid):d", "pid_pool": "0 + C(pid):pool",
          "vid": "0 + C(vid)", "vid_viewer": "0 + C(vid):viewer"}
    m = BinomialBayesMixedGLM.from_formula(FORMULA, vc, a)
    r = m.fit_vb()
    names = list(m.exog_names)
    out = {n: (r.fe_mean[i], r.fe_sd[i]) for i, n in enumerate(names)}
    vcs = dict(zip(m.vcp_names, np.exp(r.vcp_mean)))
    return out, vcs


def fit_glm_twoway(a):
    m = smf.glm(FORMULA, a, family=sm.families.Binomial())
    r = m.fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([a.pid.values, a.vid.values])})
    return {n: (r.params[n], r.bse[n]) for n in r.params.index}


def fit_gee(a):
    m = smf.gee(FORMULA, "pid", a, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable())
    r = m.fit()
    return {n: (r.params[n], r.bse[n]) for n in r.params.index}


def min_f_prime(a):
    """One-sided min-F' for viewer x d (conservative), as in power-sim/power_sim.py."""
    slopes, grp = [], []
    for pid, g in a.groupby("pid"):
        if g.d.var() > 0 and len(g) >= 5:
            slopes.append(np.cov(g.d, g.stay3, bias=True)[0, 1] / g.d.var(ddof=0))
            grp.append(g.viewer.iloc[0])
    slopes, grp = np.array(slopes), np.array(grp)
    t1 = stats.ttest_ind(slopes[grp > 0], slopes[grp < 0])
    df1 = len(slopes) - 2
    byv = a.groupby(["vid", "viewer"]).stay3.mean().unstack()
    meta = a.groupby("vid")[["pool", "d"]].first().loc[byv.index]
    diff = (byv[0.5] - byv[-0.5]).values
    X = np.column_stack([np.ones(len(diff)), meta.pool.values, meta.d.values])
    ok = ~np.isnan(diff)
    X, diff = X[ok], diff[ok]
    beta, *_ = np.linalg.lstsq(X, diff, rcond=None)
    resid = diff - X @ beta
    df2 = len(diff) - 3
    se = np.sqrt(resid @ resid / df2 * np.linalg.inv(X.T @ X)[2, 2])
    t2 = beta[2] / se
    if t1.statistic <= 0 or t2 <= 0:
        return 1.0, t1.statistic, t2
    F1, F2 = t1.statistic ** 2, t2 ** 2
    minf = F1 * F2 / (F1 + F2)
    dfm = (F1 + F2) ** 2 / (F1 ** 2 / df2 + F2 ** 2 / df1)
    p_one = stats.f.sf(minf, 1, dfm) / 2          # one-sided: both components positive
    return p_one, t1.statistic, t2


def fit_h5(a):
    h = a.dropna(subset=["simprev_z"])
    vc = {"pid": "0 + C(pid)", "pid_s": "0 + C(pid):simprev_z", "vid": "0 + C(vid)"}
    m = BinomialBayesMixedGLM.from_formula("stay3 ~ simprev_z + meansim_z + pos_z + logdur_z", vc, h)
    r = m.fit_vb()
    i = list(m.exog_names).index("simprev_z")
    return r.fe_mean[i], r.fe_sd[i], len(h)


# ---------------------------------------------------------------- reporting
def one_sided_p(est, se):
    return stats.norm.sf(est / se)


def report(seed, b_fam, write_csv=True):
    t0 = time.time()
    df, a, ppl = simulate(seed, b_fam)
    print(f"=== Simulated wave 1 (seed {seed}, true b_fam = {b_fam}) ===")
    rec = ppl.groupby("viewer").size()
    print(f"Recruited {len(ppl)} ({rec.get(0.5,0)} segment A, {rec.get(-0.5,0)} segment B); "
          f"excluded {int(ppl.excluded.sum())} ({ppl.excluded.mean():.0%}); analysable "
          f"{(~ppl.excluded).sum()}")
    kept = ppl[~ppl.excluded]
    q = kept.n_trials.quantile([0.25, 0.5, 0.75]).values
    print(f"Videos seen per analysable person in 8 min: median {q[1]:.0f} (IQR {q[0]:.0f}-{q[2]:.0f})")
    print(f"Trials: {len(df)} logged, {int(df.excluded_trial.sum())} excluded at trial level "
          f"({df.excluded_trial.mean():.1%}), {len(a)} analysed; stay-past-3s rate {a.stay3.mean():.2f}")
    viewers = a.groupby(["vid", "viewer"]).size().unstack()
    print(f"Viewers per video per segment: median {np.median(viewers.values):.0f}")
    if write_csv:
        out = HERE / "simulated_wave1.csv"
        a.to_csv(out, index=False)
        print(f"Wrote {out.relative_to(HERE.parent)} for analysis/confirmatory.R")

    print("\n--- H1 confirmatory model:", FORMULA)
    print("    random: participant (1 + d + pool), video (1 + viewer)")
    vb, vcs = fit_vb(a)
    for term, label in [("viewer:pool", "H1a manipulation check (viewer x pool)"),
                        ("viewer:d", "H1b theory test (viewer x d)")]:
        est, se = vb[term]
        lo90, hi90 = est - 1.645 * se, est + 1.645 * se
        print(f"  VB-GLMM  {label}: b = {est:.3f}, posterior SD {se:.3f}, "
              f"90% interval [{lo90:.3f}, {hi90:.3f}], one-sided p ~ {one_sided_p(est, se):.4f}")
    est, se = vb["viewer:d"]
    lo90, hi90 = est - 1.645 * se, est + 1.645 * se
    verdict = ("SUPPORTED (90% lower bound > 0)" if lo90 > 0 else
               "EQUIVALENT to zero within +-0.3 (TOST)" if (lo90 > -0.3 and hi90 < 0.3) else
               "INCONCLUSIVE")
    print(f"  H1b decision rule on VB interval: {verdict}")
    print("  VB variance-component SDs:", {k: round(float(v), 2) for k, v in vcs.items()})
    g2 = fit_glm_twoway(a)
    e, s = g2["viewer:d"]
    print(f"  GLM two-way cluster-robust (population-averaged): viewer:d = {e:.3f} (SE {s:.3f}), "
          f"one-sided p = {one_sided_p(e, s):.4f}")
    ge = fit_gee(a)
    e, s = ge["viewer:d"]
    print(f"  GEE clustered on participant only (anticonservative): viewer:d = {e:.3f} (SE {s:.3f}), "
          f"one-sided p = {one_sided_p(e, s):.4f}")
    p, t1, t2 = min_f_prime(a)
    print(f"  min-F' (conservative): by-participant t = {t1:.2f}, by-video t = {t2:.2f}, one-sided p = {p:.4f}")

    print("\n--- H5 secondary model: stay3 ~ simprev_z + meansim_z + pos_z + logdur_z,"
          " random: participant (1 + simprev_z), video (1)")
    e, s, n = fit_h5(a)
    print(f"  true b_h5 per analysed SD ~ {a.attrs['h5_true_per_sd']:.3f}; VB estimate {e:.3f} (SD {s:.3f}), two-sided p ~ "
          f"{2 * stats.norm.sf(abs(e / s)):.4f}, n = {n} trials")
    print(f"\n(fit time {time.time() - t0:.1f} s)")


def calibrate(reps, seed0=1000):
    print(f"\n=== Calibration: {reps} simulated waves per condition, one-sided alpha = .05 ===")
    for b in (0.0, 0.3):
        hits = dict(vb=0, glm2=0, gee=0, minf=0)
        ses, ests = [], []
        t0 = time.time()
        for r in range(reps):
            _, a, _ = simulate(seed0 + r + (0 if b == 0 else 50_000), b)
            e, s = fit_vb(a)[0]["viewer:d"]; ests.append(e); ses.append(s)
            hits["vb"] += one_sided_p(e, s) < 0.05
            e, s = fit_glm_twoway(a)["viewer:d"]; hits["glm2"] += one_sided_p(e, s) < 0.05
            e, s = fit_gee(a)["viewer:d"]; hits["gee"] += one_sided_p(e, s) < 0.05
            hits["minf"] += min_f_prime(a)[0] < 0.05
        label = "type-I error" if b == 0 else "power"
        print(f"true b = {b}: {label}: " + ", ".join(f"{k} {v / reps:.2f}" for k, v in hits.items())
              + f" | VB mean estimate {np.mean(ests):.3f}, empirical SD of estimates "
              f"{np.std(ests):.3f} vs mean VB posterior SD {np.mean(ses):.3f} "
              f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260120)
    ap.add_argument("--b-fam", type=float, default=0.3)
    ap.add_argument("--calibrate", type=int, default=0, help="replications per condition")
    args = ap.parse_args()
    report(args.seed, args.b_fam)
    if args.calibrate:
        calibrate(args.calibrate)
