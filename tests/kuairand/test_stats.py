import numpy as np
import pytest

from harness.kuairand import stats


def _logit_data(n=3000, seed=0, groups=60):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    g = rng.integers(0, groups, n)
    u = rng.standard_normal(groups)[g] * 0.5
    p = 1 / (1 + np.exp(-(X @ np.array([-0.3, 0.8, -0.5, 0.0]) + u)))
    return X, (rng.random(n) < p).astype(float), g


def test_logit_fit_matches_statsmodels():
    import statsmodels.api as sm
    X, y, g = _logit_data()
    fit = stats.fit(X, y, groups=g)
    ref = sm.Logit(y, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": g, "use_correction": False})
    G = len(np.unique(g))
    assert fit.beta == pytest.approx(ref.params, abs=1e-6)
    assert fit.se == pytest.approx(ref.bse * np.sqrt(G / (G - 1)), rel=1e-4)


def test_gaussian_fit_matches_least_squares():
    X, y, g = _logit_data()
    yc = X @ np.array([1.0, 2.0, 0.0, -1.0]) + np.random.default_rng(1).standard_normal(len(X))
    fit = stats.fit(X, yc, groups=g, family="gaussian")
    assert fit.beta == pytest.approx(np.linalg.lstsq(X, yc, rcond=None)[0], abs=1e-8)
    assert np.all(fit.se > 0)


def test_auc_and_log_loss_match_sklearn():
    from sklearn.metrics import log_loss, roc_auc_score
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.4).astype(int)
    p = np.clip(rng.random(500) * 0.6 + y * 0.2, 0.01, 0.99)
    p[:50] = 0.5  # ties
    assert stats.auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert stats.log_loss(y, p) == pytest.approx(log_loss(y, p))
    assert stats.row_log_loss(y, p).mean() == pytest.approx(log_loss(y, p))


def test_viewer_folds_keep_each_viewer_in_one_fold():
    g = np.repeat(np.arange(50), 7)
    folds = stats.viewer_folds(g, k=5, seed=0)
    assert all(len(set(folds[g == v])) == 1 for v in range(50))
    assert sorted(np.bincount(folds)) == [70] * 5
    assert np.array_equal(folds, stats.viewer_folds(g, k=5, seed=0))
    assert not np.array_equal(folds, stats.viewer_folds(g, k=5, seed=1))


def test_bootstrap_draws_whole_viewers_with_replacement():
    g = np.array([5, 5, 5, 9, 9, 2])
    boot = stats.ViewerBootstrap(g, seed=0)
    idx, cl = boot.draw()
    assert len(np.unique(cl)) == 3                         # three draws, numbered apart even if repeated
    for c in np.unique(cl):
        rows = idx[cl == c]
        assert len(set(g[rows])) == 1 and len(rows) == (g == g[rows[0]]).sum()
    a = [stats.ViewerBootstrap(g, seed=3).draw()[0].tolist() for _ in range(2)]
    assert a[0] == a[1]


def test_percentile_interval():
    lo, hi = stats.interval(np.arange(1001), level=0.95)
    assert (lo, hi) == pytest.approx((25, 975))


def test_cv_predictions_come_from_models_that_never_saw_the_viewer():
    X, y, g = _logit_data(n=2000, groups=40)
    folds = stats.viewer_folds(g, k=5, seed=0)
    p = stats.cv_predict(X, y, folds)
    assert p.shape == y.shape and np.all((p > 0) & (p < 1))
    k = 2
    beta = stats.fit(X[folds != k], y[folds != k]).beta
    assert p[folds == k] == pytest.approx(stats.predict(X[folds == k], beta))


def _peak_data(n, peak, slope=1.2, seed=0, kind="peak"):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    z = rng.standard_normal(n)
    g = rng.integers(0, 200, n)
    if kind == "peak":
        eta = -slope * np.abs(x - peak)
    elif kind == "valley":
        eta = slope * np.abs(x - peak) - 1.0
    elif kind == "rising":
        eta = np.log(x - x.min() + 0.05)      # rises and flattens, never turns down
    else:
        eta = np.zeros(n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(eta + 0.5 * z)))).astype(float)
    return x, y, z[:, None], g


def test_two_lines_finds_a_planted_peak_near_its_place():
    x, y, Z, g = _peak_data(6000, peak=0.3)
    r = stats.two_lines(x, y, Z, g)
    assert r["shape"] == "peak"
    assert r["b_low"] > 0 and r["b_high"] < 0 and r["p_low"] < 0.05 and r["p_high"] < 0.05
    assert abs(r["c"] - 0.3) < 0.35
    assert np.quantile(x, 0.1) <= r["c"] <= np.quantile(x, 0.9)


def test_two_lines_moves_with_the_peak():
    lo = stats.two_lines(*_peak_data(6000, peak=-0.4, seed=1))
    hi = stats.two_lines(*_peak_data(6000, peak=0.4, seed=2))
    assert hi["c"] - lo["c"] > 0.4


def test_two_lines_does_not_call_a_flattening_rise_a_peak():
    r = stats.two_lines(*_peak_data(6000, peak=0, kind="rising"))
    assert not (r["b_low"] > 0 and r["b_high"] < 0 and r["p_high"] < 0.05)


def test_two_lines_reports_a_valley_as_a_valley():
    r = stats.two_lines(*_peak_data(6000, peak=0.0, kind="valley"))
    assert r["shape"] == "valley" and r["b_low"] < 0 and r["b_high"] > 0


def test_two_lines_works_for_a_continuous_outcome():
    x, _, Z, g = _peak_data(4000, peak=0.2)
    rng = np.random.default_rng(5)
    y = -np.abs(x - 0.2) + 0.3 * Z[:, 0] + rng.standard_normal(len(x)) * 0.5
    r = stats.two_lines(x, y, Z, g, family="gaussian")
    assert r["b_low"] > 0 and r["b_high"] < 0 and r["p_low"] < 0.05 and r["p_high"] < 0.05


def test_interrupted_regression_gives_the_two_slopes_at_a_fixed_break():
    x, y, Z, g = _peak_data(6000, peak=0.3)
    r = stats.interrupted(x, y, Z, 0.3, g)
    assert r["b_low"] == pytest.approx(1.2, abs=0.25) and r["b_high"] == pytest.approx(-1.2, abs=0.25)


def _moving_data(c0=0.2, d=0.4, slope=1.0, corr=-0.6, n_viewers=400, per=40, seed=0, kind="peak", family="logit"):
    """A peak in x whose place is c0 + d * f, with x and f correlated as step and nearby
    exposure are in the data."""
    rng = np.random.default_rng(seed)
    n = n_viewers * per
    g = np.repeat(np.arange(n_viewers), per)
    x = rng.standard_normal(n)
    f = corr * x + np.sqrt(1 - corr**2) * rng.standard_normal(n)
    z = rng.standard_normal(n)
    shape = -slope * np.abs(x - c0 - d * f) if kind == "peak" else -0.5 * x
    eta = 0.3 + shape + 0.4 * f + 0.5 * z
    if family == "gaussian":
        return x, f, eta + rng.standard_normal(n) * 0.5, z[:, None], g
    return x, f, (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float), z[:, None], g


def test_moving_break_recovers_a_planted_peak_and_how_far_it_moves():
    x, f, y, Z, g = _moving_data(c0=0.2, d=0.4)
    r = stats.moving_break(x, f, y, Z, g)
    assert r["c0"] == pytest.approx(0.2, abs=0.15) and r["d"] == pytest.approx(0.4, abs=0.15)
    assert r["b_low"] > 0 > r["b_high"] and r["p_low"] < 0.05 and r["p_high"] < 0.05
    assert 0 < r["se_d"] < 0.1 and abs(r["d"] - 0.4) < 3 * r["se_d"]


def test_moving_break_reads_the_sign_of_the_movement():
    r = stats.moving_break(*_moving_data(c0=0.0, d=-0.4, seed=1))
    assert r["d"] + 1.96 * r["se_d"] < 0


def test_moving_break_sees_no_movement_when_the_peak_stays_put():
    # step and nearby exposure correlated at -0.7, the case where comparing break points between
    # thirds reads movement that is not there
    hits = 0
    for seed in range(6):
        r = stats.moving_break(*_moving_data(c0=0.1, d=0.0, corr=-0.7, seed=10 + seed))
        hits += abs(r["d"]) > 1.96 * r["se_d"]
        assert abs(r["d"]) < 0.2
    assert hits <= 1


def test_moving_break_without_a_bend_gives_no_evidence_of_movement():
    r = stats.moving_break(*_moving_data(kind="line", seed=3))
    assert not (r["b_low"] > 0 > r["b_high"] and r["p_low"] < 0.05 and r["p_high"] < 0.05)
    assert np.isfinite(r["d"]) and np.isfinite(r["c0"])


def test_moving_break_works_for_a_continuous_outcome_and_restarts_from_a_given_start():
    x, f, y, Z, g = _moving_data(c0=-0.1, d=0.3, family="gaussian", seed=4)
    r = stats.moving_break(x, f, y, Z, g, family="gaussian")
    assert r["c0"] == pytest.approx(-0.1, abs=0.1) and r["d"] == pytest.approx(0.3, abs=0.1)
    again = stats.moving_break(x, f, y, Z, g, family="gaussian", start=(r["c0"], r["d"]))
    assert again["d"] == pytest.approx(r["d"], abs=1e-3)
