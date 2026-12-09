import numpy as np
import pytest

from harness.evals import eval1_separation
from harness.taste import Band, band_fit, calibrate_band, familiarity, holdout_split


def _unit_rows(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def _cluster(rng, n, d=16):
    centre = np.zeros(d); centre[0] = 1.0
    return _unit_rows(centre + 0.15 * rng.standard_normal((n, d)))


@pytest.fixture
def clustered_and_far():
    """40 unit vectors near one direction (the ICP's feed) + 50 random unit vectors (off-topic), seed 0."""
    rng = np.random.default_rng(0)
    N = _cluster(rng, 40)
    far = _unit_rows(rng.standard_normal((50, 16)))
    return N, far


def _novelty_vs(S, C):
    """Independent novelty: 1 - cos(row, normalised mean of C)."""
    c = C.mean(axis=0); c = c / np.linalg.norm(c)
    return 1.0 - _unit_rows(S) @ c


# ---------- band_fit ----------

def test_band_fit_shape():
    assert band_fit(0.3, 0.2, 0.4) == 1.0
    assert band_fit(0.5, 0.2, 0.4) == pytest.approx(0.5)
    assert band_fit(0.9, 0.2, 0.4) == 0.0


def test_band_fit_falls_off_below_the_band_too():
    assert band_fit(0.1, 0.2, 0.4) == pytest.approx(0.5)


def test_band_fit_narrow_band_uses_0_02_floor_for_fall_off():
    assert band_fit(0.3, 0.3, 0.3) == 1.0
    assert band_fit(0.31, 0.3, 0.3) == pytest.approx(0.5)


def test_band_fit_rejects_inverted_band():
    with pytest.raises(ValueError):
        band_fit(0.3, 0.4, 0.2)


@pytest.mark.parametrize("nov", [float("nan"), float("inf")])
def test_band_fit_rejects_non_finite_novelty(nov):
    with pytest.raises(ValueError):
        band_fit(nov, 0.2, 0.4)


# ---------- calibrate_band ----------

def test_calibrate_orders_low_below_high(clustered_and_far):
    N, far = clustered_and_far
    low, high, N_train, collapsed = calibrate_band(N, far)
    assert low < high and len(N_train) == int(round(len(N) * 0.8)) and not collapsed


def test_calibrate_edges_are_the_exact_percentiles(clustered_and_far):
    """low = 75th pct of held-out novelty, high = 25th pct of far novelty, both vs N_train only."""
    N, far = clustered_and_far
    band = calibrate_band(N, far)
    train, held = holdout_split(N, 0.2, 0)
    assert isinstance(band, Band) and np.array_equal(band.N_train, train)
    assert band.low == pytest.approx(np.percentile(_novelty_vs(held, train), 75), rel=1e-9)
    assert band.high == pytest.approx(np.percentile(_novelty_vs(far, train), 25), rel=1e-9)
    assert band.high - band.low > 0.02 and not band.collapsed


def test_calibrate_centroid_excludes_heldout_rows(clustered_and_far):
    N, far = clustered_and_far
    band = calibrate_band(N, far)
    train, held = holdout_split(N, 0.2, 0)
    assert not ({tuple(r) for r in held} & {tuple(r) for r in band.N_train})
    leaky = np.percentile(_novelty_vs(held, N), 75)  # centroid built from all of N
    assert band.low == pytest.approx(np.percentile(_novelty_vs(held, train), 75), rel=1e-9)
    assert band.low != pytest.approx(leaky, rel=1e-6)


def test_calibrate_is_seeded(clustered_and_far):
    N, far = clustered_and_far
    a, b = calibrate_band(N, far, seed=3), calibrate_band(N, far, seed=3)
    assert (a.low, a.high) == (b.low, b.high) and np.array_equal(a.N_train, b.N_train)


def test_calibrate_collapsed_band_is_flagged_and_midpoint_pm_001():
    """Far set identical to the feed -> typical and far novelty coincide; band is mid ± 0.01."""
    v = np.zeros(4); v[0] = 1.0
    N = np.stack([v] * 10)
    band = calibrate_band(N, np.stack([v] * 10))
    assert band.collapsed
    assert band.high - band.low == pytest.approx(0.02) and (band.low + band.high) / 2 == pytest.approx(0.0, abs=1e-9)


def test_calibrate_rejects_feed_under_two_items(clustered_and_far):
    N, far = clustered_and_far
    with pytest.raises(ValueError, match="1"):
        calibrate_band(N[:1], far)


def test_calibrate_rejects_empty_far_set(clustered_and_far):
    N, far = clustered_and_far
    with pytest.raises(ValueError, match="0"):
        calibrate_band(N, far[:0])


def test_holdout_split_partitions_N(clustered_and_far):
    N, _ = clustered_and_far
    train, held = holdout_split(N, 0.2, 0)
    assert len(train) == 32 and len(held) == 8
    rows = {tuple(r) for r in N}
    assert {tuple(r) for r in train} | {tuple(r) for r in held} == rows


# ---------- Eval 1 ----------

def test_eval1_passes_on_separable_data(clustered_and_far):
    out = eval1_separation(*clustered_and_far)
    assert out["passed"] and out["nov_passed"]
    assert out["n_held"] == 8 and out["n_far"] == 50
    assert out["auc_fam"] > 0.95 and out["auc_nov"] > 0.95


def test_eval1_auc_is_share_of_pairs(clustered_and_far):
    """auc_fam = share of (held, far) pairs where held is more familiar (ties 0.5);
    auc_nov = share where held is less novel."""
    N, far = clustered_and_far
    out = eval1_separation(N, far)
    train, held = holdout_split(N, 0.2, 0)
    h = np.array([familiarity(x, train) for x in held]); f = np.array([familiarity(x, train) for x in far])
    auc = np.mean((h[:, None] > f[None, :]) + 0.5 * (h[:, None] == f[None, :]))
    assert out["auc_fam"] == pytest.approx(auc)
    hn, fn = _novelty_vs(held, train), _novelty_vs(far, train)
    assert out["auc_nov"] == pytest.approx(np.mean((hn[:, None] < fn[None, :]) + 0.5 * (hn[:, None] == fn[None, :])))


def test_eval1_shows_no_separation_for_a_fresh_sample_of_the_feed(clustered_and_far):
    N, _ = clustered_and_far
    fresh = _cluster(np.random.default_rng(1), 50)
    out = eval1_separation(N, fresh)
    assert abs(out["gap"]) < 0.02


def test_eval1_rejects_far_set_that_shares_rows_with_feed(clustered_and_far):
    N, far = clustered_and_far
    with pytest.raises(ValueError, match="shares"):
        eval1_separation(N, np.vstack([far, N[:3]]))


def test_eval1_rejects_feed_under_two_items(clustered_and_far):
    N, far = clustered_and_far
    with pytest.raises(ValueError):
        eval1_separation(N[:1], far)
