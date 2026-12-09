import numpy as np
import pytest

from harness.evals import eval1_separation
from harness.taste import band_fit, calibrate_band, holdout_split


@pytest.fixture
def clustered_and_far():
    """40 unit vectors near one direction (the ICP's feed) + 50 random unit vectors (off-topic), seed 0."""
    rng = np.random.default_rng(0)
    d = 16
    centre = np.zeros(d); centre[0] = 1.0
    N = centre + 0.15 * rng.standard_normal((40, d))
    far = rng.standard_normal((50, d))
    unit = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)
    return unit(N), unit(far)


def test_band_fit_shape():
    assert band_fit(0.3, 0.2, 0.4) == 1.0
    assert band_fit(0.5, 0.2, 0.4) == pytest.approx(0.5)
    assert band_fit(0.9, 0.2, 0.4) == 0.0


def test_band_fit_falls_off_below_the_band_too():
    assert band_fit(0.1, 0.2, 0.4) == pytest.approx(0.5)


def test_band_fit_zero_width_band_is_finite():
    assert band_fit(0.3, 0.3, 0.3) == 1.0
    assert np.isfinite(band_fit(0.5, 0.3, 0.3))


def test_calibrate_orders_low_below_high(clustered_and_far):
    N, far = clustered_and_far
    low, high, N_train = calibrate_band(N, far)
    assert low < high and len(N_train) == int(round(len(N) * 0.8))


def test_calibrate_is_seeded(clustered_and_far):
    N, far = clustered_and_far
    a, b = calibrate_band(N, far, seed=3), calibrate_band(N, far, seed=3)
    assert a[:2] == b[:2] and np.array_equal(a[2], b[2])


def test_calibrate_collapsed_band_becomes_midpoint_pm_001():
    """Far set identical to the feed -> typical and far novelty coincide; band is mid ± 0.01."""
    v = np.zeros(4); v[0] = 1.0
    N = np.stack([v] * 10)
    low, high, _ = calibrate_band(N, np.stack([v] * 10))
    assert np.isfinite(low) and np.isfinite(high)
    assert high - low == pytest.approx(0.02) and (low + high) / 2 == pytest.approx(0.0, abs=1e-9)


def test_holdout_split_partitions_N(clustered_and_far):
    N, _ = clustered_and_far
    train, held = holdout_split(N, 0.2, 0)
    assert len(train) == 32 and len(held) == 8
    rows = {tuple(r) for r in N}
    assert {tuple(r) for r in train} | {tuple(r) for r in held} == rows


def test_eval1_passes_on_separable_data(clustered_and_far):
    assert eval1_separation(*clustered_and_far)["passed"]


def test_eval1_fails_when_far_set_is_the_feed(clustered_and_far):
    N, _ = clustered_and_far
    out = eval1_separation(N, N)
    assert not out["passed"] and out["heldout_fam_mean"] < out["far_fam_mean"]
