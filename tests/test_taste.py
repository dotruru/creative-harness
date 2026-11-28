import numpy as np
import pytest

from harness.taste import familiarity, novelty, returning, score_candidate


def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)


def test_familiarity_is_mean_of_top_k():
    N = np.stack([unit([1,0]), unit([0,1]), unit([1,1])])
    assert familiarity(unit([1,0]), N, k=2) == pytest.approx((1.0 + np.cos(np.pi/4)) / 2)


def test_novelty_zero_at_centroid():
    N = np.stack([unit([1,0.1]), unit([1,-0.1])])
    assert novelty(unit([1,0]), N) == pytest.approx(0.0, abs=1e-9)


def test_returning_positive_when_closer_to_formative():
    N = np.stack([unit([1,0])]*6); F = np.stack([unit([0,1])]*6)
    assert returning(unit([0.2,1]), F, N) > 0


def test_degenerate_sets_are_finite():
    N = np.stack([unit([1,0])]*3)
    for v in (familiarity(unit([0,1]), N), novelty(unit([0,1]), N)):
        assert np.isfinite(v)


def test_fewer_than_k_items_uses_all():
    N = np.stack([unit([1,0]), unit([0,1])])
    assert familiarity(unit([1,0]), N, k=5) == pytest.approx(0.5)


def test_zero_norm_mean_gives_novelty_one():
    N = np.stack([unit([1,0]), unit([-1,0])])
    assert novelty(unit([0,1]), N) == 1.0


def test_score_candidate_per_kind():
    N = np.stack([unit([1,0])]*6); F = np.stack([unit([0,1])]*6)
    refs = {"dreamsim": {"now": N, "formative": F}, "clip": {"now": N, "formative": F}}
    out = score_candidate({"dreamsim": unit([1,0]), "clip": unit([0,1])}, refs)
    assert set(out) == {"dreamsim", "clip"}
    assert out["dreamsim"]["familiarity"] == pytest.approx(1.0) and out["clip"]["returning"] == pytest.approx(1.0)
    assert all(np.isfinite(v) for s in out.values() for v in s.values())
