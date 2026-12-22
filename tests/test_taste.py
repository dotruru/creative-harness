import numpy as np
import pytest

from harness import taste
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


# --- recent similarity and the Gate 1 fallback (docs/framework.md) ---

def test_recent_similarity_is_mean_cosine_to_last_k():
    from harness.taste import recent_similarity
    S = np.stack([unit([0, 1]), unit([1, 0]), unit([1, 1])])  # time order, oldest first
    x = unit([1, 0])
    assert recent_similarity(x, S, k=2) == pytest.approx((1.0 + np.cos(np.pi / 4)) / 2)
    assert recent_similarity(x, S, k=1) == pytest.approx(np.cos(np.pi / 4))


def test_recent_similarity_uses_all_when_fewer_than_k():
    from harness.taste import recent_similarity
    S = np.stack([unit([0, 1]), unit([1, 0])])
    assert recent_similarity(unit([1, 0]), S, k=5) == pytest.approx(0.5)


def test_recent_similarity_is_nan_with_no_earlier_video():
    from harness.taste import recent_similarity
    assert np.isnan(recent_similarity(unit([1, 0]), np.empty((0, 2))))


def test_recent_similarity_ignores_vector_length():
    from harness.taste import recent_similarity
    S = np.array([[3.0, 0.0], [0.0, 2.0]])
    assert recent_similarity(np.array([5.0, 0.0]), S) == pytest.approx(0.5)


def test_recent_similarity_default_k_is_five():
    from harness.taste import recent_similarity
    S = np.stack([unit([0, 1])] * 3 + [unit([1, 0])] * 5)
    assert recent_similarity(unit([1, 0]), S) == pytest.approx(1.0)


def test_cosine_to_each_returns_one_value_per_row():
    from harness.taste import cosine_to_each
    S = np.stack([unit([1, 0]), unit([0, 1]), unit([-1, 0])])
    assert cosine_to_each(unit([1, 0]), S) == pytest.approx([1.0, 0.0, -1.0])
    assert cosine_to_each(unit([1, 0]), np.empty((0, 2))).shape == (0,)


def test_recent_share_counts_videos_within_the_threshold():
    from harness.taste import recent_share
    R = np.stack([unit([1, 0]), unit([1, 0.1]), unit([0, 1]), unit([-1, 0])])
    assert recent_share(unit([1, 0]), R, threshold=0.9) == pytest.approx(0.5)
    assert np.isnan(recent_share(unit([1, 0]), np.empty((0, 2)), threshold=0.9))


def test_share_within_skips_missing_values():
    from harness.taste import share_within
    assert share_within(np.array([0.95, 0.2, np.nan, np.nan]), 0.9) == pytest.approx(0.5)
    assert np.isnan(share_within(np.array([np.nan, np.nan]), 0.9))


def test_prefix_scores_equal_novelty_and_familiarity_on_each_prefix():
    rng = np.random.default_rng(0)
    H = rng.standard_normal((60, 16))
    H[7] = 0.0                                             # a zero vector in the history
    X = rng.standard_normal((9, 16))
    X[8] = 0.0                                             # and a zero item
    n_before = np.array([60, 0, 1, 3, 30, 59, 8, 30, 20])
    s, f = taste.prefix_scores(X, H, n_before)
    for i, n in enumerate(n_before):
        assert s[i] == pytest.approx(taste.novelty(X[i], H[:n]), abs=1e-12)
        assert f[i] == pytest.approx(taste.familiarity(X[i], H[:n]), abs=1e-12)
    f2 = taste.prefix_scores(X, H, n_before, k=2)[1]
    assert f2[4] == pytest.approx(taste.familiarity(X[4], H[:30], k=2), abs=1e-12)


def test_prefix_scores_can_leave_one_history_item_out_per_row():
    rng = np.random.default_rng(1)
    H = rng.standard_normal((40, 12))
    X = rng.standard_normal((5, 12))
    n_before = np.array([40, 25, 25, 10, 1])
    exclude = np.array([3, 30, 24, -1, 0])                 # 30 lies beyond the prefix of 25: nothing to leave out
    s, f = taste.prefix_scores(X, H, n_before, exclude=exclude)
    for i, (n, ex) in enumerate(zip(n_before, exclude)):
        keep = np.ones(n, bool)
        if 0 <= ex < n:
            keep[ex] = False
        assert s[i] == pytest.approx(taste.novelty(X[i], H[:n][keep]), abs=1e-12)
        assert f[i] == pytest.approx(taste.familiarity(X[i], H[:n][keep]), abs=1e-12)
