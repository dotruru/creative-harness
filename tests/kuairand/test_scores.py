import numpy as np
import pandas as pd
import pytest

from harness import taste
from harness.kuairand import embed_text as et
from harness.kuairand import loader, scores
from tests.kuairand.fixtures import log_row, synthetic_dataset, write_dataset

TOPICS = {10: "food a", 11: "food b", 12: "dance a", 13: "cars a", 14: "food c", 5: "food z", 6: "pets q"}


def _setup(tmp_path, early, rand, captions=None, late=()):
    captions = captions or {v: (t, "") for v, t in TOPICS.items()}
    root = write_dataset(tmp_path, early, list(late), rand, captions=captions)
    log = loader.annotate(loader.read_logs(root / "raw" / "KuaiRand-1K"))
    rows, _ = loader.random_rows(log, min_history=0)
    caps = et.load_captions(root / "raw" / "captions" / "kuairand_video_captions.csv", log.video_id.unique())
    store = et.build_store(tmp_path / "store", caps, "bge-m3")
    return log, rows, store


def _vec(store, video):
    return np.asarray(store.matrix()[store.rows_for([video])[0]], float)


def test_scores_equal_the_taste_functions_on_the_history(tmp_path, fake_env):
    log, rows, store = _setup(tmp_path, [log_row(1, 10, 0), log_row(1, 11, 1), log_row(1, 12, 2), log_row(1, 13, 3)],
                              [log_row(1, 5, 4, is_rand=1)])
    out = scores.score_rows(rows, loader.viewer_arrays(log), store, min_history=0)
    H = np.stack([_vec(store, v) for v in (10, 11, 12, 13)])
    x = _vec(store, 5)
    assert out.s.iloc[0] == pytest.approx(taste.novelty(x, H))
    assert out.f.iloc[0] == pytest.approx(taste.familiarity(x, H))
    assert out.r.iloc[0] == pytest.approx(taste.recent_similarity(x, H))
    assert out.r1.iloc[0] == pytest.approx(taste.recent_similarity(x, H, k=1))
    assert out.n_emb.iloc[0] == 4


def test_history_stops_before_the_row_and_counts_earlier_random_videos(tmp_path, fake_env):
    log, rows, store = _setup(tmp_path, [log_row(1, 10, 0), log_row(1, 12, 5)],
                              [log_row(1, 6, 1, is_rand=1), log_row(1, 5, 2, is_rand=1)])
    out = scores.score_rows(rows, loader.viewer_arrays(log), store, min_history=0)
    second = out[rows.video_id.to_numpy() == 5].iloc[0]
    H = np.stack([_vec(store, 10), _vec(store, 6)])          # video 12 comes later; video 6 was random
    assert second.s == pytest.approx(taste.novelty(_vec(store, 5), H))
    assert second.n_emb == 2


def test_recent_similarity_uses_the_same_session_only(tmp_path, fake_env):
    log, rows, store = _setup(tmp_path, [log_row(1, 10, 0), log_row(1, 12, 1), log_row(1, 13, 100)],
                              [log_row(1, 5, 101, is_rand=1), log_row(1, 6, 200, is_rand=1)])
    out = scores.score_rows(rows, loader.viewer_arrays(log), store, min_history=0)
    a = out[rows.video_id.to_numpy() == 5].iloc[0]
    b = out[rows.video_id.to_numpy() == 6].iloc[0]
    assert a.r == pytest.approx(taste.cosine_to_each(_vec(store, 5), _vec(store, 13)[None])[0])   # only video 13 shares the session
    assert a.n_session == 1
    assert np.isnan(b.r) and b.n_session == 0                              # first video of its session
    assert np.isfinite(b.s)


def test_videos_without_text_are_left_out_and_a_textless_target_is_not_scored(tmp_path, fake_env):
    caps = {10: ("food a", ""), 11: ("", ""), 12: ("dance a", ""), 5: ("food z", ""), 6: ("", "")}
    log, rows, store = _setup(tmp_path, [log_row(1, 10, 0), log_row(1, 11, 1), log_row(1, 12, 2)],
                              [log_row(1, 5, 3, is_rand=1), log_row(1, 6, 4, is_rand=1)], captions=caps)
    out = scores.score_rows(rows, loader.viewer_arrays(log), store, min_history=0)
    a = out[rows.video_id.to_numpy() == 5].iloc[0]
    b = out[rows.video_id.to_numpy() == 6].iloc[0]
    assert a.n_emb == 2 and np.isfinite(a.s)
    assert not b.has_text and np.isnan(b.s) and np.isnan(b.f)


def test_rows_with_too_little_embedded_history_are_flagged_not_scored(tmp_path, fake_env):
    log, rows, store = _setup(tmp_path, [log_row(1, 10, 0), log_row(1, 11, 1)], [log_row(1, 5, 2, is_rand=1)])
    out = scores.score_rows(rows, loader.viewer_arrays(log), store, min_history=3)
    assert out.n_emb.iloc[0] == 2 and np.isnan(out.s.iloc[0])


def test_recent_ten_holds_cosines_to_the_latest_history_videos(tmp_path, fake_env):
    log, rows, store = _setup(tmp_path, [log_row(1, 10, 0), log_row(1, 12, 1)], [log_row(1, 5, 2, is_rand=1)])
    out = scores.score_rows(rows, loader.viewer_arrays(log), store, min_history=0)
    rec = out[[f"rec{i}" for i in range(scores.RECENT_HISTORY)]].iloc[0].to_numpy(float)
    x = _vec(store, 5)
    assert rec[:2] == pytest.approx(taste.cosine_to_each(x, np.stack([_vec(store, 10), _vec(store, 12)])))
    assert np.isnan(rec[2:]).all()


def test_partner_scores_use_the_other_viewers_history_before_the_same_time(tmp_path, fake_env):
    early = [log_row(1, 10, 0), log_row(1, 11, 1),
             log_row(2, 12, 0), log_row(2, 5, 1), log_row(2, 13, 2), log_row(2, 14, 50)]
    log, rows, store = _setup(tmp_path, early, [log_row(1, 5, 3, is_rand=1)])
    va = loader.viewer_arrays(log)
    out = scores.score_rows(rows, va, store, partner={1: 2}, min_history=0)
    H = np.stack([_vec(store, 12), _vec(store, 13)])   # viewer 2 before minute 3, without video 5 itself
    assert out.s.iloc[0] == pytest.approx(taste.novelty(_vec(store, 5), H))
    assert out.f.iloc[0] == pytest.approx(taste.familiarity(_vec(store, 5), H))
    assert out.n_emb.iloc[0] == 2


def test_shuffled_embeddings_change_the_scores_and_repeat_with_the_seed(tmp_path, fake_env):
    root = synthetic_dataset(tmp_path, n_users=4, n_pool=20, n_hist=40, rand_per_user=5)
    log = loader.annotate(loader.read_logs(root / "raw" / "KuaiRand-1K"))
    rows, _ = loader.random_rows(log)
    caps = et.load_captions(root / "raw" / "captions" / "kuairand_video_captions.csv", log.video_id.unique())
    store = et.build_store(tmp_path / "store", caps, "bge-m3")
    va = loader.viewer_arrays(log)
    real = scores.score_rows(rows[rows.keep], va, store)
    sh1 = scores.score_rows(rows[rows.keep], va, store, shuffle_seed=3)
    sh2 = scores.score_rows(rows[rows.keep], va, store, shuffle_seed=3)
    assert not np.allclose(real.s, sh1.s)
    assert np.allclose(sh1.s, sh2.s) and np.allclose(sh1.f, sh2.f)


def test_parallel_scoring_matches_serial(tmp_path, fake_env):
    root = synthetic_dataset(tmp_path, n_users=4, n_pool=20, n_hist=40, rand_per_user=5)
    log = loader.annotate(loader.read_logs(root / "raw" / "KuaiRand-1K"))
    rows, _ = loader.random_rows(log)
    caps = et.load_captions(root / "raw" / "captions" / "kuairand_video_captions.csv", log.video_id.unique())
    store = et.build_store(tmp_path / "store", caps, "bge-m3")
    va = loader.viewer_arrays(log)
    a = scores.score_rows(rows[rows.keep], va, store, n_jobs=1)
    b = scores.score_rows(rows[rows.keep], va, store, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)


def test_partner_is_the_other_viewer_nearest_in_depth(tmp_path, fake_env):
    depth = {1: 100, 2: 104, 3: 500, 4: 498}
    p = scores.nearest_depth_partners(depth, seed=0)
    assert p == {1: 2, 2: 1, 3: 4, 4: 3}
    tie = scores.nearest_depth_partners({1: 10, 2: 12, 3: 8}, seed=0)
    assert tie[1] in (2, 3) and tie == scores.nearest_depth_partners({1: 10, 2: 12, 3: 8}, seed=0)
