import json

import numpy as np
import pytest

from harness import taste
from harness.kuairand import scores
from harness.kuairand.embed_text import Store
from harness.segmm import loader, store
from tests.segmm.fixtures import DIM, row, write_features, write_log


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _segments(photos, seed=1, n_max=5):
    rng = np.random.default_rng(seed)
    return {p: rng.normal(size=(int(rng.integers(1, n_max + 1)), DIM)) + 3.0 for p in photos}


def test_a_photo_store_is_read_by_the_shared_store_class(tmp_path):
    vecs = np.eye(DIM)[:3] * 2.0
    st = store.build_photo_store(tmp_path / "s", np.array([30, 10, 20]), vecs, {"source": "test"})
    assert isinstance(st, Store) and len(st) == 3
    rows = st.rows_for([10, 20, 30, 99])
    assert rows[3] == -1 and (rows[:3] >= 0).all()
    got = np.asarray(st.matrix()[rows[:3]], float)
    assert np.allclose(got, np.eye(DIM)[[1, 2, 0]], atol=1e-3)          # stored L2-normalised, keyed by photo id
    assert st.meta["source"] == "test" and st.meta["videos"] == 3 and st.matrix().dtype == np.float16


def test_duplicate_photo_ids_are_refused(tmp_path):
    with pytest.raises(ValueError):
        store.build_photo_store(tmp_path / "s", np.array([1, 1]), np.ones((2, DIM)), {})


def test_pooling_gives_the_normalised_mean_of_each_photos_segments_across_parts(tmp_path):
    seg = _segments(range(100, 140))
    total = sum(len(v) for v in seg.values())
    parts, index, _ = write_features(tmp_path, seg, part_rows=[7, total - 7 - 11 + 4, 11], extra_lines=4)
    st = store.pool_segments(parts, index, tmp_path / "pooled", dim=DIM, chunk_rows=5, log=lambda *_: None)
    assert len(st) == 40
    for p, v in seg.items():
        got = np.asarray(st.matrix()[st.rows_for([p])[0]], float)
        assert np.allclose(got, _unit(v.mean(axis=0)), atol=2e-3)
    assert st.meta["segments"] == total and st.meta["lines"] == total + 4 and st.meta["lines_without_photo"] == 4
    assert st.meta["segments_per_video"]["max"] == max(len(v) for v in seg.values())
    assert [p["rows"] for p in st.meta["parts"]] == [7, total - 18 + 4, 11]
    assert all(len(p["sha256"]) == 64 for p in st.meta["parts"]) and len(st.meta["index_sha256"]) == 64


def test_centred_pooling_takes_out_the_direction_every_video_shares(tmp_path):
    seg = _segments(range(100, 160))                                      # every segment sits near (3, 3, ..., 3)
    total = sum(len(v) for v in seg.values())
    parts, index, _ = write_features(tmp_path, seg, part_rows=[total])
    raw = store.pool_segments(parts, index, tmp_path / "raw", dim=DIM, log=lambda *_: None)
    cen = store.pool_segments(parts, index, tmp_path / "centred", dim=DIM, centre=True, log=lambda *_: None)
    units = np.stack([_unit(v.mean(axis=0)) for v in seg.values()])       # photo ids are already in order
    want = _unit(units - units.mean(axis=0))
    got = np.asarray(cen.matrix()[cen.rows_for(list(seg))], float)
    assert np.allclose(got, want, atol=2e-3)
    mean_cos = lambda M: float((M @ M.T)[np.triu_indices(len(M), 1)].mean())
    assert mean_cos(np.asarray(raw.matrix()[:], float)) > 0.9             # as shipped, every pair looks alike
    assert abs(mean_cos(got)) < 0.05                                      # centred, a random pair is unrelated
    assert cen.meta["centred"] is True and raw.meta["centred"] is False
    assert 0.9 < cen.meta["shared_direction_norm"] <= 1.0                 # how much of a unit vector the shared part is
    with pytest.raises(ValueError, match="different"):                    # a raw store is never mistaken for a centred one
        store.pool_segments(parts, index, tmp_path / "raw", dim=DIM, centre=True, log=lambda *_: None)


def test_pooling_keeps_only_the_photos_asked_for(tmp_path):
    seg = _segments(range(1, 11))
    total = sum(len(v) for v in seg.values())
    parts, index, _ = write_features(tmp_path, seg, part_rows=[total])
    st = store.pool_segments(parts, index, tmp_path / "pooled", dim=DIM, photo_ids=[2, 3, 999], log=lambda *_: None)
    assert len(st) == 2 and st.rows_for([999])[0] == -1
    assert st.meta["photos_asked"] == 3 and st.meta["photos_without_vector"] == 1


def test_pooling_refuses_parts_that_do_not_match_the_index(tmp_path):
    seg = _segments(range(1, 6))
    total = sum(len(v) for v in seg.values())
    parts, index, _ = write_features(tmp_path, seg, part_rows=[total])
    with pytest.raises(ValueError, match="lines"):
        store.pool_segments(parts[:0] + [parts[0]], index, tmp_path / "a", dim=DIM * 2, log=lambda *_: None)   # wrong width
    bad = json.loads(index.read_text())
    bad["77-1"] = total + 5                                               # a line the parts do not hold
    index.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="line"):
        store.pool_segments(parts, index, tmp_path / "b", dim=DIM, log=lambda *_: None)


def test_a_finished_pool_is_reused_and_a_different_one_is_refused(tmp_path):
    seg = _segments(range(1, 6))
    total = sum(len(v) for v in seg.values())
    parts, index, _ = write_features(tmp_path, seg, part_rows=[total])
    first = store.pool_segments(parts, index, tmp_path / "pooled", dim=DIM, log=lambda *_: None)
    again = store.pool_segments(parts, index, tmp_path / "pooled", dim=DIM, log=lambda *_: None)
    assert again.meta == first.meta
    with pytest.raises(ValueError, match="different"):
        store.pool_segments(parts, index, tmp_path / "pooled", dim=DIM, photo_ids=[1, 2], log=lambda *_: None)


def test_parts_must_be_complete_before_pooling(tmp_path):
    seg = _segments(range(1, 6))
    total = sum(len(v) for v in seg.values())
    parts, index, _ = write_features(tmp_path, seg, part_rows=[total])
    with open(parts[0], "ab") as f:
        f.write(b"\x00" * 5)                                              # a download cut off mid-row
    with pytest.raises(ValueError, match="whole"):
        store.pool_segments(parts, index, tmp_path / "pooled", dim=DIM, log=lambda *_: None)


def test_scores_on_segmm_rows_equal_the_taste_functions(tmp_path):
    log = loader.annotate(loader.read_log(write_log(tmp_path, [row(1, 10, 0), row(1, 11, 0), row(1, 12, 3), row(1, 13, 3),
                                                              row(1, 14, 9), row(1, 15, 9)])))
    rows, _ = loader.exposure_rows(log, min_history=0)
    seg = _segments(range(10, 16), seed=4)
    parts, index, _ = write_features(tmp_path, seg, part_rows=[sum(len(v) for v in seg.values())])
    st = store.pool_segments(parts, index, tmp_path / "pooled", dim=DIM, log=lambda *_: None)
    out = scores.score_rows(rows, loader.viewer_arrays(log), st, min_history=0)
    vec = lambda p: np.asarray(st.matrix()[st.rows_for([p])[0]], float)
    H = np.stack([vec(p) for p in (10, 11, 12, 13)])                     # the two earlier batches; video 15 is in its own batch
    last = out[rows.video_id.to_numpy() == 14].iloc[0]
    assert last.s == pytest.approx(taste.novelty(vec(14), H))
    assert last.f == pytest.approx(taste.familiarity(vec(14), H))
    assert last.r == pytest.approx(taste.recent_similarity(vec(14), H))
    assert last.n_emb == 4
    assert out[rows.video_id.to_numpy() == 15].iloc[0].s == pytest.approx(taste.novelty(vec(15), H))


def test_shuffling_deals_the_vectors_out_again_across_photos(tmp_path):
    st = store.build_photo_store(tmp_path / "s", np.arange(50), np.random.default_rng(0).normal(size=(50, DIM)), {})
    plain, shuffled = st.rows_for(np.arange(50)), st.rows_for(np.arange(50), shuffle_seed=3)
    assert sorted(shuffled) == sorted(plain) and (shuffled != plain).mean() > 0.8
