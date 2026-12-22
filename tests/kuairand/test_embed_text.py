import numpy as np
import pandas as pd
import pytest

from harness.kuairand import embed_text as et
from tests.kuairand.fixtures import log_row, write_dataset


def test_make_text_joins_caption_and_cover_text():
    assert et.make_text("  #food  good ", "cover") == "#food  good\ncover"
    assert et.make_text("only caption", float("nan")) == "only caption"
    assert et.make_text(None, " cover ") == "cover"
    assert et.make_text(float("nan"), "") == ""


def test_load_captions_keeps_only_the_wanted_videos(tmp_path):
    root = write_dataset(tmp_path, [log_row(1, 10, 0), log_row(1, 11, 1)], [], [log_row(1, 5, 2, is_rand=1)],
                         captions={10: ("ten", "x"), 11: ("", ""), 5: ("five", "")})
    caps = et.load_captions(root / "raw" / "captions" / "kuairand_video_captions.csv", [5, 10, 11, 999], chunksize=2)
    assert dict(zip(caps.video_id, caps.text)) == {5: "five", 10: "ten\nx", 11: ""}
    assert dict(zip(caps.video_id, caps.duration)) == {5: 10_000.0, 10: 10_000.0, 11: 10_000.0}


def test_fake_embeddings_are_unit_length_repeatable_and_share_words():
    a, b, c = et.fake_embed(["food clip 1", "food clip 2", "cars and roads"])
    assert np.linalg.norm(a) == pytest.approx(1.0)
    assert np.allclose(et.fake_embed(["food clip 1"])[0], a)
    assert a @ b > a @ c


def test_embed_refuses_real_models_in_fake_mode_and_uses_the_fake(fake_env):
    out = et.embed(["food clip 1", "dance"], "bge-m3")
    assert out.shape == (2, et.FAKE_DIM)


def test_embed_outside_fake_mode_does_not_silently_fake(monkeypatch):
    called = {}
    monkeypatch.setattr(et, "_embed_real", lambda texts, key, **kw: called.setdefault("n", len(texts)) and np.zeros((len(texts), 4)))
    et.embed(["a", "b"], "bge-m3")
    assert called["n"] == 2


def test_store_maps_videos_to_rows_and_skips_videos_without_text(tmp_path, fake_env):
    caps = pd.DataFrame({"video_id": [7, 3, 9, 4], "text": ["food clip", "", "dance clip", "food clip"]})
    store = et.build_store(tmp_path / "s", caps, "bge-m3")
    assert len(store) == 3 and store.dim == et.FAKE_DIM
    rows = store.rows_for([3, 4, 7, 9, 123])
    assert list(rows >= 0) == [False, True, True, True, False]
    E = store.matrix()
    assert np.allclose(E[rows[1]], E[rows[2]], atol=1e-3)          # same text, same vector
    assert np.linalg.norm(np.asarray(E[rows[3]], float)) == pytest.approx(1.0, abs=1e-2)
    assert store.meta["model"] == "bge-m3" and store.meta["videos_without_text"] == 1


def test_store_is_reused_from_disk_without_embedding_again(tmp_path, fake_env, monkeypatch):
    caps = pd.DataFrame({"video_id": [1, 2], "text": ["food", "dance"]})
    first = et.build_store(tmp_path / "s", caps, "e5-large")
    monkeypatch.setattr(et, "embed", lambda *a, **k: (_ for _ in ()).throw(AssertionError("embedded twice")))
    again = et.build_store(tmp_path / "s", caps, "e5-large")
    assert np.array_equal(np.asarray(first.matrix()), np.asarray(again.matrix()))


def test_store_refuses_a_cache_built_for_other_videos_or_another_model(tmp_path, fake_env):
    et.build_store(tmp_path / "s", pd.DataFrame({"video_id": [1], "text": ["food"]}), "bge-m3")
    with pytest.raises(ValueError):
        et.build_store(tmp_path / "s", pd.DataFrame({"video_id": [1, 2], "text": ["food", "x"]}), "bge-m3")
    with pytest.raises(ValueError):
        et.build_store(tmp_path / "s", pd.DataFrame({"video_id": [1], "text": ["food"]}), "e5-large")


def test_shuffled_rows_is_a_seeded_permutation_of_the_embedded_videos(tmp_path, fake_env):
    caps = pd.DataFrame({"video_id": list(range(20)), "text": [f"w{i}" for i in range(20)]})
    store = et.build_store(tmp_path / "s", caps, "bge-m3")
    a = store.rows_for(list(range(20)), shuffle_seed=1)
    assert sorted(a) == list(range(20)) and list(a) != list(range(20))
    assert list(a) == list(store.rows_for(list(range(20)), shuffle_seed=1))


def test_load_captions_repairs_rows_whose_caption_was_split_at_a_comma(tmp_path):
    # Seen in the real file (about 0.4% of rows): `id,first part,duration,second part`.
    root = write_dataset(tmp_path, [log_row(1, 10, 0)], [], [], captions={10: ("ten", "cover")})
    path = root / "raw" / "captions" / "kuairand_video_captions.csv"
    with open(path, "a") as f:
        f.write("777,first part,95333.0,second part \n778,only part,,tail part\n")
    caps = et.load_captions(path, [10, 777, 778])
    assert dict(zip(caps.video_id, caps.text)) == {10: "ten\ncover", 777: "first part second part", 778: "only part tail part"}
    assert caps.duration[caps.video_id == 777].iloc[0] == 95333.0
    assert np.isnan(caps.duration[caps.video_id == 778].iloc[0])
    assert caps.attrs["repaired_rows"] == 2


def test_weight_file_is_picked_from_the_snapshot_and_hashed(tmp_path):
    import hashlib

    snap = tmp_path / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "pytorch_model.bin").write_bytes(b"weights-as-bin")
    picked = et.pick_weights(snap)
    assert picked.name == "pytorch_model.bin"
    assert et.describe_weights(picked) == {"revision": "abc123", "file": "pytorch_model.bin", "bytes": 14,
                                           "sha256": hashlib.sha256(b"weights-as-bin").hexdigest()}
    (snap / "model.safetensors").write_bytes(b"weights-as-safetensors")
    assert et.pick_weights(snap).name == "model.safetensors"       # the loader's own preference, made explicit
    (snap / "model.safetensors").unlink()
    (snap / "pytorch_model.bin").unlink()
    with pytest.raises(FileNotFoundError):
        et.pick_weights(snap)
