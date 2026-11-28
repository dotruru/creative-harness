import numpy as np
import pytest
from PIL import Image

from harness.embed import embed_images


@pytest.fixture
def tmp_images(tmp_path):
    paths = []
    for i, c in enumerate([(255, 0, 0), (0, 128, 255), (20, 200, 40)]):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (256, 256), c).save(p)
        paths.append(p)
    return paths


@pytest.mark.slow
def test_embed_shapes(tmp_images):
    E = embed_images(tmp_images, "clip")
    assert E.shape[0] == len(tmp_images) and np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["dreamsim", "dinov2"])
def test_embed_other_kinds_normalised(tmp_images, kind):
    E = embed_images(tmp_images, kind)
    assert E.shape[0] == len(tmp_images) and np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-4)


@pytest.mark.slow
def test_clip_architecture_matches_pretrained_weights(tmp_images, recwarn):
    from harness import embed

    embed._load.cache_clear()
    embed_images(tmp_images[:1], "clip")
    assert not [w for w in recwarn if "QuickGELU mismatch" in str(w.message)]
