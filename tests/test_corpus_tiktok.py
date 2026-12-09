import pytest

from harness.corpus.tiktok import embed_url, page_url, parse_video_url


def test_embed_url_uses_the_official_player_with_chrome_hidden():
    assert embed_url("7717300000000000001") == (
        "https://www.tiktok.com/player/v1/7717300000000000001"
        "?autoplay=1&controls=0&description=0&music_info=0&rel=0")


def test_embed_url_options_override_defaults():
    url = embed_url("7717300000000000001", autoplay=0, loop=1)
    assert "autoplay=0" in url and "loop=1" in url and "description=0" in url


@pytest.mark.parametrize("bad", ["", "12ab", "../x", "123?x=1", "7717300000000000001/"])
def test_embed_url_rejects_anything_but_a_numeric_id(bad):
    with pytest.raises(ValueError):
        embed_url(bad)


@pytest.mark.parametrize("url,expected", [
    ("https://www.tiktok.com/@fake_creator_01/video/7717300000000000001",
     ("fake_creator_01", "7717300000000000001")),
    ("https://m.tiktok.com/@fake.creator_02/video/7717300000000000002?is_from_webapp=1&sender_device=pc",
     ("fake.creator_02", "7717300000000000002")),
    ("tiktok.com/@fake_creator_03/video/7717300000000000003/", ("fake_creator_03", "7717300000000000003")),
    ("https://vm.tiktok.com/ZMabcdef/", None),
    ("https://www.youtube.com/shorts/abc", None),
    ("https://www.tiktok.com/@fake_creator_04/photo/7717300000000000004", None),
])
def test_parse_video_url(url, expected):
    assert parse_video_url(url) == expected


def test_page_url():
    assert page_url("@fake_creator_01", "7717300000000000001") == \
        "https://www.tiktok.com/@fake_creator_01/video/7717300000000000001"
