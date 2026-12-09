import sqlite3
from datetime import datetime, timezone

import pytest

from harness.corpus.audience import import_csv
from harness.corpus.store import Store

NOW = datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc)
CSV = """participant_id,segment,url,submitted_at,notes
PROLIFIC_5f2a9c,food_18_24,https://www.tiktok.com/@fake_creator_01/video/7717300000000000001,2026-12-08T10:00:00Z,my aunt's account
PROLIFIC_5f2a9c,food_18_24,https://www.tiktok.com/@fake_creator_02/video/7717300000000000002?lang=en,,
PROLIFIC_77bb01,food_40_55,https://vm.tiktok.com/ZMshort/,,
PROLIFIC_77bb01,food_40_55,https://www.tiktok.com/@fake_creator_03/video/7717300000000000003,,
PROLIFIC_77bb01,food_40_55,https://www.tiktok.com/@fake_creator_03/video/7717300000000000003,,
"""


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


def test_import_keeps_valid_tiktok_links_per_segment(store, tmp_path):
    f = tmp_path / "seed.csv"
    f.write_text(CSV)
    r = import_csv(store, f, batch="seed-1", now=NOW)
    assert r == {"imported": 3, "duplicates": 1, "skipped": 1}
    assert [v["video_id"] for v in store.audience_videos("food_18_24")] == \
        ["7717300000000000001", "7717300000000000002"]
    assert store.audience_status()["food_40_55"] == {"items": 1, "creators": 1}


def test_import_never_stores_participant_ids_or_free_text(store, tmp_path):
    f = tmp_path / "seed.csv"
    f.write_text(CSV)
    import_csv(store, f, batch="seed-1", now=NOW)
    dump = "\n".join(sqlite3.connect(store.db_path).iterdump())
    assert "PROLIFIC_" not in dump and "aunt" not in dump


def test_segment_can_come_from_the_command_line(store, tmp_path):
    f = tmp_path / "seed.csv"
    f.write_text("url\nhttps://www.tiktok.com/@fake_creator_09/video/7717300000000000009\n")
    assert import_csv(store, f, batch="b", now=NOW, segment="food_40_55")["imported"] == 1
    with pytest.raises(ValueError, match="segment"):
        import_csv(store, f, batch="b", now=NOW)
