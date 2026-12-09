import json

import pytest

from harness.corpus import cli
from harness.corpus.store import Store


def run(argv, capsys):
    code = cli.main(argv)
    return code, capsys.readouterr()


def test_collect_all_in_fake_mode_reports_every_topic(fake_env, tmp_path, capsys):
    code, out = run(["collect", "--topic", "all", "--budget", "12", "--data-dir", str(tmp_path)], capsys)
    assert code == 0
    for name in ("skincare", "devtools", "fitness", "personal_finance", "food"):
        assert name in out.out
    assert "calls used: " in out.out
    rows = [json.loads(line) for line in (tmp_path / "monid_calls.jsonl").read_text().splitlines()]
    assert 0 < len(rows) <= 12


def test_collect_named_topics_only(fake_env, tmp_path, capsys):
    code, _ = run(["collect", "--topic", "food,fitness", "--budget", "4", "--data-dir", str(tmp_path)], capsys)
    assert code == 0
    assert set(Store(tmp_path).status()) == {"food", "fitness"}


def test_unknown_topic_is_an_error(fake_env, tmp_path, capsys):
    code, out = run(["collect", "--topic", "gardening", "--budget", "4", "--data-dir", str(tmp_path)], capsys)
    assert code == 2 and "gardening" in out.err


def test_status_shows_counts_and_call_usage(fake_env, tmp_path, capsys):
    run(["collect", "--topic", "food", "--budget", "3", "--data-dir", str(tmp_path)], capsys)
    code, out = run(["status", "--data-dir", str(tmp_path)], capsys)
    assert code == 0
    assert "food" in out.out and "videos" in out.out
    assert "Monid calls: 3 in the last hour" in out.out


def test_forget_removes_a_creator(fake_env, tmp_path, capsys):
    run(["collect", "--topic", "food", "--budget", "1", "--data-dir", str(tmp_path)], capsys)
    s = Store(tmp_path)
    handle = s.handle(s.videos(topic="food")[0]["creator_id"])
    code, out = run(["forget", handle, "--data-dir", str(tmp_path)], capsys)
    assert code == 0 and "removed" in out.out
    assert handle not in {Store(tmp_path).handle(v["creator_id"]) for v in Store(tmp_path).videos()}


def test_fake_mode_defaults_to_a_separate_data_folder(fake_env):
    assert cli.default_data_dir().name == "fake"


def test_corpus_data_is_gitignored():
    from pathlib import Path

    ignore = (Path(cli.__file__).resolve().parents[2] / ".gitignore").read_text().splitlines()
    assert "corpus/data/" in ignore


def test_import_audience_then_status_lists_segments_apart(fake_env, tmp_path, capsys):
    f = tmp_path / "seed.csv"
    f.write_text("participant_id,url\nP1,https://www.tiktok.com/@fake_creator_01/video/7717300000000000001\n")
    code, out = run(["import-audience", str(f), "--segment", "food_18_24", "--batch", "seed-1",
                     "--data-dir", str(tmp_path / "d")], capsys)
    assert code == 0 and "imported 1" in out.out
    code, out = run(["status", "--data-dir", str(tmp_path / "d")], capsys)
    assert "audience segments" in out.out and "food_18_24" in out.out


def test_export_writes_an_ids_only_release(fake_env, tmp_path, capsys):
    run(["collect", "--topic", "food", "--budget", "2", "--data-dir", str(tmp_path / "d")], capsys)
    code, out = run(["export", "--out", str(tmp_path / "rel"), "--data-dir", str(tmp_path / "d")], capsys)
    assert code == 0
    text = (tmp_path / "rel" / "videos.csv").read_text()
    assert "fake_creator" not in text and "tiktok.com" not in text


def test_embed_prints_the_official_player_url(capsys):
    code, out = run(["embed", "7717300000000000001"], capsys)
    assert code == 0 and out.out.strip().startswith("https://www.tiktok.com/player/v1/7717300000000000001?")
