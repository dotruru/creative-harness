import json

import pytest

from harness.corpus import cli
from harness.corpus.store import Store


def run(argv, capsys):
    code = cli.main(argv)
    return code, capsys.readouterr()


def test_collect_all_in_fake_mode_reports_every_icp(fake_env, tmp_path, capsys):
    code, out = run(["collect", "--icp", "all", "--budget", "12", "--data-dir", str(tmp_path)], capsys)
    assert code == 0
    for name in ("skincare", "devtools", "fitness", "personal_finance", "food"):
        assert name in out.out
    assert "calls used: " in out.out
    rows = [json.loads(line) for line in (tmp_path / "monid_calls.jsonl").read_text().splitlines()]
    assert 0 < len(rows) <= 12


def test_collect_named_icps_only(fake_env, tmp_path, capsys):
    code, _ = run(["collect", "--icp", "food,fitness", "--budget", "4", "--data-dir", str(tmp_path)], capsys)
    assert code == 0
    assert set(Store(tmp_path).status()) == {"food", "fitness"}


def test_unknown_icp_is_an_error(fake_env, tmp_path, capsys):
    code, out = run(["collect", "--icp", "gardening", "--budget", "4", "--data-dir", str(tmp_path)], capsys)
    assert code == 2 and "gardening" in out.err


def test_status_shows_counts_and_call_usage(fake_env, tmp_path, capsys):
    run(["collect", "--icp", "food", "--budget", "3", "--data-dir", str(tmp_path)], capsys)
    code, out = run(["status", "--data-dir", str(tmp_path)], capsys)
    assert code == 0
    assert "food" in out.out and "videos" in out.out
    assert "Monid calls: 3 in the last hour" in out.out


def test_forget_removes_a_creator(fake_env, tmp_path, capsys):
    run(["collect", "--icp", "food", "--budget", "1", "--data-dir", str(tmp_path)], capsys)
    s = Store(tmp_path)
    handle = s.handle(s.videos(icp="food")[0]["creator_id"])
    code, out = run(["forget", handle, "--data-dir", str(tmp_path)], capsys)
    assert code == 0 and "removed" in out.out
    assert handle not in {Store(tmp_path).handle(v["creator_id"]) for v in Store(tmp_path).videos()}


def test_fake_mode_defaults_to_a_separate_data_folder(fake_env):
    assert cli.default_data_dir().name == "fake"


def test_corpus_data_is_gitignored():
    from pathlib import Path

    ignore = (Path(cli.__file__).resolve().parents[2] / ".gitignore").read_text().splitlines()
    assert "corpus/data/" in ignore
