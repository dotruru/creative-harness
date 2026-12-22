import json

import numpy as np
import pytest

from harness.kuairand import fetch, pipeline
from tests.kuairand.fixtures import synthetic_dataset


@pytest.fixture(scope="module")
def dev_run(tmp_path_factory):
    import os

    from harness import config

    root = tmp_path_factory.mktemp("kuairand")
    synthetic_dataset(root, n_users=80, n_pool=200, n_hist=80, rand_per_user=30)
    old_env, old_fake = os.environ.get("HARNESS_FAKE"), config.FAKE
    os.environ["HARNESS_FAKE"], config.FAKE = "1", True
    try:
        res = pipeline.run(root=root, results_dir=root / "results", n_jobs=1, n_boot=20, power_sims=4,
                           check_sims=1, seed=0, log=lambda *_: None, confirmatory_viewers=160, check_boot=10)
    finally:
        config.FAKE = old_fake
        os.environ.pop("HARNESS_FAKE", None) if old_env is None else os.environ.__setitem__("HARNESS_FAKE", old_env)
    return root, res


def test_pipeline_runs_end_to_end_and_reports_both_drop_counts(dev_run):
    root, res = dev_run
    c = res["counts"]
    assert c["random_rows"] == 80 * 30
    assert c["random_rows"] == c["dropped_seen_before"] + c["dropped_short_history"] + c["kept"]
    assert c["analysed"] > 1500
    assert res["model"]["chosen"] in ("bge-m3", "e5-large")
    for k in ("gate0", "gate1", "gate2", "gate3", "h1", "h5", "h7"):
        assert res[k] is not None
    assert res["gate0"]["caption_pass"] and res["gate0"]["caption_coverage"] == pytest.approx(1.0)


def test_report_has_every_gate_the_model_the_costs_and_exploratory_labels(dev_run):
    root, _ = dev_run
    text = (root / "results" / "kuairand-dev.md").read_text()
    for heading in ("## Summary", "## Data and drops", "## Gate 0: data", "## Embedding model", "## Gate 1: separation",
                    "## Gate 2: coverage", "## Gate 3: placebo", "## Gate 4: power", "## What the run took",
                    "## What the 27K run would cost", "## Rules that could not be carried out as written"):
        assert heading in text
    assert "Every effect estimate below is exploratory" in text
    for h in ("H1: own history", "H5: do repeats wear out", "H7: do the scores add"):
        line = next(l for l in text.splitlines() if h in l)
        assert "exploratory" in line
    assert "Fake mode" in text                      # a fixture run can never pass for a real one
    assert "****" not in text
    assert "Share of variance between videos" in text and "Peak found, low third" in text
    assert "-0.5" in text and "+0.5" in text                # Gate 4 plants the shift in both directions
    assert "n/a |" not in text.split("## Summary")[1].split("## Data and drops")[0].replace("| n/a |", "")


def test_results_are_saved_as_json_and_a_second_run_reuses_the_caches(dev_run, monkeypatch):
    from harness import config
    from harness.kuairand import scores

    root, res = dev_run
    saved = json.loads((root / "cache" / "results.json").read_text())
    assert saved["counts"]["kept"] == res["counts"]["kept"]
    monkeypatch.setattr(config, "FAKE", True)
    monkeypatch.setattr(scores, "score_rows", lambda *a, **k: (_ for _ in ()).throw(AssertionError("scored twice")))
    again = pipeline.run(root=root, results_dir=root / "results", n_jobs=1, n_boot=20, power_sims=4, seed=0,
                         log=lambda *_: None, confirmatory_viewers=160, check_boot=10)
    assert again["score_file_sha256"] == res["score_file_sha256"]


def test_pipeline_never_names_the_27k_files():
    import inspect

    from harness.kuairand import loader, paths
    src = inspect.getsource(pipeline) + inspect.getsource(loader) + inspect.getsource(paths) + inspect.getsource(fetch)
    assert "27k.csv" not in src and "KuaiRand-27K.tar.gz" not in src and "Pure" not in src


def test_md5_check_and_archive_members(tmp_path):
    import tarfile

    f = tmp_path / "a.bin"
    f.write_bytes(b"hello")
    fetch.verify(f, "5d41402abc4b2a76b9719d911017c592")
    with pytest.raises(ValueError):
        fetch.verify(f, "0" * 32)
    (tmp_path / "x.csv").write_text("a,b\n")
    (tmp_path / "load_data_1k.py").write_text("print('never run')\n")
    with tarfile.open(tmp_path / "t.tar.gz", "w:gz") as tar:
        tar.add(tmp_path / "x.csv", arcname="KuaiRand-1K/data/x.csv")
        tar.add(tmp_path / "load_data_1k.py", arcname="KuaiRand-1K/load_data_1k.py")
        tar.add(tmp_path / "x.csv", arcname="../escape.csv")
    with tarfile.open(tmp_path / "t.tar.gz") as tar:
        assert [m.name for m in fetch.safe_csv_members(tar)] == ["KuaiRand-1K/data/x.csv"]
