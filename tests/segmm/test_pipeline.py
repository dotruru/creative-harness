import json
import os
import pickle

import numpy as np
import pytest

from harness.segmm import loader, pipeline, store
from tests.segmm.fixtures import DIM, synthetic_log, write_features, write_log

DEV = 70


def _dataset(root, seed=0):
    rows = synthetic_log(n_users=110, n_videos=1500, per_user=90, seed=seed)
    write_log(root, rows)
    rng = np.random.default_rng(seed)
    topics = rng.normal(size=(6, DIM))
    seg = {}
    for v in sorted({r["photo_id"] for r in rows}):
        if v % 23 == 0:
            continue                                              # a few videos have no vector
        n = int(rng.integers(1, 6))
        seg[v] = 4.0 + topics[v % 6] + rng.normal(scale=0.4, size=(n, DIM))
    total = sum(len(v) for v in seg.values())
    write_features(root, seg, part_rows=[total // 3, total // 3, total - 2 * (total // 3)], seed=seed)
    return root


KW = dict(n_jobs=1, n_boot=20, power_sims=4, check_sims=1, seed=0, log=lambda *_: None, n_shuffles=2,
          dev_viewers=DEV, check_boot=10, dim=DIM, n_parts=3)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from harness import config

    root = _dataset(tmp_path_factory.mktemp("segmm"))
    caption = root / "caption-results.json"
    caption.write_text(json.dumps({"commit": "abc1234", "counts": {"analysed": 42330, "viewers_analysed": 991, "stay_rate": 0.365,
                                                                   "median_depth": 7786.0},
                                   "gate1": {"rho": -0.72, "pass": True}, "gate2": {"pass": True}, "gate3": {"pass": True},
                                   "gate4": {"pass": False, "power_by_direction": {"shrinks": 0.01, "grows": 0.0}},
                                   "h2": {"reading": "familiar wins: staying only falls as the step grows", "pooled_slope": -0.112,
                                          "pooled_ci95": [-0.134, -0.09], "pooled_slope_with_f": -0.03},
                                   "h1": {"diff_log_loss": 0.00153, "ci95": [0.00117, 0.00189], "supported": True},
                                   "h5": {"coef": 0.0188, "ci95": [-0.0158, 0.0548], "supported": False},
                                   "h7": {"gain_log_loss": 0.00082, "ci95": [0.00043, 0.00121], "supported": True},
                                   "score_between": {"s": {"videos": 0.942, "viewers": 0.031}},
                                   "probe_auc_in_table": 0.563}))
    old_env, old_fake = os.environ.get("HARNESS_FAKE"), config.FAKE
    os.environ["HARNESS_FAKE"], config.FAKE = "1", True
    try:
        res = pipeline.run(root=root, results_dir=root / "results", caption_results=caption, **KW)
    finally:
        config.FAKE = old_fake
        os.environ.pop("HARNESS_FAKE", None) if old_env is None else os.environ.__setitem__("HARNESS_FAKE", old_env)
    return root, res, caption


def test_runs_end_to_end_and_every_drop_is_counted(run):
    root, res, _ = run
    c = res["counts"]
    assert c["rows_all_viewers"] == 110 * 90 and c["rows"] + c["rows_held_out_viewers"] == c["rows_all_viewers"]
    assert c["rows"] == c["dropped_seen_before"] + c["dropped_short_history"] + c["kept"]
    assert c["kept"] == (c["dropped_video_without_vector"] + c["dropped_short_vector_history"]
                         + c["dropped_few_other_viewers"] + c["analysed"])
    assert c["dropped_video_without_vector"] > 0 and c["dropped_few_other_viewers"] > 0 and c["analysed"] > 800
    assert res["split"] == {"development": DEV, "held_out": 110 - DEV, "rule": res["split"]["rule"]}
    for k in ("gate0", "gate1", "gate2", "gate3", "h1", "h5", "h7", "vectors", "freeze", "checks"):
        assert res[k] is not None
    assert res["h7"]["baseline"] == ["viewer_rate", "video_rate", "log_len", "log_depth"]       # no creator flag exists


def test_no_row_of_a_held_out_viewer_is_ever_scored(run):
    root, res, _ = run
    log = loader.annotate(loader.read_log(root / "raw" / "inter" / "SegMM_inter.csv"))
    dev = set(loader.development_viewers(log.user_id.unique(), n=DEV).tolist())
    scored = [f for f in (root / "cache").glob("scores-*.pkl")]
    assert len(scored) >= 4
    for f in scored:
        with open(f, "rb") as fh:
            idx = pickle.load(fh).index
        assert set(log.loc[idx, "user_id"].unique()) <= dev
    assert res["counts"]["viewers_analysed"] <= DEV


def test_the_video_control_rests_on_at_least_five_other_viewers_in_the_main_table(run):
    _, res, _ = run
    assert res["counts"]["min_other_viewer_rows"] == 5 and res["counts"]["video_rate_missing"] == 0
    checks = res["checks"]
    assert set(checks) == {"min_10", "min_20", "all_rows", "as_shipped"}
    assert checks["min_10"]["rows"] <= res["counts"]["analysed"] <= checks["all_rows"]["rows"]
    assert checks["min_20"]["rows"] <= checks["min_10"]["rows"]
    assert checks["as_shipped"]["rows"] > 0 and "h2_reading" in checks["as_shipped"]["readings"]


def test_the_freeze_is_written_before_any_score_meets_an_outcome(tmp_path, monkeypatch):
    from harness import config
    from harness.kuairand import analysis

    root = _dataset(tmp_path, seed=1)
    monkeypatch.setattr(config, "FAKE", True)

    def no_join(*a, **k):
        raise RuntimeError("the join starts here")

    monkeypatch.setattr(analysis, "add_controls", no_join)
    with pytest.raises(RuntimeError, match="join starts"):
        pipeline.run(root=root, results_dir=root / "results", caption_results=None, **KW)
    freeze = json.loads((root / "cache" / "freeze.json").read_text())
    last = freeze["freezes"][-1]
    assert len(last["score_file_sha256"]) == 64 and len(last["index_sha256"]) == 64
    assert [len(p["sha256"]) for p in last["parts"]] == [64, 64, 64]
    assert last["development_viewers"] == DEV and last["min_other_viewer_rows"] == 5 and "commit" in last
    assert not (root / "cache" / "results.json").exists()


def test_report_has_every_section_and_calls_every_estimate_descriptive(run):
    root, res, _ = run
    text = (root / "results" / "segmm-dev.md").read_text()
    for heading in ("## Summary", "## The picture run next to the caption run", "## Data and drops", "## Gate 0: data",
                    "## Video vectors", "## Gate 1: separation", "## Gate 2: coverage", "## Descriptive results",
                    "## The same rules on other cuts of the data", "## Gate 3: placebo", "## Gate 4: power",
                    "## What this run cannot show", "## Freeze", "## What the run took", "## Reproduce"):
        assert heading in text, heading
    assert "Every estimate below is descriptive" in text and "Fake mode" in text
    assert "exploratory" not in text.split("## The picture run next to the caption run")[0]
    for h in ("H1: own history", "H5: do repeats wear out", "H7: do the scores add"):
        assert "descriptive" in next(l for l in text.splitlines() if h in l)
    assert "****" not in text and "caption vectors" not in text and "confirmatory" not in text.lower()
    side = text.split("## The picture run next to the caption run")[1].split("## Data and drops")[0]
    assert "42,330" in side and "abc1234" in side and "The recommender" in side and "A uniform random draw" in side
    assert "cannot be put down to pictures" in side
    assert res["freeze"]["score_file_sha256"] in text


def test_second_run_reuses_the_caches_and_the_report_can_be_written_again(run, monkeypatch):
    from harness import config
    from harness.kuairand import scores

    root, res, caption = run
    monkeypatch.setattr(config, "FAKE", True)
    monkeypatch.setattr(scores, "score_rows", lambda *a, **k: (_ for _ in ()).throw(AssertionError("scored twice")))
    again = pipeline.run(root=root, results_dir=root / "results", caption_results=caption, **KW)
    assert again["freeze"]["score_file_sha256"] == res["freeze"]["score_file_sha256"]
    assert len(json.loads((root / "cache" / "freeze.json").read_text())["freezes"]) == 1     # the same scores are one freeze
    out = root / "results" / "segmm-dev.md"
    first = out.read_text()
    out.write_text("stale")
    pipeline.write_report(root=root, results_dir=root / "results", log=lambda *_: None)
    assert out.read_text() == first


def test_missing_files_are_named_before_anything_runs(tmp_path):
    root = _dataset(tmp_path, seed=2)
    (root / "raw" / "index" / "SegMM_photoidframeid2lineid.json").unlink()
    (root / "raw" / "feat" / "SegMM_feat_memmap_part3").unlink()
    status = pipeline.inputs_status(root, n_parts=3)
    assert status["ready"] is False and len(status["missing"]) == 2
    with pytest.raises(pipeline.MissingInputs, match="SegMM_photoidframeid2lineid.json"):
        pipeline.run(root=root, results_dir=root / "results", caption_results=None, **KW)
    assert not (root / "cache" / "freeze.json").exists()


def test_a_part_that_is_still_downloading_is_not_ready(tmp_path):
    root = _dataset(tmp_path, seed=3)
    size = (root / "raw" / "feat" / "SegMM_feat_memmap_part1").stat().st_size
    status = pipeline.inputs_status(root, n_parts=3, part_bytes=size + 8)
    assert status["ready"] is False and "part1" in status["incomplete"][0]


def test_pipeline_never_downloads_anything():
    import inspect

    from harness.segmm import paths
    src = inspect.getsource(pipeline) + inspect.getsource(loader) + inspect.getsource(store) + inspect.getsource(paths)
    for word in ("requests", "urllib", "http://", "https://", "curl", "wget"):
        assert word not in src
