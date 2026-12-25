import numpy as np
import pandas as pd
import pytest

from harness.kuairand import analysis, loader
from tests.kuairand.fixtures import log_row, write_dataset


def make_table(n_viewers=300, per_viewer=30, seed=0, peak_low=None, peak_high=None, slope=1.5,
               step_slope=0.0, r_effect=0.0, own_effect=0.0, corr=0.3):
    """A modelling table with planted effects. `peak_low`/`peak_high` put an inverted V in step
    at those places (in SD units) for low and high nearby exposure, with a blend in between."""
    rng = np.random.default_rng(seed)
    n = n_viewers * per_viewer
    user = np.repeat(np.arange(n_viewers), per_viewer)
    zs = rng.standard_normal(n)
    zf = -corr * zs + np.sqrt(1 - corr**2) * rng.standard_normal(n)
    zr = rng.standard_normal(n)
    viewer_rate = np.clip(0.5 + 0.1 * rng.standard_normal(n_viewers)[user], 0.05, 0.95)
    video_rate = np.clip(0.5 + 0.1 * rng.standard_normal(n), 0.05, 0.95)
    eta = 2.0 * (viewer_rate - 0.5) + 2.0 * (video_rate - 0.5) + step_slope * zs + r_effect * zr + own_effect * zs
    if peak_low is not None:
        w = np.clip((zf + 1) / 2, 0, 1)
        eta = eta + 1.0 - slope * np.abs(zs - (peak_low * (1 - w) + peak_high * w))
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return pd.DataFrame({
        "user_id": user, "video_id": rng.integers(0, 500, n), "y": y, "s": 0.3 + 0.05 * zs, "f": 0.6 + 0.05 * zf,
        "r": 0.4 + 0.1 * zr, "viewer_rate": viewer_rate, "video_rate": video_rate,
        "log_len": rng.normal(3, 0.5, n), "log_depth": rng.normal(8, 1, n),
        "seen_creator": rng.integers(0, 2, n).astype(float), "probe": rng.normal(0, 0.3, n),
        "watch_rank": rng.random(n)})


def test_controls_leave_the_row_and_the_viewer_out():
    rows = pd.DataFrame({"user_id": [1, 1, 1, 2, 2, 3], "video_id": [7, 8, 9, 7, 8, 7],
                         "y": [1, 0, 1, 0, 0, 1], "duration_ms": [10_000] * 6, "depth": [100] * 6})
    out = analysis.add_controls(rows)
    assert out.viewer_rate.tolist() == pytest.approx([0.5, 1.0, 0.5, 0.0, 0.0, 0.4])   # viewer 3 has no other row: overall rate of the others
    assert out.video_rate.tolist()[:2] == pytest.approx([0.5, 0.0])                    # video 7: viewers 2 and 3; video 8: viewer 2
    assert out.video_rate.iloc[2] == pytest.approx(2 / 5)                              # video 9 has no other viewer: overall rate of the others
    assert out.log_len.iloc[0] == pytest.approx(np.log(10.0)) and out.log_depth.iloc[0] == pytest.approx(np.log(100))


def test_seen_creator_looks_only_at_earlier_videos(tmp_path):
    root = write_dataset(tmp_path, [log_row(1, 10, 0), log_row(1, 11, 5)], [],
                         [log_row(1, 5, 1, is_rand=1), log_row(1, 6, 2, is_rand=1)],
                         authors={10: 100, 5: 100, 11: 200, 6: 200})
    log = loader.annotate(loader.read_logs(root / "raw" / "KuaiRand-1K"))
    authors = pd.read_csv(root / "raw" / "KuaiRand-1K" / "video_features_basic_1k.csv", usecols=["video_id", "author_id"])
    flag = analysis.seen_creator(log, authors)
    rows = log[log.is_rand == 1]
    assert flag.loc[rows.index].tolist() == [True, False]      # creator 200's other video comes later


def test_h2_reads_a_peak_that_moves_as_moving_step():
    df = make_table(peak_low=-0.5, peak_high=0.5, seed=1)
    out = analysis.h2(df, n_boot=60, seed=0)
    assert out["low"]["peak"] and out["high"]["peak"]
    assert out["delta"] > 0.3 and out["delta_ci95"][0] > 0
    assert out["reading"] == "moving step supported"
    assert out["direction"] == "the best step grows with nearby exposure"


def test_h2_reads_a_peak_that_stays_put_as_not_moving():
    df = make_table(peak_low=0.0, peak_high=0.0, seed=2, n_viewers=500, corr=0.0)   # see test_gates for the correlated case
    out = analysis.h2(df, n_boot=60, seed=0)
    assert out["low"]["peak"] and out["high"]["peak"]
    assert out["reading"] in ("fixed sweet spot fits better", "inconclusive on whether it moves")


def test_h2_reads_a_steady_fall_as_familiar_wins():
    out = analysis.h2(make_table(step_slope=-0.5, seed=3), n_boot=30, seed=0)
    assert out["reading"] == "familiar wins: staying only falls as the step grows"


def test_h2_reads_noise_as_no_relation():
    out = analysis.h2(make_table(seed=4), n_boot=30, seed=0)
    assert out["reading"] == "no relation"


def test_h2_reading_table_covers_every_case():
    peak, flat = {"peak": True, "shape": "peak"}, {"peak": False, "shape": "none"}
    valley = {"peak": False, "shape": "valley"}
    up, down = dict(flat, lin_slope=0.3, lin_p=0.001), dict(flat, lin_slope=-0.3, lin_p=0.001)
    nan = (np.nan, np.nan)
    r = analysis.h2_reading
    assert r(peak, peak, (0.1, 0.6), (0.2, 0.5), (-0.1, 0.1)) == "moving step supported"
    assert r(peak, peak, (-0.2, 0.2), (-0.15, 0.15), (-0.1, 0.1)) == "fixed sweet spot fits better"
    assert r(peak, peak, (-0.4, 0.5), (-0.3, 0.4), (-0.1, 0.1)) == "inconclusive on whether it moves"
    assert r(peak, flat, nan, nan, (-0.1, 0.1)).startswith("partial")
    assert r(flat, flat, nan, nan, (-0.3, -0.1)).startswith("familiar wins")
    assert r(flat, flat, nan, nan, (0.1, 0.3)).startswith("novel wins")
    assert r(flat, flat, nan, nan, (-0.1, 0.1)) == "no relation"
    # change 7 of the framework: a valley, and thirds that point opposite ways
    assert r(valley, flat, nan, nan, (-0.3, -0.1)).startswith("valley")
    assert r(flat, valley, nan, nan, (-0.1, 0.1)).startswith("valley")
    assert r(peak, valley, nan, nan, (-0.1, 0.1)).startswith("partial")          # the table's order: a peak is read first
    assert r(up, down, nan, nan, (-0.3, -0.1)).startswith("mixed")
    assert r(down, down, nan, nan, (-0.3, -0.1)).startswith("familiar wins")
    assert r(up, dict(down, lin_p=0.2), nan, nan, (0.1, 0.3)).startswith("novel wins")


def test_h2_does_not_read_movement_into_a_peak_that_stays_put_when_scores_are_correlated():
    # The case the break-point comparison got wrong: step and nearby exposure correlated, so the
    # two thirds hold different steps. Delta now comes from one model on all rows.
    df = make_table(peak_low=0.0, peak_high=0.0, seed=5, n_viewers=500, corr=0.6)
    out = analysis.h2(df, n_boot=60, seed=0)
    assert out["delta_ci95"][0] < 0 < out["delta_ci95"][1] and abs(out["delta"]) < 0.25
    assert out["reading"] != "moving step supported"
    assert abs(out["break_gap"]) > 2 * abs(out["delta"])      # the old quantity, kept for the record, is far from zero


def test_h2_delta_is_the_movement_between_the_low_and_high_thirds():
    df = make_table(peak_low=-0.5, peak_high=0.5, seed=1)
    out = analysis.h2(df, n_boot=40, seed=0)
    mv = out["move"]
    assert out["delta"] == pytest.approx(mv["d"] * mv["gap"]) and mv["gap"] > 1.5
    assert mv["b_low"] > 0 > mv["b_high"] and mv["delta_wald_ci95"][0] < out["delta"] < mv["delta_wald_ci95"][1]


def test_h2_reads_a_valley_and_thirds_that_point_opposite_ways():
    rng = np.random.default_rng(8)
    df = make_table(seed=8, n_viewers=400, corr=0.0)
    zs, zf = (df.s - 0.3) / 0.05, (df.f - 0.6) / 0.05
    eta = 1.2 * np.abs(zs) - 1.0
    df["y"] = (rng.random(len(df)) < 1 / (1 + np.exp(-eta))).astype(int)
    assert analysis.h2(df, n_boot=10, seed=0)["reading"].startswith("valley")
    eta = np.where(zf < 0, -0.6, 0.6) * zs
    df["y"] = (rng.random(len(df)) < 1 / (1 + np.exp(-eta))).astype(int)
    out = analysis.h2(df, n_boot=10, seed=0)
    assert out["reading"].startswith("mixed") and out["low"]["lin_slope"] < 0 < out["high"]["lin_slope"]


def test_h5_finds_a_planted_wear_out_effect():
    out = analysis.h5(make_table(r_effect=-0.3, seed=5), n_boot=60, seed=0)
    assert out["coef"] < 0 and out["ci95"][1] < 0 and out["supported"]
    null = analysis.h5(make_table(seed=6), n_boot=60, seed=0)
    assert not null["supported"]


def test_h7_gain_is_positive_only_when_the_scores_carry_signal():
    good = analysis.h7(make_table(step_slope=-0.6, seed=7), n_boot=100, seed=0)
    assert good["gain_log_loss"] > 0 and good["ci95"][0] > 0 and good["supported"]
    null = analysis.h7(make_table(seed=8), n_boot=100, seed=0)
    assert not null["supported"]
    assert set(good) >= {"auc_base", "auc_full", "gain_auc", "auc_ci95", "n"}


def test_h7_runs_without_a_creator_flag_when_the_data_has_no_creator_id():
    df = make_table(step_slope=-0.6, seed=7).drop(columns="seen_creator")
    out = analysis.h7(df, n_boot=50, seed=0)
    assert out["supported"] and out["baseline"] == analysis.CONTROLS
    assert analysis.h7(make_table(step_slope=-0.6, seed=7), n_boot=50, seed=0)["baseline"] == analysis.CONTROLS + ["seen_creator"]


def test_h1_prefers_own_history_when_only_own_scores_predict():
    df = make_table(own_effect=-0.6, seed=9)
    rng = np.random.default_rng(0)
    df["s_other"], df["f_other"] = rng.permutation(df.s.to_numpy()), rng.permutation(df.f.to_numpy())
    out = analysis.h1(df, n_boot=100, seed=0)
    assert out["diff_log_loss"] > 0 and out["ci95"][0] > 0 and out["supported"]
    df["s_other"], df["f_other"] = df.s, df.f
    same = analysis.h1(df, n_boot=100, seed=0)
    assert same["diff_log_loss"] == pytest.approx(0.0, abs=1e-12) and not same["supported"]


def test_nested_probe_never_scores_a_viewer_with_a_model_that_saw_them():
    rng = np.random.default_rng(0)
    n, d = 600, 8
    E = rng.standard_normal((n, d))
    user = np.repeat(np.arange(60), 10)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * E[:, 0]))).astype(int)
    folds = analysis.stats.viewer_folds(user, 5, 0)
    seen = []
    def spy_fit(Xtr, ytr, C):
        seen.append(len(ytr))
        return analysis.fit_probe(Xtr, ytr, C)
    test_feat, train_feat = analysis.nested_probe(E, y, folds, C=1.0, fit_fn=spy_fit)
    assert test_feat.shape == (n,) and set(train_feat) == set(range(5))
    assert max(seen) <= n - 120                     # no probe was ever fitted on all five folds
    assert np.isnan(train_feat[0][folds == 0]).all() and np.isfinite(train_feat[0][folds != 0]).all()
    assert analysis.stats.auc(y, test_feat) > 0.75


def test_probe_auc_is_cross_validated_by_viewer_and_picks_the_better_embedding():
    rng = np.random.default_rng(1)
    n = 1500
    user = np.repeat(np.arange(150), 10)
    signal = rng.standard_normal(n)
    y = (rng.random(n) < 1 / (1 + np.exp(-1.5 * signal))).astype(int)
    good = np.column_stack([signal, rng.standard_normal((n, 5))])
    bad = rng.standard_normal((n, 6))
    res = analysis.choose_model({"good": good, "bad": bad}, y, user, seed=0)
    assert res["chosen"] == "good" and res["auc"]["good"] > res["auc"]["bad"]
    assert set(res["best_C"]) == {"good", "bad"}


def test_h2_also_reports_the_step_slope_with_nearby_exposure_in_the_model():
    df = make_table(n_viewers=150, per_viewer=20, seed=21)
    out = analysis.h2(df, "f", n_boot=10, seed=0)
    lo, hi = out["pooled_with_f_ci95"]
    assert lo < out["pooled_slope_with_f"] < hi
