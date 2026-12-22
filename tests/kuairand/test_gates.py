import numpy as np
import pandas as pd
import pytest

from harness.kuairand import gates
from tests.kuairand.test_analysis import make_table


def test_gate1_passes_when_step_and_nearby_exposure_are_separable():
    out = gates.gate1(make_table(corr=0.3, seed=0))
    assert out["pass"] and abs(out["rho"]) < 0.8 and out["f_used"] == "f"


def test_gate1_falls_back_once_and_reports_untestable_if_that_fails_too():
    df = make_table(corr=0.97, seed=0)
    rng = np.random.default_rng(0)
    for i in range(10):
        df[f"rec{i}"] = rng.random(len(df))                     # unrelated to step: the fallback separates
    out = gates.gate1(df)
    assert not out["pass"] and out["fallback"]["pass"] and out["f_used"] == "f_fallback" and out["h2_testable"]
    assert 0 <= out["fallback"]["values"].min() and out["fallback"]["values"].max() <= 1
    for i, shift in enumerate(np.linspace(-0.1, 0.1, 10)):
        df[f"rec{i}"] = 0.5 - df.s + shift + rng.normal(0, 0.001, len(df))  # tracks step: the fallback fails as well
    out = gates.gate1(df)
    assert not out["pass"] and not out["fallback"]["pass"] and not out["h2_testable"] and out["f_used"] is None


def test_gate2_needs_rows_in_every_step_bin_of_each_third():
    ok = gates.gate2(make_table(corr=0.3, seed=0), "f")
    assert ok["pass"] and ok["min_rows"] >= gates.COVERAGE_MIN_ROWS
    thin = gates.gate2(make_table(corr=0.97, seed=0), "f")
    assert not thin["pass"]
    assert set(ok["counts"]) == {"low", "middle", "high"} and len(ok["counts"]["low"]) == gates.COVERAGE_BINS


def test_placebo_readings_are_null_on_scores_that_carry_nothing_and_not_on_real_signal():
    df = make_table(seed=11)
    rng = np.random.default_rng(1)
    df["s_other"], df["f_other"] = rng.permutation(df.s.to_numpy()), rng.permutation(df.f.to_numpy())
    out = gates.placebo_readings(df, "f", n_boot=60, seed=0)
    assert out["h2_null"] and out["h2_reading"] == "no relation"
    assert not out["h1_supported"] and not out["h5_supported"] and not out["h7_supported"]
    sig = make_table(step_slope=-0.6, seed=12)
    sig["s_other"], sig["f_other"] = rng.permutation(sig.s.to_numpy()), rng.permutation(sig.f.to_numpy())
    out = gates.placebo_readings(sig, "f", n_boot=60, seed=0)
    assert not out["h2_null"] and out["h1_supported"] and out["h7_supported"]


def test_gate3_counts_readings_across_shuffles_and_allows_three_of_twenty():
    null = {"h2_null": True, "h1_supported": False, "h5_supported": False, "h7_supported": False}
    hit = dict(null, h7_supported=True)
    assert gates.placebo_allowed(20) == 3 and gates.placebo_allowed(4) == 1 and gates.placebo_allowed(1) == 1
    ok = gates.gate3([null] * 17 + [hit] * 3)
    assert ok["pass"] and ok["hits"]["H7 supported"] == 3 and ok["allowed"] == 3 and ok["n_shuffles"] == 20
    bad = gates.gate3([null] * 16 + [hit] * 4)
    assert not bad["pass"] and bad["hits"]["H2 reading other than no relation"] == 0
    # a loss in H7 is not support, and one stray coefficient is not a reading: neither fails the gate
    assert gates.gate3([dict(null, h7_gain=-0.0001, h7_ci95=[-0.0002, -0.00005])] * 20)["pass"]
    assert not gates.gate3([dict(null, h2_null=False)] * 20)["pass"]


def test_gate4_power_rises_with_the_planted_slope_and_reports_false_alarms():
    df = make_table(n_viewers=120, per_viewer=20, seed=13)
    out = gates.gate4(df, "f", slopes=[0.0, 1.5], n_viewers=600, n_sims=12, seed=0, n_jobs=1)
    by = {(r["slope"], r["shift"]): r for r in out["grid"]}
    assert set(by) == {(sl, sh) for sl in (0.0, 1.5) for sh in (-0.5, 0.0, 0.5)}     # both directions and no shift
    assert by[(1.5, 0.5)]["power"] > by[(0.0, 0.5)]["power"]
    assert by[(1.5, 0.5)]["both_peaks"] >= 0.9 and by[(1.5, -0.5)]["both_peaks"] >= 0.9
    assert (1.5, 0.0) in by and 0 <= by[(1.5, 0.0)]["power"] <= 1     # the false-alarm rate for a peak that stays put
    assert out["n_viewers"] == 600 and out["rows_per_sim"] > 0
    assert set(out["power_by_direction"]) == {"shrinks", "grows"}
    assert out["power"] == min(out["power_by_direction"].values())                   # the gate needs both directions


def test_gate4_says_when_false_alarms_cannot_be_measured():
    # No peak is ever found when nothing is planted, so the rule cannot read movement: that is
    # no evidence that the rule is sound, and the result must say so.
    df = make_table(n_viewers=120, per_viewer=20, seed=13)
    out = gates.gate4(df, "f", slopes=[0.0], n_viewers=300, n_sims=8, seed=0, n_jobs=1)
    assert out["rule_valid"] is None and out["false_alarm"]["measurable"] is False


def test_planted_outcomes_keep_the_stay_rate_and_shift_the_peak():
    df = make_table(n_viewers=400, per_viewer=30, seed=14)
    sim = gates.PlantedModel(df, "f")
    idx = np.arange(len(df))
    y = sim.draw(idx, slope=2.0, shift=1.0, rng=np.random.default_rng(0))
    assert y.mean() == pytest.approx(df.y.mean(), abs=0.03)

    def best_step(third):
        m = sim.third == third
        bins = pd.cut(sim.zs[m], np.linspace(-2, 2, 9))
        rate = pd.Series(y[m]).groupby(bins, observed=True).mean()
        return rate.idxmax().mid

    assert best_step(2) > best_step(0)            # the planted peak sits further out for high nearby exposure


def test_gate4_no_longer_reads_movement_into_a_peak_that_stays_put():
    # A peak that stays put, with step and nearby exposure correlated at -0.6. The break points
    # of the two thirds differ, because they follow each third's steps, but delta from the one
    # model on all rows does not.
    df = make_table(n_viewers=150, per_viewer=20, seed=15, corr=0.6)
    out = gates.gate4(df, "f", slopes=[1.5], n_viewers=1500, n_sims=16, seed=0, n_jobs=1)
    by = {r["shift"]: r for r in out["grid"]}
    assert by[0.0]["break_gap_mean"] < -0.1 and abs(by[0.0]["delta_mean"]) < 0.08
    assert by[0.0]["power"] <= 0.2 and out["false_alarm"]["rate"] == by[0.0]["power"]
    assert out["false_alarm"]["measurable"] and out["rule_valid"]
    assert by[-0.5]["moved"] >= 0.8 and by[0.5]["moved"] >= 0.8            # and it finds a real shift either way
    assert by[-0.5]["delta_mean"] < -0.3 and by[0.5]["delta_mean"] > 0.3
    assert set(out["moved_by_direction"]) == {"shrinks", "grows"}


def test_gate4_is_read_at_the_framework_slope_when_it_is_in_the_grid():
    df = make_table(n_viewers=80, per_viewer=15, seed=17)
    out = gates.gate4(df, "f", slopes=[gates.POWER_SLOPE, 1.0], n_viewers=200, n_sims=3, seed=0, n_jobs=1)
    assert out["verdict_slope"] == gates.POWER_SLOPE == 0.10
    assert gates.gate4(df, "f", slopes=[1.0], n_viewers=200, n_sims=3, seed=0)["verdict_slope"] == 1.0


def test_gate4_check_runs_the_full_rule_on_simulated_samples():
    df = make_table(n_viewers=100, per_viewer=20, seed=16, corr=0.0)
    out = gates.gate4_check(df, "f", slopes=[1.5], n_viewers=400, n_sims=3, n_boot=20, seed=0, n_jobs=1)
    assert [(c["slope"], c["shift"]) for c in out["cases"]] == [(1.5, -0.5), (1.5, 0.0), (1.5, 0.5)]
    for c in out["cases"]:
        assert len(c["readings"]) == 3 and 0 <= c["moving"] <= 1
