import numpy as np
import pandas as pd
import pytest

from harness.segmm import loader
from tests.segmm.fixtures import row, synthetic_log, write_log


def _log(tmp_path, rows):
    return loader.annotate(loader.read_log(write_log(tmp_path, rows)))


def test_read_log_uses_the_shared_column_names_and_sorts_by_viewer_and_time(tmp_path):
    log = loader.read_log(write_log(tmp_path, [row(2, 11, 5), row(1, 10, 9), row(1, 12, 3, play_ms=700)]))
    assert list(log.columns) == ["user_id", "video_id", "time_ms", "play_time_ms", "duration_ms", "wtd_effective_view"]
    assert log[["user_id", "video_id"]].values.tolist() == [[1, 12], [1, 10], [2, 11]]
    assert log.play_time_ms.tolist() == [700, 5000, 5000]


def test_history_is_the_videos_of_strictly_earlier_batches(tmp_path):
    # one batch of three at minute 5: none of the three is in another's history
    log = _log(tmp_path, [row(1, 10, 0), row(1, 11, 0), row(1, 20, 5), row(1, 21, 5), row(1, 22, 5), row(1, 30, 6)])
    assert log.depth.tolist() == [0, 0, 2, 2, 2, 5]
    assert log.lo.tolist() == [0, 0, 2, 2, 2, 5]


def test_outcome_is_three_seconds_of_play_and_every_row_is_a_candidate(tmp_path):
    log = _log(tmp_path, [row(1, 10, 0, play_ms=2999), row(1, 11, 1, play_ms=3000), row(2, 10, 0, play_ms=90_000)])
    rows, counts = loader.exposure_rows(log, min_history=0)
    assert rows.y.tolist() == [0, 1, 1]
    assert counts["rows"] == 3 and counts["kept"] == 3


def test_drop_rules_and_both_counts(tmp_path):
    early = [row(1, 100 + i, i) for i in range(3)]                        # three videos of history
    log = _log(tmp_path, early + [row(1, 100, 10), row(1, 200, 11), row(2, 200, 0)])
    rows, counts = loader.exposure_rows(log, min_history=3)
    kept = rows[rows.keep]
    assert kept[["user_id", "video_id"]].values.tolist() == [[1, 200]]
    assert counts["dropped_seen_before"] == 1                             # viewer 1 sees video 100 again
    assert counts["dropped_short_history"] == 4                           # the three early rows and viewer 2's row
    assert counts["rows"] == counts["dropped_seen_before"] + counts["dropped_short_history"] + counts["kept"]


def test_a_repeat_inside_one_batch_is_not_a_repeat_view(tmp_path):
    log = _log(tmp_path, [row(1, 10, 0), row(1, 11, 5), row(1, 11, 5)])
    assert len(log) == 2                                                  # the exact repeat is one exposure
    rows, counts = loader.exposure_rows(log, min_history=0)
    assert counts["dropped_seen_before"] == 0


def test_development_viewers_are_fixed_by_the_id_alone():
    ids = np.arange(1, 501)
    dev = loader.development_viewers(ids, n=200)
    assert len(dev) == 200 and len(set(dev)) == 200 and set(dev) <= set(ids)
    assert list(dev) == list(loader.development_viewers(ids[::-1], n=200))             # order of the input does not matter
    assert set(loader.development_viewers(ids[:400], n=200)) != set(dev)               # but the set of ids does
    smaller = loader.development_viewers(ids, n=100)
    assert set(smaller) <= set(dev)                                                    # a smaller set is nested in a larger one
    assert 0.3 < np.mean(np.isin(ids[:250], dev)) < 0.5                                # no trend in the id


def test_rows_of_held_out_viewers_are_left_out_and_counted(tmp_path):
    log = _log(tmp_path, [row(1, 10, 0), row(2, 10, 0), row(3, 11, 0), row(3, 12, 1)])
    rows, counts = loader.exposure_rows(log, viewers=[1, 3], min_history=0)
    assert sorted(rows.user_id.unique()) == [1, 3]
    assert counts["rows_all_viewers"] == 4 and counts["rows_held_out_viewers"] == 1 and counts["rows"] == 3


def test_other_viewer_rows_counts_outcomes_from_other_viewers_on_the_same_video(tmp_path):
    log = _log(tmp_path, [row(1, 10, 0), row(1, 10, 9), row(2, 10, 0), row(3, 10, 0), row(3, 11, 1)])
    n = loader.other_viewer_rows(log)
    assert n.tolist() == [2, 2, 3, 3, 0]                                  # viewer 1's own repeat does not count for viewer 1


def test_controls_use_every_viewer_but_rows_come_from_development_viewers(tmp_path):
    from harness.kuairand import analysis

    log = _log(tmp_path, [row(1, 10, 0, play_ms=100), row(2, 10, 0, play_ms=9000), row(3, 10, 0, play_ms=9000),
                          row(1, 11, 1, play_ms=9000)])
    rows_all, _ = loader.exposure_rows(log, min_history=0)
    ctl = analysis.add_controls(rows_all)
    first = ctl[(ctl.user_id == 1) & (ctl.video_id == 10)].iloc[0]
    assert first.video_rate == pytest.approx(1.0)                         # viewers 2 and 3 stayed
    assert first.viewer_rate == pytest.approx(1.0)                        # viewer 1's other row


def test_secondary_outcome_ranks_watch_ratio_among_videos_of_similar_length(tmp_path):
    log = _log(tmp_path, [row(u, 10 + u, 0, play_ms=1000 * u, duration_ms=10_000) for u in range(1, 21)])
    rows, _ = loader.exposure_rows(log, min_history=0, length_bins=1)
    assert rows.watch_rank.min() == pytest.approx(1 / 20) and rows.watch_rank.max() == pytest.approx(1.0)
    assert rows.sort_values("play_time_ms").watch_rank.is_monotonic_increasing


def test_describe_reports_batches_sessions_and_viewers_per_video(tmp_path):
    log = _log(tmp_path, [row(1, 10, 0), row(1, 11, 0), row(1, 12, 40), row(2, 10, 0), row(2, 13, 5, play_ms=10)])
    d = loader.describe(log)
    assert d["rows"] == 5 and d["viewers"] == 2 and d["videos"] == 4
    assert d["share_rows_in_shared_batch"] == pytest.approx(2 / 5)
    assert d["sessions"] == 3                                             # viewer 1 has a 40-minute gap
    assert d["stay_share"] == pytest.approx(4 / 5)
    assert d["share_videos_one_viewer"] == pytest.approx(3 / 4)
    assert d["share_rows_by_other_viewers"]["1"] == pytest.approx(2 / 5)   # rows whose video has at least 1 other viewer's row
    assert d["zero_play_rows"] == 0


def test_viewer_arrays_work_without_a_random_flag(tmp_path):
    log = _log(tmp_path, synthetic_log(n_users=3, n_videos=40, per_user=12))
    va = loader.viewer_arrays(log)
    assert set(va) == {1, 2, 3}
    a = va[1]
    assert len(a["first_videos"]) == 12 and a["first_before"].max() <= 11
    assert not a["is_rand"].any()
