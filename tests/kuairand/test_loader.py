import numpy as np
import pandas as pd
import pytest

from harness.kuairand import loader
from tests.kuairand.fixtures import log_row, write_dataset


def _dataset(tmp_path, early, late, rand, **kw):
    return write_dataset(tmp_path, early, late, rand, **kw) / "raw" / "KuaiRand-1K"


def test_read_logs_merges_three_files_in_time_order_per_viewer(tmp_path):
    d = _dataset(tmp_path,
                 [log_row(1, 10, 5), log_row(2, 11, 1)],
                 [log_row(1, 12, 9)],
                 [log_row(1, 13, 7, is_rand=1)])
    log = loader.read_logs(d)
    assert list(log.user_id) == [1, 1, 1, 2]
    assert list(log.video_id) == [10, 13, 12, 11]
    assert list(log.is_rand) == [0, 1, 0, 0]


def test_read_logs_drops_exact_duplicate_exposures(tmp_path):
    d = _dataset(tmp_path, [log_row(1, 10, 5)], [log_row(1, 10, 5)], [])
    assert len(loader.read_logs(d)) == 1


def test_sessions_break_at_thirty_minutes_or_more(tmp_path):
    d = _dataset(tmp_path,
                 [log_row(1, 10, 0), log_row(1, 11, 29.9), log_row(1, 12, 59.9), log_row(1, 13, 61),
                  log_row(2, 14, 61.5)], [], [])
    log = loader.annotate(loader.read_logs(d))
    assert list(log.session) == [0, 0, 1, 1, 0]          # 29.9 min stays; exactly 30.0 breaks
    assert list(log.session_start) == [0, 0, 2, 2, 0]    # position of the session's first row


def test_depth_counts_distinct_videos_shown_strictly_before(tmp_path):
    d = _dataset(tmp_path,
                 [log_row(1, 10, 0), log_row(1, 11, 1), log_row(1, 10, 2), log_row(1, 12, 3),
                  log_row(1, 13, 3)], [], [])
    log = loader.annotate(loader.read_logs(d))
    assert list(log.depth) == [0, 1, 2, 2, 2]            # the two rows at minute 3 do not count each other
    assert list(log.seen_before) == [False, False, True, False, False]
    assert list(log.lo) == [0, 1, 2, 3, 3]


def test_outcome_is_three_seconds_or_more(tmp_path):
    d = _dataset(tmp_path, [], [],
                 [log_row(1, 10, 0, play_ms=2999, is_rand=1), log_row(1, 11, 1, play_ms=3000, is_rand=1)])
    rows, _ = loader.random_rows(loader.annotate(loader.read_logs(d)), min_history=0)
    assert list(rows.y) == [0, 1]


def test_drop_rules_and_their_counts(tmp_path):
    hist = [log_row(1, 100 + i, i) for i in range(30)]
    rand = [log_row(1, 5, 15, is_rand=1),      # only 15 videos before it: history too short
            log_row(1, 100, 40, is_rand=1),    # video 100 was already shown
            log_row(1, 6, 41, is_rand=1),      # kept
            log_row(2, 7, 0, is_rand=1)]       # another viewer with no history
    d = _dataset(tmp_path, hist, [], rand)
    rows, counts = loader.random_rows(loader.annotate(loader.read_logs(d)), min_history=30)
    assert counts == {"random_rows_all_screens": 4, "dropped_other_screen": 0, "random_rows": 4,
                      "dropped_seen_before": 1, "dropped_short_history": 2, "kept": 1}
    assert list(rows[rows.keep].video_id) == [6]
    assert int(rows[rows.video_id == 6].depth.iloc[0]) == 31  # 30 standard + the first random video


def test_watch_ratio_rank_is_within_videos_of_similar_length(tmp_path):
    rand = [log_row(u, 10 + u, 0, play_ms=p, duration_ms=dur, is_rand=1)
            for u, (p, dur) in enumerate([(1000, 10_000), (9000, 10_000), (1000, 100_000), (90_000, 100_000)])]
    d = _dataset(tmp_path, [], [], rand)
    rows, _ = loader.random_rows(loader.annotate(loader.read_logs(d)), min_history=0, length_bins=2)
    assert list(rows.watch_rank) == pytest.approx([0.5, 1.0, 0.5, 1.0])


def test_tab_table_tells_full_screen_from_grid(tmp_path):
    # full-screen: untapped rows still play. grid: they never do. mixed: half of them do.
    full = [log_row(1, i, i, play_ms=p, duration_ms=10_000, tab=1) for i, p in enumerate([300, 500, 8000, 9000] * 30)]
    grid = [log_row(2, 500 + i, i, play_ms=p, duration_ms=10_000, tab=4, is_click=c)
            for i, (p, c) in enumerate([(0, 0), (0, 0), (2000, 1), (9000, 1)] * 30)]
    mixed = [log_row(3, 900 + i, i, play_ms=p, duration_ms=10_000, tab=7, is_click=c)
             for i, (p, c) in enumerate([(0, 0), (4000, 0), (2000, 1), (9000, 1)] * 30)]
    d = _dataset(tmp_path, full + grid + mixed, [], [])
    table = loader.tab_table(loader.read_logs(d))
    kinds = dict(zip(table.tab, table.screen))
    assert kinds == {1: "full_screen", 4: "grid", 7: "mixed"}
    assert table.set_index("tab").untapped_with_play.round(2).to_dict() == {1: 1.0, 4: 0.0, 7: 0.5}


def test_the_test_uses_full_screen_rows_when_few_random_rows_fit_neither_screen(tmp_path):
    early = ([log_row(1, i, i, play_ms=4000, tab=1) for i in range(40)]                       # full-screen: plays untapped
             + [log_row(1, 100 + i, 50 + i, play_ms=0, tab=3) for i in range(40)]              # grid: never plays untapped
             + [log_row(1, 200 + i, 100 + i, play_ms=(4000 if i % 2 else 0), is_click=0, tab=7) for i in range(40)])
    rand = ([log_row(1, 1000 + i, 200 + i, is_rand=1, tab=1) for i in range(39)]
            + [log_row(1, 2000, 300, is_rand=1, play_ms=0, is_click=0, tab=7)])               # one random row in the mixed tab
    log = loader.annotate(loader.read_logs(_dataset(tmp_path, early, [], rand)))
    decision = loader.screen_decision(loader.tab_table(log))
    assert decision["clean"] and decision["tabs_used"] == [1]
    assert decision["random_row_share"]["mixed"] == pytest.approx(1 / 40)
    rows, counts = loader.random_rows(log, tabs=decision["tabs_used"])
    assert counts["random_rows_all_screens"] == 40 and counts["dropped_other_screen"] == 1 and counts["random_rows"] == 39
    assert set(rows.tab) == {1}


def test_viewer_arrays_give_history_as_a_prefix_of_first_exposures(tmp_path):
    d = _dataset(tmp_path,
                 [log_row(1, 10, 0), log_row(1, 11, 1), log_row(1, 10, 2), log_row(1, 12, 3)], [],
                 [log_row(1, 5, 4, is_rand=1)])
    log = loader.annotate(loader.read_logs(d))
    va = loader.viewer_arrays(log)[1]
    assert list(va["first_videos"]) == [10, 11, 12, 5]       # distinct videos in order of first showing
    assert list(va["first_before"]) == [0, 1, 2, 2, 3]       # how many of them precede each exposure
    i = int(np.flatnonzero(va["is_rand"])[0])
    assert list(va["first_videos"][: va["first_before"][i]]) == [10, 11, 12]
