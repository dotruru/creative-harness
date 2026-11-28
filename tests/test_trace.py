import json

import pytest

from harness.trace import BudgetExceeded, Trace


def test_trace_appends_and_sums_cost(tmp_path):
    t = Trace(tmp_path/"trace.json", budget_usd=1.0)
    t.log(7, "hook.text", "compare", "m", "in", "out", 0.25, "note")
    assert t.spent() == 0.25 and len(json.loads((tmp_path/"trace.json").read_text())) == 1


def test_trace_blocks_over_budget(tmp_path):
    t = Trace(tmp_path/"trace.json", budget_usd=0.5)
    t.log(5, "n", "gen", "m", "", "", 0.4, "")
    with pytest.raises(BudgetExceeded):
        t.log(5, "n", "gen", "m", "", "", 0.2, "")


def test_trace_events_returns_logged_dicts(tmp_path):
    t = Trace(tmp_path/"trace.json", budget_usd=1.0)
    t.log(2, "n", "research", "m", "in", "out", 0.0, "why")
    ev = t.events()[-1]
    assert ev["action"] == "research" and ev["note"] == "why" and "t" in ev
