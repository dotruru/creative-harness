import pytest

from harness import config, gateway
from harness.corpus import monid
from harness.trace import Trace


def _no_real_calls(*a, **k):
    raise RuntimeError("real fal/LLM/Monid call attempted in a unit test")


@pytest.fixture(autouse=True)
def _guard_real_calls(monkeypatch):
    """Each test starts in non-fake mode with real backends disabled and back-off sleeps skipped.
    Tests opt into fake mode with `fake_env`, or patch a `_real_*` function themselves."""
    monkeypatch.setattr(config, "FAKE", False)
    for name in ("_real_chat", "_real_vision", "_real_generate"):
        monkeypatch.setattr(gateway, name, _no_real_calls)
    monkeypatch.setattr(gateway, "_sleep", lambda s: None)
    monkeypatch.setattr(monid, "_http", _no_real_calls)
    monkeypatch.setattr(monid, "_keychain", _no_real_calls)
    monkeypatch.setattr(monid, "_sleep", lambda s: None)
    gateway.clear_fake_replies()
    yield
    gateway.clear_fake_replies()


@pytest.fixture
def fake_env(monkeypatch):
    monkeypatch.setenv("HARNESS_FAKE", "1")
    monkeypatch.setattr(config, "FAKE", True)


@pytest.fixture
def tmp_trace(tmp_path):
    return Trace(tmp_path / "trace.json", budget_usd=100.0)
