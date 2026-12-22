import pytest

from harness import config
from harness.corpus import monid


def _no_real_calls(*a, **k):
    raise RuntimeError("real Monid call attempted in a unit test")


@pytest.fixture(autouse=True)
def _guard_real_calls(monkeypatch):
    """Each test starts in non-fake mode with the real backend disabled and back-off sleeps skipped.
    Tests opt into fake mode with `fake_env`, or patch `_http` themselves."""
    monkeypatch.setattr(config, "FAKE", False)
    monkeypatch.setattr(monid, "_http", _no_real_calls)
    monkeypatch.setattr(monid, "_keychain", _no_real_calls)
    monkeypatch.setattr(monid, "_sleep", lambda s: None)
    yield


@pytest.fixture
def fake_env(monkeypatch):
    monkeypatch.setenv("HARNESS_FAKE", "1")
    monkeypatch.setattr(config, "FAKE", True)
