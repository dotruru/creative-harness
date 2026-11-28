from pathlib import Path

import pytest
from PIL import Image

from harness import gateway
from harness.gateway import GatewayError, chat, download, generate, register_fake_reply
from harness.trace import BudgetExceeded, Trace


def test_fake_generate_is_deterministic(fake_env, tmp_trace):
    a = generate("fal-ai/flux/schnell", {"prompt": "x"}, tmp_trace, 5, "c1", 0.01)
    b = generate("fal-ai/flux/schnell", {"prompt": "x"}, tmp_trace, 5, "c1", 0.01)
    assert a == b


def test_retries_then_raises_and_logs(monkeypatch, tmp_trace):
    calls = []
    monkeypatch.setattr(gateway, "_real_generate", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(GatewayError):
        generate("e", {}, tmp_trace, 9, "n", 0.0)
    assert len(calls) == 3 and tmp_trace.events()[-1]["action"] == "error"


def test_budget_checked_before_call(fake_env, tmp_path):
    t = Trace(tmp_path/"t.json", budget_usd=0.01)
    with pytest.raises(BudgetExceeded):
        generate("e", {}, t, 5, "n", 0.05)


def test_fake_image_is_512_png_and_downloadable(fake_env, tmp_trace, tmp_path):
    out = generate("fal-ai/flux/schnell", {"prompt": "y"}, tmp_trace, 5, "c1", 0.01)
    p = download(out["images"][0]["url"], tmp_path / "dl" / "s.png")
    assert Image.open(p).size == (512, 512)


def test_fake_video_is_mp4(fake_env, tmp_trace, tmp_path):
    out = generate("fal-ai/kling-video/v2/image-to-video", {"prompt": "z"}, tmp_trace, 9, "b1", 0.5)
    p = download(out["video"]["url"], tmp_path / "v.mp4")
    assert p.stat().st_size > 0 and p.suffix == ".mp4"


def test_fake_chat_deterministic_and_canned(fake_env, tmp_trace):
    msgs = [{"role": "user", "content": "hi"}]
    assert chat("m", msgs, tmp_trace, 3, "n") == chat("m", msgs, tmp_trace, 3, "n")
    register_fake_reply("story", '{"ok": true}')
    assert chat("m", msgs, tmp_trace, 3, "story") == '{"ok": true}'
