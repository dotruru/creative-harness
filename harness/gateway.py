"""One door to every paid model: fal generators and LLM/vision models via OpenRouter on fal.

Every call checks the budget first, retries twice (2 s, 8 s), logs to the trace, and has a
deterministic fake mode (config.FAKE) so the pipeline runs offline.
"""
from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from harness import config
from harness.trace import BudgetExceeded, Trace

OPENROUTER_BASE_URL = "https://fal.run/openrouter/router/openai/v1"
BACKOFF_S = (2, 8)
# chat/vision take no cost argument; these per-call estimates are what the budget check and log use.
CHAT_EST_USD = 0.01
VISION_EST_USD = 0.02
_VIDEO_HINTS = ("video", "i2v", "t2v")


class GatewayError(Exception):
    pass


# ---------- fake mode ----------

_FAKE_REPLIES: dict[str, str | Callable[[str], str]] = {}


def register_fake_reply(key: str, reply: str | Callable[[str], str]) -> None:
    """Canned fake reply for chat/vision. `key` matches the node id exactly, else a substring of the model id.
    A callable reply receives the flattened prompt text."""
    _FAKE_REPLIES[key] = reply


def clear_fake_replies() -> None:
    _FAKE_REPLIES.clear()


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _flatten(messages: list[dict]) -> str:
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            out.extend(p.get("text", "") for p in c if isinstance(p, dict))
        else:
            out.append(str(c))
    return "\n".join(out)


def _fake_text(model: str, node: str, text: str) -> str:
    reply = _FAKE_REPLIES.get(node)
    if reply is None:
        reply = next((r for k, r in _FAKE_REPLIES.items() if k in model), None)
    if reply is None:
        return f"fake-{_digest(model, node, text)[:16]}"
    return reply(text) if callable(reply) else reply


def _fake_dir(trace: Trace) -> Path:
    d = trace.path.parent / "fake_media"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fake_generate(endpoint: str, arguments: dict, trace: Trace) -> dict:
    h = _digest(endpoint, arguments)
    d = _fake_dir(trace)
    if any(k in endpoint for k in _VIDEO_HINTS):
        out = d / f"{h[:16]}.mp4"
        if not out.exists():
            subprocess.run([config.FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi",
                            "-i", "testsrc2=size=512x512:rate=24:duration=2",
                            "-pix_fmt", "yuv420p", str(out)], check=True)
        return {"video": {"url": out.resolve().as_uri()}}
    from PIL import Image

    out = d / f"{h[:16]}.png"
    if not out.exists():
        Image.new("RGB", (512, 512), tuple(bytes.fromhex(h[:6]))).save(out)
    return {"images": [{"url": out.resolve().as_uri()}]}


# ---------- real backends (patched in tests) ----------

def _client():
    from openai import OpenAI

    if not config.FAL_KEY:
        raise GatewayError("FAL_KEY is not set (copy .env.example to .env)")
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key="unused",
                  default_headers={"Authorization": f"Key {config.FAL_KEY}"})


def _real_chat(model: str, messages: list[dict]) -> str:
    resp = _client().chat.completions.create(model=model, messages=messages)
    return resp.choices[0].message.content or ""


def _real_vision(model: str, messages: list[dict]) -> str:
    return _real_chat(model, messages)


def _real_generate(endpoint: str, arguments: dict) -> dict:
    import fal_client

    return fal_client.subscribe(endpoint, arguments=arguments)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


# ---------- shared call path ----------

def _call(fn: Callable[[], Any], trace: Trace, stage: int, node: str, action: str, model: str,
          input: str, est_cost_usd: float) -> Any:
    if not trace.can_spend(est_cost_usd):
        raise BudgetExceeded(f"{action} {model} at {node} would cost ${est_cost_usd:.4f}; "
                             f"${trace.spent():.4f} of ${trace.budget_usd:.2f} spent")
    last: Exception | None = None
    for attempt in range(len(BACKOFF_S) + 1):
        try:
            result = fn()
            break
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001 - any backend failure is retried
            last = e
            if attempt < len(BACKOFF_S):
                _sleep(BACKOFF_S[attempt])
    else:
        trace.log(stage, node, "error", model, input, repr(last), 0.0,
                  f"{action} failed after {len(BACKOFF_S) + 1} attempts: {last!r}")
        raise GatewayError(f"{action} {model} failed: {last!r}") from last
    out = result if isinstance(result, str) else json.dumps(result)
    trace.log(stage, node, action, model, input, out[:2000], est_cost_usd,
              "fake" if config.FAKE else "")
    return result


def chat(model: str, messages: list[dict], trace: Trace, stage: int, node: str) -> str:
    text = _flatten(messages)
    fn = (lambda: _fake_text(model, node, text)) if config.FAKE else (lambda: _real_chat(model, messages))
    return _call(fn, trace, stage, node, "chat", model, text[:500], CHAT_EST_USD)


def _data_url(p: Path) -> str:
    mime = mimetypes.guess_type(str(p))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(Path(p).read_bytes()).decode()}"


def vision(model: str, prompt: str, image_paths: list[Path], trace: Trace, stage: int, node: str) -> str:
    paths = [Path(p) for p in image_paths]
    if config.FAKE:
        fn = lambda: _fake_text(model, node, prompt + "|" + "|".join(p.name for p in paths))  # noqa: E731
    else:
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": _data_url(p)}} for p in paths]
        fn = lambda: _real_vision(model, [{"role": "user", "content": content}])  # noqa: E731
    return _call(fn, trace, stage, node, "vision", model, ",".join(map(str, paths)), VISION_EST_USD)


def generate(endpoint: str, arguments: dict, trace: Trace, stage: int, node: str, est_cost_usd: float) -> dict:
    fn = (lambda: _fake_generate(endpoint, arguments, trace)) if config.FAKE else (
        lambda: _real_generate(endpoint, arguments))
    return _call(fn, trace, stage, node, "generate", endpoint, json.dumps(arguments)[:500], est_cost_usd)


def download(url: str, dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(url)
    if parsed.scheme == "file":
        shutil.copyfile(urllib.request.url2pathname(parsed.path), dest)
    else:
        with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
    return dest
