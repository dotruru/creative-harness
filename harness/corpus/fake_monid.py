"""Fake Monid runs for HARNESS_FAKE=1: invented fixtures in the shape of real responses, made
deterministic per input. Different queries give different video ids; creators are drawn from a
pool of 24 invented handles, so the same creator turns up under several queries, as in real search."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

_FIX = Path(__file__).parent / "fixtures"
_POOL = [f"fake_creator_{i:02d}" for i in range(1, 25)]


def _load(name: str) -> dict:
    return json.loads((_FIX / name).read_text())


def _h(*parts) -> int:
    return int(hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12], 16)


def _vid(*parts) -> str:
    return str(7_000_000_000_000_000_000 + _h(*parts) % 900_000_000_000_000_000)


def _retarget(v: dict, vid: str, handle: str, scale: float) -> dict:
    v = copy.deepcopy(v)
    v["id"], v["url"] = vid, f"https://www.tiktok.com/@{handle}/video/{vid}"
    v["author"] = {"handle": handle, "displayName": handle.replace("_", " ").title()}
    v["thumbnailUrl"] = f"https://example.invalid/thumb/{vid}.jpeg"
    for k in ("views", "likes", "comments", "shares"):
        v[k] = int(v[k] * scale)
    return v


def fake_run(endpoint: str, body: dict) -> dict:
    """A full run envelope, as POST /v1/run returns it."""
    if endpoint == "/free/tiktok/search":
        env = _load("tiktok_search.json")
        q = body.get("query", "")
        vids = [_retarget(v, _vid(q, i), _POOL[_h(q, i, "creator") % len(_POOL)], 0.5 + (_h(q, i) % 100) / 50)
                for i, v in enumerate(env["output"]["videos"])][: int(body.get("limit", 20))]
        env["output"] = {"query": q, "videos": vids}
    elif endpoint == "/free/tiktok/videos":
        env = _load("tiktok_videos.json")
        handle = body["handle"].lstrip("@")
        env["output"] = {"handle": handle, "videos": [
            _retarget(v, _vid(handle, i), handle, 0.2 + (_h(handle) % 100) / 25)
            for i, v in enumerate(env["output"]["videos"])][: int(body.get("limit", 10))]}
    elif endpoint == "/free/tiktok/profile":
        env = _load("tiktok_profile.json")
        handle = body["handle"].lstrip("@")
        out = env["output"]
        out.update(handle=handle, displayName=handle.replace("_", " ").title(),
                   url=f"https://www.tiktok.com/@{handle}", followers=1_000 + _h(handle) % 900_000,
                   avatarUrl=f"https://example.invalid/avatar/{handle}.jpeg")
    else:
        raise ValueError(f"no fake for {endpoint}")
    env["runId"] = f"01FAKE{_h(endpoint, body):020d}"[:26]
    env["endpoint"] = endpoint
    return env
