"""TikTok ids and URLs: the official embed player, page URLs, and parsing pasted links.

Stimuli are played through TikTok's official embed player (https://www.tiktok.com/player/v1/{id},
documented on developers.tiktok.com), never re-hosted, so the platform serves each video under the
uploader's own publication choice. The defaults hide the caption, music info and related videos.
The player's postMessage events (onStateChange, onCurrentTime, onPlayerError) are what a feed app
would log. The embed id is the numeric video id.
"""
from __future__ import annotations

import re
from urllib.parse import urlencode, urlparse

PLAYER = "https://www.tiktok.com/player/v1/"
EMBED_DEFAULTS = {"autoplay": 1, "controls": 0, "description": 0, "music_info": 0, "rel": 0}
_ID = re.compile(r"\d{6,25}")
_PATH = re.compile(r"^/@([A-Za-z0-9._]{1,64})/video/(\d{6,25})/?$")


def embed_id(video_id: str) -> str:
    video_id = str(video_id)
    if not _ID.fullmatch(video_id):
        raise ValueError(f"not a TikTok video id: {video_id!r}")
    return video_id


def embed_url(video_id: str, **params: int) -> str:
    """The official TikTok embed player URL for a video id. Keyword options override the defaults."""
    return PLAYER + embed_id(video_id) + "?" + urlencode({**EMBED_DEFAULTS, **params})


def page_url(handle: str, video_id: str) -> str:
    return f"https://www.tiktok.com/@{handle.lstrip('@')}/video/{embed_id(video_id)}"


def parse_video_url(url: str) -> tuple[str, str] | None:
    """(handle, video id) from a full TikTok video link, or None. Short links (vm.tiktok.com) are not
    resolved, since that would mean a request to TikTok for each one."""
    u = urlparse(url.strip() if "://" in url else "https://" + url.strip())
    host = (u.hostname or "").lower()
    if host not in {"tiktok.com", "www.tiktok.com", "m.tiktok.com"}:
        return None
    m = _PATH.match(u.path)
    return (m.group(1), m.group(2)) if m else None
