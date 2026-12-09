"""Import `audience_feed` items: TikTok links that consenting participants pasted from their own feeds.

This is the audience-sourced feed set the methods critique recommends for wave 1 (a short paid
seeding task: "paste 5 videos on this topic from your feed this week"). Each item is filed under
the participant's audience segment and kept apart from search-collected topics.

Only the video id, the creator (pseudonymised like every other creator), the segment, a batch
label and the submission time are kept. Every other CSV column, including any participant or
Prolific id and any free text, is read past and never stored (data minimisation; PRIVACY.md).
Short links (vm.tiktok.com) are skipped rather than resolved, since resolving them is a request
to TikTok per link.

CSV columns: `url` (required), `segment` (or pass segment=...), `submitted_at` (optional).
"""
from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path

from harness.corpus.store import Store, iso
from harness.corpus.tiktok import parse_video_url

_SEGMENT = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")


def _when(text: str | None) -> str | None:
    try:
        return iso(text.strip()) if text and text.strip() else None
    except ValueError:
        return None


def import_csv(store: Store, path: Path, batch: str, now: datetime, segment: str | None = None) -> dict:
    """Import one CSV. Returns counts: imported, duplicates (already in that segment), skipped
    (not a full TikTok video link, or an invalid segment label)."""
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        if "url" not in fields:
            raise ValueError("the CSV needs a 'url' column")
        if segment is None and "segment" not in fields:
            raise ValueError("no segment: add a 'segment' column or pass a segment")
        r = {"imported": 0, "duplicates": 0, "skipped": 0}
        for row in reader:
            seg = (segment or row.get("segment") or "").strip().lower()
            parsed = parse_video_url(row.get("url") or "")
            if not parsed or not _SEGMENT.fullmatch(seg):
                r["skipped"] += 1
                continue
            handle, video_id = parsed
            new = store.add_audience_item({"video_id": video_id, "handle": handle, "platform": "tiktok"},
                                          segment=seg, batch=batch, imported_at=now,
                                          submitted_at=_when(row.get("submitted_at")))
            r["imported" if new else "duplicates"] += 1
    return r
