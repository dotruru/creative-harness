"""Per-ICP collection for the attention corpus, through Monid's free TikTok endpoints.

One pass, within a call budget, in this order:

1. Re-checks. Creators with a video due its day-1, 3 or 7 re-check get their feed re-fetched
   (/free/tiktok/videos returns their latest 10 videos with counts), which snapshots every one
   of those videos in one call. At most RECHECK_SHARE of the budget.
2. Searches. Each ICP's queries, newest-first (sortBy date-posted) in a rolling window, in whole
   rounds so every ICP gets the same number of searches. At most SEARCH_SHARE of what is left.
   Not most-liked: a sample of winners makes whatever they share look like a cause
   (survivorship bias; Salganik et al. on social influence, and the "Pitfalls" section of the
   attention-study notes). Newest-first keeps the flops, and their counts are re-checked later.
   Results longer than the ICP's max_duration_s are skipped.
3. Creators. For creators found by search, round-robin across ICPs: their latest videos (the
   per-creator baseline in metrics.py) and their profile (followers, a covariate). Two calls each.

Every count goes into the store as a snapshot with collected_at; nothing is overwritten. A cap
(run budget, 50 an hour, 200 a day, or a 429) stops the pass cleanly and is reported.
Only public, logged-out data is requested; Monid does the fetching. No video files are downloaded.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import yaml

from harness.corpus.monid import CallLimit, MonidClient, MonidError, NotFound
from harness.corpus.store import Store

RECHECK_SHARE = 0.25
SEARCH_SHARE = 0.5
FEED_LIMIT = 10


@dataclass
class ICPConfig:
    name: str
    queries: list[str]
    description: str = ""
    platform: str = "tiktok"
    sort_by: str = "date-posted"
    posted_within: str | None = "this-week"
    limit: int = 20
    max_duration_s: int | None = 90
    extra: dict = field(default_factory=dict)


def load_icps(path: Path) -> dict[str, ICPConfig]:
    raw = yaml.safe_load(Path(path).read_text())
    defaults = raw.get("defaults", {})
    out = {}
    for name, spec in raw["icps"].items():
        merged = {**defaults, **spec}
        if merged.get("sort_by") == "most-liked":
            raise ValueError(f"ICP {name!r} sorts by most-liked; use date-posted to avoid survivorship bias")
        out[name] = ICPConfig(name=name, queries=list(merged["queries"]), description=merged.get("description", ""),
                              platform=merged.get("platform", "tiktok"), sort_by=merged.get("sort_by", "date-posted"),
                              posted_within=merged.get("posted_within"), limit=int(merged.get("limit", 20)),
                              max_duration_s=merged.get("max_duration_s"))
    return out


def video_record(v: dict) -> dict:
    return {"video_id": str(v["id"]), "platform": "tiktok", "handle": v["author"]["handle"], "url": v.get("url"),
            "caption": v.get("text"), "duration_s": v.get("durationSeconds"), "posted_at": v.get("postedAt")}


def counts(v: dict) -> dict:
    return {k: v.get(k) for k in ("views", "likes", "comments", "shares")}


def _search_body(icp: ICPConfig, query: str) -> dict:
    body = {"query": query, "sortBy": icp.sort_by}
    if icp.posted_within:
        body["postedWithin"] = icp.posted_within
    body["limit"] = icp.limit
    return body


def _empty() -> dict:
    return {"searches": 0, "videos_new": 0, "videos_seen": 0, "skipped_long": 0,
            "creators_baselined": 0, "profiles": 0, "not_found": 0}


class _Pass:
    def __init__(self, store: Store, client: MonidClient, now: Callable[[], datetime], log: Callable[[str], None]):
        self.store, self.client, self.now, self.log = store, client, now, log
        self.report = {"calls": 0, "stopped": None, "rechecks": 0, "errors": [], "icps": {}}

    def stat(self, icp: str) -> dict:
        return self.report["icps"].setdefault(icp, _empty())

    def search(self, icp: ICPConfig, query: str) -> None:
        out = self.client.run("/free/tiktok/search", _search_body(icp, query))
        at, s = self.now(), self.stat(icp.name)
        s["searches"] += 1
        for v in out.get("videos", []):
            if icp.max_duration_s and (v.get("durationSeconds") or 0) > icp.max_duration_s:
                s["skipped_long"] += 1
                continue
            rec = video_record(v)
            if self.store.opted_out(self.store.creator_id(rec["handle"])):
                continue
            s["videos_new" if self.store.add_video(rec, at, icp=icp.name, query=query) else "videos_seen"] += 1
            self.store.add_snapshot(rec["video_id"], at, counts(v), source="search")
        self.log(f"search {icp.name} {query!r}: {len(out.get('videos', []))} results")

    def feed(self, cid: str) -> None:
        handle = self.store.handle(cid)
        try:
            out = self.client.run("/free/tiktok/videos", {"handle": handle, "limit": FEED_LIMIT})
        except NotFound:
            self.store.record_fetch(cid, "videos", self.now(), ok=False)
            raise
        at = self.now()
        for v in out.get("videos", []):
            rec = video_record(v)
            self.store.add_video(rec, at)
            self.store.add_snapshot(rec["video_id"], at, counts(v), source="creator_feed")
        self.store.record_fetch(cid, "videos", at, ok=True)

    def profile(self, cid: str) -> None:
        try:
            p = self.client.run("/free/tiktok/profile", {"handle": self.store.handle(cid)})
        except NotFound:
            self.store.record_fetch(cid, "profile", self.now(), ok=False)
            raise
        at = self.now()
        self.store.add_creator_snapshot(cid, at, {"followers": p.get("followers"), "following": p.get("following"),
                                                  "posts": p.get("posts"), "total_likes": p.get("likes"),
                                                  "verified": p.get("verified")})
        self.store.record_fetch(cid, "profile", at, ok=True)

    def attempt(self, fn: Callable[[], None], icp: str | None, what: str) -> None:
        """Run one call. NotFound and other Monid errors are logged and the pass goes on; CallLimit propagates."""
        try:
            fn()
        except CallLimit:
            raise
        except NotFound:
            if icp:
                self.stat(icp)["not_found"] += 1
            self.log(f"{what}: not found")
        except MonidError as e:
            self.report["errors"].append(f"{what}: {e}")
            self.log(f"{what}: {e}")


def collect(store: Store, client: MonidClient, icps: list[ICPConfig], now: Callable[[], datetime] | None = None,
            max_queries: int | None = None, log: Callable[[str], None] = lambda m: None) -> dict:
    """One collection pass. Returns a report: calls used, why it stopped (if a cap was hit),
    re-checks done, errors, and per-ICP counts."""
    now = now or (lambda: datetime.now(timezone.utc))
    p = _Pass(store, client, now, log)
    for icp in icps:
        p.stat(icp.name)
    start = client.calls_made
    try:
        # 1. re-checks
        due = sorted(store.due_rechecks(now()).items(), key=lambda kv: (kv[1], kv[0]))
        cap = int(client.remaining * RECHECK_SHARE) or (1 if due and client.remaining > 1 else 0)
        for cid, day in due[:cap]:
            p.attempt(lambda: p.feed(cid), None, f"recheck day {day}")
            p.report["rechecks"] += 1

        # 2. searches, in whole rounds across ICPs
        n = len(icps)
        rounds = max(1 if client.remaining >= n else 0, int(client.remaining * SEARCH_SHARE / n)) if n else 0
        rounds = min(rounds, max((len(i.queries) for i in icps), default=0))
        if max_queries is not None:
            rounds = min(rounds, max_queries)
        for r in range(rounds):
            for icp in icps:
                if r < len(icp.queries):
                    q = icp.queries[r]
                    p.attempt(lambda: p.search(icp, q), icp.name, f"search {icp.name} {q!r}")

        # 3. creators: feed baseline, then profile, round-robin across ICPs
        queues = {i.name: list(dict.fromkeys(store.creators_needing_baseline(i.name)
                                             + store.creators_needing_profile(i.name))) for i in icps}
        done: set[str] = set()
        while client.remaining > 0 and any(queues.values()):
            for icp in icps:
                q = queues[icp.name]
                while q and q[0] in done:
                    q.pop(0)
                if not q or client.remaining <= 0:
                    continue
                cid = q.pop(0)
                done.add(cid)
                if not store.last_fetch(cid, "videos"):
                    before = store.last_fetch(cid, "videos")
                    p.attempt(lambda: p.feed(cid), icp.name, f"feed {icp.name}")
                    if store.last_fetch(cid, "videos") != before and _ok_feed(store, cid):
                        p.stat(icp.name)["creators_baselined"] += 1
                if client.remaining > 0 and not store.last_fetch(cid, "profile"):
                    before = len(store.creator_snapshots(cid))
                    p.attempt(lambda: p.profile(cid), icp.name, f"profile {icp.name}")
                    if len(store.creator_snapshots(cid)) > before:
                        p.stat(icp.name)["profiles"] += 1
    except CallLimit as e:
        p.report["stopped"] = str(e)
        log(f"stopped: {e}")
    p.report["calls"] = client.calls_made - start
    return p.report


def _ok_feed(store: Store, cid: str) -> bool:
    r = store.db.execute("select ok from fetches where creator_id=? and kind='videos' order by fetched_at desc limit 1",
                         (cid,)).fetchone()
    return bool(r and r["ok"])
