"""Per-topic collection for the attention corpus, through Monid's free TikTok endpoints.

One pass, within a call budget, in this order:

1. Re-checks. Creators with a video due its day-1, 3 or 7 re-check get their feed re-fetched
   (/free/tiktok/videos returns their latest 10 videos with counts), which snapshots every one
   of those videos in one call. At most RECHECK_SHARE of the budget.
2. Searches. Each topic's queries, newest-first (sortBy date-posted) in a rolling window, in whole
   rounds; a topic runs `weight` queries per round, so a deeper topic (food, for wave 1 of the
   study) gets proportionally more searches and creators. At most SEARCH_SHARE of what is left.
   Not most-liked: a sample of winners makes whatever they share look like a cause
   (survivorship bias; Salganik et al. on social influence, and the "Pitfalls" section of the
   attention-study notes). Newest-first keeps the flops, and their counts are re-checked later.
   Results longer than the topic's max_duration_s are skipped.
3. Creators. For creators found by search, round-robin across topics (`weight` per cycle): their latest videos (the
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
class TopicConfig:
    name: str
    queries: list[str]
    description: str = ""
    platform: str = "tiktok"
    sort_by: str = "date-posted"
    posted_within: str | None = "this-week"
    limit: int = 20
    max_duration_s: int | None = 90
    weight: int = 1
    extra: dict = field(default_factory=dict)


def load_topics(path: Path) -> dict[str, TopicConfig]:
    raw = yaml.safe_load(Path(path).read_text())
    defaults = raw.get("defaults", {})
    out = {}
    for name, spec in raw["topics"].items():
        merged = {**defaults, **spec}
        if merged.get("sort_by") == "most-liked":
            raise ValueError(f"topic {name!r} sorts by most-liked; use date-posted to avoid survivorship bias")
        out[name] = TopicConfig(name=name, queries=list(merged["queries"]), description=merged.get("description", ""),
                              platform=merged.get("platform", "tiktok"), sort_by=merged.get("sort_by", "date-posted"),
                              posted_within=merged.get("posted_within"), limit=int(merged.get("limit", 20)),
                              max_duration_s=merged.get("max_duration_s"), weight=int(merged.get("weight", 1)))
    return out


def video_record(v: dict) -> dict:
    return {"video_id": str(v["id"]), "platform": "tiktok", "handle": v["author"]["handle"],
            "caption": v.get("text"), "duration_s": v.get("durationSeconds"), "posted_at": v.get("postedAt")}


def counts(v: dict) -> dict:
    return {k: v.get(k) for k in ("views", "likes", "comments", "shares")}


def _search_body(topic: TopicConfig, query: str) -> dict:
    body = {"query": query, "sortBy": topic.sort_by}
    if topic.posted_within:
        body["postedWithin"] = topic.posted_within
    body["limit"] = topic.limit
    return body


def _empty() -> dict:
    return {"searches": 0, "videos_new": 0, "videos_seen": 0, "skipped_long": 0,
            "creators_baselined": 0, "profiles": 0, "not_found": 0}


class _Pass:
    def __init__(self, store: Store, client: MonidClient, now: Callable[[], datetime], log: Callable[[str], None]):
        self.store, self.client, self.now, self.log = store, client, now, log
        self.report = {"calls": 0, "stopped": None, "rechecks": 0, "errors": [], "topics": {}}

    def stat(self, topic: str) -> dict:
        return self.report["topics"].setdefault(topic, _empty())

    def search(self, topic: TopicConfig, query: str) -> None:
        out = self.client.run("/free/tiktok/search", _search_body(topic, query))
        at, s = self.now(), self.stat(topic.name)
        s["searches"] += 1
        for v in out.get("videos", []):
            if topic.max_duration_s and (v.get("durationSeconds") or 0) > topic.max_duration_s:
                s["skipped_long"] += 1
                continue
            rec = video_record(v)
            if self.store.opted_out(self.store.creator_id(rec["handle"])):
                continue
            s["videos_new" if self.store.add_video(rec, at, topic=topic.name, query=query) else "videos_seen"] += 1
            self.store.add_snapshot(rec["video_id"], at, counts(v), source="search")
        self.log(f"search {topic.name} {query!r}: {len(out.get('videos', []))} results")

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
            self.store.add_video(rec, at, source="creator_feed")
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

    def attempt(self, fn: Callable[[], None], topic: str | None, what: str) -> None:
        """Run one call. NotFound and other Monid errors are logged and the pass goes on; CallLimit propagates."""
        try:
            fn()
        except CallLimit:
            raise
        except NotFound:
            if topic:
                self.stat(topic)["not_found"] += 1
            self.log(f"{what}: not found")
        except MonidError as e:
            self.report["errors"].append(f"{what}: {e}")
            self.log(f"{what}: {e}")


def collect(store: Store, client: MonidClient, topics: list[TopicConfig], now: Callable[[], datetime] | None = None,
            max_rounds: int | None = None, log: Callable[[str], None] = lambda m: None) -> dict:
    """One collection pass. Returns a report: calls used, why it stopped (if a cap was hit),
    re-checks done, errors, and per-topic counts."""
    now = now or (lambda: datetime.now(timezone.utc))
    p = _Pass(store, client, now, log)
    for topic in topics:
        p.stat(topic.name)
    start = client.calls_made
    try:
        # 1. re-checks
        due = sorted(store.due_rechecks(now()).items(), key=lambda kv: (kv[1], kv[0]))
        cap = int(client.remaining * RECHECK_SHARE) or (1 if due and client.remaining > 1 else 0)
        for cid, day in due[:cap]:
            p.attempt(lambda: p.feed(cid), None, f"recheck day {day}")
            p.report["rechecks"] += 1

        # 2. searches: whole rounds, each running `weight` queries per topic; if not even one round
        #    fits, one partial round, highest weight first
        for topic, q in _search_plan(topics, max(1, int(client.remaining * SEARCH_SHARE)), max_rounds):
            p.attempt(lambda: p.search(topic, q), topic.name, f"search {topic.name} {q!r}")

        # 3. creators: feed baseline, then profile; each cycle takes `weight` creators per topic
        queues = {t.name: list(dict.fromkeys(store.creators_needing_baseline(t.name)
                                             + store.creators_needing_profile(t.name))) for t in topics}
        done: set[str] = set()
        while client.remaining > 0 and any(queues.values()):
            for topic in topics:
                for _ in range(topic.weight):
                    q = queues[topic.name]
                    while q and q[0] in done:
                        q.pop(0)
                    if not q or client.remaining <= 0:
                        break
                    cid = q.pop(0)
                    done.add(cid)
                    _creator(p, cid, topic.name)
    except CallLimit as e:
        p.report["stopped"] = str(e)
        log(f"stopped: {e}")
    p.report["calls"] = client.calls_made - start
    return p.report


def _search_plan(topics: list[TopicConfig], calls: int, max_rounds: int | None) -> list[tuple[TopicConfig, str]]:
    w = sum(t.weight for t in topics)
    most = max((-(-len(t.queries) // t.weight) for t in topics), default=0)
    if max_rounds is not None:
        most = min(most, max_rounds)
    if not w or not most:
        return []
    rounds = [[(t, q) for t in topics for q in t.queries[r * t.weight:(r + 1) * t.weight]] for r in range(most)]
    full = calls // w
    if full:
        return [x for r in rounds[:full] for x in r]
    by_weight = sorted(topics, key=lambda t: -t.weight)
    interleaved = [(t, t.queries[k]) for k in range(max(t.weight for t in topics))
                   for t in by_weight if k < t.weight and k < len(t.queries)]
    return interleaved[:calls]


def _creator(p: _Pass, cid: str, topic: str) -> None:
    """Feed baseline (if never fetched), then profile (if never fetched): one or two calls."""
    store, client = p.store, p.client
    if not store.last_fetch(cid, "videos"):
        p.attempt(lambda: p.feed(cid), topic, f"feed {topic}")
        if _ok_feed(store, cid):
            p.stat(topic)["creators_baselined"] += 1
    if client.remaining > 0 and not store.last_fetch(cid, "profile"):
        before = len(store.creator_snapshots(cid))
        p.attempt(lambda: p.profile(cid), topic, f"profile {topic}")
        if len(store.creator_snapshots(cid)) > before:
            p.stat(topic)["profiles"] += 1


def _ok_feed(store: Store, cid: str) -> bool:
    r = store.db.execute("select ok from fetches where creator_id=? and kind='videos' order by fetched_at desc limit 1",
                         (cid,)).fetchone()
    return bool(r and r["ok"])
