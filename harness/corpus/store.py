"""Local SQLite store for the attention corpus, under corpus/data/ (gitignored, never published).

- One row per video, keyed by the platform's video id, so a video found by several queries or
  topics is stored once and linked to each (video_topics).
- Counts are never overwritten: every collection appends a snapshot with its collected_at, so a
  video's views and likes can be read at day 1, 3 and 7 after posting (DATA-ACCESS.md,
  "Continuous pipeline": re-poll at day 1, 3 and 7 for a growth curve).
- Creator handles are pseudonymised. Every table keys creators by a salted SHA-256 of the
  handle; the handle itself sits only in `creators`, where collection needs it to fetch the
  creator's feed. The salt is random per data folder and stays in it. Page URLs contain the
  handle, so they are not stored; `page_url` rebuilds one locally when needed. Every video keeps
  its numeric TikTok id as `embed_id`, which is all the official embed player needs
  (harness/corpus/tiktok.py) and all a public release contains (release.py, PRIVACY.md).
- Every video carries creator_id, posted_at, collected_at (first collection) and first_source,
  so stimuli can be kept creator- and time-disjoint from audience feeds.
- Items pasted in by consenting participants from their own feeds (`audience_feed`) live in
  their own table, by audience segment, apart from search-collected topics. No participant id
  is ever stored.
- `forget` deletes a creator and everything collected from them, and keeps only the salted id
  on an opt-out list so they are never collected again.
"""
from __future__ import annotations

import hashlib
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from harness.corpus import tiktok

RECHECK_DAYS = (1, 3, 7)

_SCHEMA = """
create table if not exists videos (
  video_id text primary key, platform text, embed_id text, creator_id text, caption text,
  duration_s integer, posted_at text, collected_at text, first_source text);
create table if not exists audience_items (
  video_id text, segment text, batch text, submitted_at text, imported_at text,
  primary key (video_id, segment));
create table if not exists video_topics (
  video_id text, topic text, query text, found_at text, primary key (video_id, topic, query));
create table if not exists snapshots (
  video_id text, collected_at text, views integer, likes integer, comments integer, shares integer,
  source text, primary key (video_id, collected_at));
create table if not exists creators (
  creator_id text primary key, handle text, platform text, collected_at text);
create table if not exists creator_snapshots (
  creator_id text, collected_at text, followers integer, following integer, posts integer,
  total_likes integer, verified integer, primary key (creator_id, collected_at));
create table if not exists fetches (creator_id text, kind text, fetched_at text, ok integer);
create table if not exists optouts (creator_id text primary key, at text);
"""


def iso(t: datetime | str) -> str:
    """UTC, second precision, trailing Z, so stored times sort and compare as strings."""
    if isinstance(t, str):
        t = datetime.fromisoformat(t.replace("Z", "+00:00"))
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _embed_id(video_id: str) -> str | None:
    try:
        return tiktok.embed_id(video_id)
    except ValueError:
        return None


def parse(t: str) -> datetime:
    return datetime.fromisoformat(t.replace("Z", "+00:00"))


class Store:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        salt = self.dir / "salt"
        if not salt.exists():
            salt.write_text(secrets.token_hex(16))
        self._salt = salt.read_text().strip()
        self.db_path = self.dir / "corpus.sqlite"
        self.db = sqlite3.connect(self.db_path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)

    # ---------- creators ----------

    def creator_id(self, handle: str) -> str:
        h = handle.strip().lstrip("@").lower()
        return hashlib.sha256(f"{self._salt}:{h}".encode()).hexdigest()[:16]

    def handle(self, creator_id: str) -> str | None:
        r = self.db.execute("select handle from creators where creator_id=?", (creator_id,)).fetchone()
        return r["handle"] if r else None

    def opted_out(self, creator_id: str) -> bool:
        return self.db.execute("select 1 from optouts where creator_id=?", (creator_id,)).fetchone() is not None

    def add_creator_snapshot(self, creator_id: str, collected_at: datetime, p: dict) -> None:
        with self.db:
            self.db.execute("insert or ignore into creator_snapshots values (?,?,?,?,?,?,?)",
                            (creator_id, iso(collected_at), p.get("followers"), p.get("following"),
                             p.get("posts"), p.get("total_likes"), int(bool(p.get("verified")))))

    def creator_snapshots(self, creator_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "select * from creator_snapshots where creator_id=? order by collected_at", (creator_id,))]

    def record_fetch(self, creator_id: str, kind: str, at: datetime, ok: bool) -> None:
        with self.db:
            self.db.execute("insert into fetches values (?,?,?,?)", (creator_id, kind, iso(at), int(ok)))

    def last_fetch(self, creator_id: str, kind: str) -> str | None:
        r = self.db.execute("select max(fetched_at) m from fetches where creator_id=? and kind=?",
                            (creator_id, kind)).fetchone()
        return r["m"]

    def creators_needing_baseline(self, topic: str) -> list[str]:
        """Creators with a video in this topic whose feed was never fetched, most videos first."""
        rows = self.db.execute("""
            select v.creator_id, count(*) n from videos v join video_topics i using (video_id)
            where i.topic=? and v.creator_id not in (select creator_id from fetches where kind='videos')
            group by v.creator_id order by n desc, min(v.collected_at), v.creator_id""", (topic,))
        return [r["creator_id"] for r in rows]

    def creators_needing_profile(self, topic: str) -> list[str]:
        rows = self.db.execute("""
            select distinct v.creator_id from videos v join video_topics i using (video_id)
            where i.topic=? and v.creator_id not in (select creator_id from fetches where kind='profile')
            order by v.creator_id""", (topic,))
        return [r["creator_id"] for r in rows]

    # ---------- videos and snapshots ----------

    def add_video(self, v: dict, collected_at: datetime, topic: str | None = None, query: str | None = None,
                  source: str = "search") -> bool:
        """Store a video once and link it to the topic/query that found it. True if the video is new.
        `source` (search, creator_feed or audience_feed) is kept for the first sighting. Videos from
        opted-out creators are dropped. Any `url` in `v` is ignored: URLs hold the handle."""
        cid = self.creator_id(v["handle"])
        if self.opted_out(cid):
            return False
        at = iso(collected_at)
        with self.db:
            self.db.execute("insert or ignore into creators values (?,?,?,?)",
                            (cid, v["handle"].lstrip("@"), v.get("platform", "tiktok"), at))
            new = self.db.execute("insert or ignore into videos values (?,?,?,?,?,?,?,?,?)", (
                v["video_id"], v.get("platform", "tiktok"), _embed_id(v["video_id"]), cid, v.get("caption"),
                v.get("duration_s"), iso(v["posted_at"]) if v.get("posted_at") else None, at,
                source)).rowcount == 1
            if topic:
                self.db.execute("insert or ignore into video_topics values (?,?,?,?)", (v["video_id"], topic, query, at))
        return new

    def add_snapshot(self, video_id: str, collected_at: datetime, c: dict, source: str) -> None:
        with self.db:
            self.db.execute("insert or ignore into snapshots values (?,?,?,?,?,?,?)", (
                video_id, iso(collected_at), c.get("views"), c.get("likes"), c.get("comments"),
                c.get("shares"), source))

    def snapshots(self, video_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "select * from snapshots where video_id=? order by collected_at", (video_id,))]

    def videos(self, topic: str | None = None) -> list[dict]:
        if topic is None:
            rows = self.db.execute("select * from videos order by collected_at, video_id")
        else:
            rows = self.db.execute("""select distinct v.* from videos v join video_topics i using (video_id)
                                      where i.topic=? order by v.collected_at, v.video_id""", (topic,))
        return [dict(r) for r in rows]

    def page_url(self, video_id: str) -> str | None:
        """The public page URL, rebuilt from the locally held handle. Never stored or released."""
        v = self.video(video_id)
        h = self.handle(v["creator_id"]) if v else None
        return tiktok.page_url(h, video_id) if h else None

    # ---------- audience feeds (consenting participants) ----------

    def add_audience_item(self, v: dict, segment: str, batch: str, imported_at: datetime,
                          submitted_at: datetime | str | None) -> bool:
        """A video a participant saw in their own feed, filed under their audience segment.
        True if new for this segment."""
        self.add_video(v, imported_at, source="audience_feed")
        if self.opted_out(self.creator_id(v["handle"])):
            return False
        with self.db:
            return self.db.execute("insert or ignore into audience_items values (?,?,?,?,?)", (
                v["video_id"], segment, batch, iso(submitted_at) if submitted_at else None,
                iso(imported_at))).rowcount == 1

    def audience_videos(self, segment: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("""select v.* from videos v join audience_items a using (video_id)
                                                    where a.segment=? order by a.imported_at, v.video_id""",
                                                 (segment,))]

    def audience_status(self) -> dict[str, dict]:
        rows = self.db.execute("""select a.segment, count(*) n, count(distinct v.creator_id) c
                                  from audience_items a join videos v using (video_id) group by a.segment""")
        return {r["segment"]: {"items": r["n"], "creators": r["c"]} for r in rows}

    def video(self, video_id: str) -> dict | None:
        r = self.db.execute("select * from videos where video_id=?", (video_id,)).fetchone()
        return dict(r) if r else None

    def creator_videos(self, creator_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "select * from videos where creator_id=? order by posted_at", (creator_id,))]

    def topics_for(self, video_id: str) -> set[str]:
        return {r["topic"] for r in self.db.execute("select topic from video_topics where video_id=?", (video_id,))}

    def latest_snapshot(self, video_id: str) -> dict | None:
        r = self.db.execute("select * from snapshots where video_id=? order by collected_at desc limit 1",
                            (video_id,)).fetchone()
        return dict(r) if r else None

    # ---------- re-checks ----------

    def due_rechecks(self, now: datetime) -> dict[str, int]:
        """{creator_id: earliest due day} for topic videos whose day-1/3/7 re-check has come.

        A check is done once a snapshot was taken after the due point, or once the creator's feed
        was fetched after it (the feed lists only the latest 10 videos, so an older video can drop
        out; re-trying would waste calls)."""
        due: dict[str, int] = {}
        rows = self.db.execute("""select distinct v.video_id, v.creator_id, v.posted_at from videos v
                                  join video_topics i using (video_id) where v.posted_at is not null""")
        for r in rows:
            posted = parse(r["posted_at"])
            last_snap = (self.latest_snapshot(r["video_id"]) or {}).get("collected_at") or ""
            last_feed = self.last_fetch(r["creator_id"], "videos") or ""
            for d in RECHECK_DAYS:
                point = posted + timedelta(days=d)
                if now < point:
                    break
                p = iso(point)
                if last_snap >= p or last_feed >= p:
                    continue
                due[r["creator_id"]] = min(d, due.get(r["creator_id"], d))
                break
        return due

    # ---------- privacy ----------

    def forget(self, handle: str) -> int:
        """Delete a creator and every video and snapshot from them; block re-collection.
        Returns how many videos were removed."""
        cid = self.creator_id(handle)
        ids = [r["video_id"] for r in self.db.execute("select video_id from videos where creator_id=?", (cid,))]
        with self.db:
            for t in ("snapshots", "video_topics", "audience_items"):
                self.db.executemany(f"delete from {t} where video_id=?", [(i,) for i in ids])
            self.db.execute("delete from videos where creator_id=?", (cid,))
            for t in ("creators", "creator_snapshots", "fetches"):
                self.db.execute(f"delete from {t} where creator_id=?", (cid,))
            self.db.execute("insert or ignore into optouts values (?,?)", (cid, iso(datetime.now(timezone.utc))))
        return len(ids)

    # ---------- summary ----------

    def status(self) -> dict[str, dict]:
        out = {}
        for r in self.db.execute("select distinct topic from video_topics order by topic").fetchall():
            topic = r["topic"]
            q = lambda sql: self.db.execute(sql, (topic,)).fetchone()[0]  # noqa: E731
            base = "from videos v join video_topics i using (video_id) where i.topic=?"
            out[topic] = {
                "videos": q(f"select count(distinct v.video_id) {base}"),
                "creators": q(f"select count(distinct v.creator_id) {base}"),
                "creators_with_baseline": q(f"select count(distinct v.creator_id) {base} and v.creator_id in "
                                            "(select creator_id from fetches where kind='videos' and ok=1)"),
                "snapshots": q("select count(*) from snapshots where video_id in "
                               "(select video_id from video_topics where topic=?)"),
            }
        return out
