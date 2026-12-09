"""Command line for the attention corpus.

    python -m harness.corpus collect --topic all --budget 40
    python -m harness.corpus status
    python -m harness.corpus forget <handle>
    python -m harness.corpus import-audience seed.csv --segment food_18_24 --batch seed-1
    python -m harness.corpus export --out release/
    python -m harness.corpus embed <video_id>

Data goes to corpus/data/ (gitignored), or corpus/data/fake/ when HARNESS_FAKE=1.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from harness import config
from harness.corpus import metrics, tiktok
from harness.corpus.audience import import_csv
from harness.corpus.collect import collect, load_topics
from harness.corpus.monid import CallLedger, MonidClient, MonidError
from harness.corpus.release import write_release
from harness.corpus.store import Store

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "corpus" / "topics.yaml"


def default_data_dir() -> Path:
    base = ROOT / "corpus" / "data"
    return base / "fake" if config.FAKE else base


def _ledger(data_dir: Path) -> CallLedger:
    return CallLedger(data_dir / "monid_calls.jsonl")


def _collect(a: argparse.Namespace) -> int:
    topics = load_topics(a.config)
    names = list(topics) if a.topic == "all" else [n.strip() for n in a.topic.split(",") if n.strip()]
    unknown = [n for n in names if n not in topics]
    if unknown:
        print(f"unknown topic: {', '.join(unknown)} (known: {', '.join(topics)})", file=sys.stderr)
        return 2
    store, ledger = Store(a.data_dir), _ledger(a.data_dir)
    client = MonidClient(ledger, budget=a.budget)
    if not client.fake:
        try:
            added = client.sync_usage()
            print(f"synced {added} run(s) made elsewhere today into the call ledger")
        except MonidError as e:
            print(f"could not sync usage from Monid: {e}", file=sys.stderr)
    hour, day = ledger.used(datetime.now(timezone.utc))
    print(f"before: {hour}/{ledger.hourly} calls in the last hour, {day}/{ledger.daily} today (UTC)")
    report = collect(store, client, [topics[n] for n in names], max_rounds=a.max_rounds,
                     log=lambda m: print(f"  {m}", file=sys.stderr))
    print(f"{'topic':<18}{'searches':>9}{'new':>6}{'seen':>6}{'long':>6}{'baselines':>10}{'profiles':>9}{'404':>5}")
    for n in names:
        r = report["topics"][n]
        print(f"{n:<18}{r['searches']:>9}{r['videos_new']:>6}{r['videos_seen']:>6}{r['skipped_long']:>6}"
              f"{r['creators_baselined']:>10}{r['profiles']:>9}{r['not_found']:>5}")
    print(f"re-checks: {report['rechecks']}")
    print(f"calls used: {report['calls']} of {a.budget}" + (" (fake)" if client.fake else ""))
    if report["stopped"]:
        print(f"stopped early: {report['stopped']}")
    for e in report["errors"]:
        print(f"error: {e}", file=sys.stderr)
    return 0


def _status(a: argparse.Namespace) -> int:
    store, ledger = Store(a.data_dir), _ledger(a.data_dir)
    now = datetime.now(timezone.utc)
    st = store.status()
    print(f"corpus: {a.data_dir}")
    print(f"{'topic':<18}{'videos':>7}{'creators':>9}{'baselined':>10}{'snapshots':>10}{'day7_outcomes':>14}")
    for topic, s in st.items():
        n_out = sum(metrics.outcome(store, v["video_id"], at_day=metrics.SETTLED_DAYS) is not None for v in store.videos(topic=topic))
        print(f"{topic:<18}{s['videos']:>7}{s['creators']:>9}{s['creators_with_baseline']:>10}"
              f"{s['snapshots']:>10}{n_out:>14}")
    if not st:
        print("(empty)")
    aud = store.audience_status()
    if aud:
        print("audience segments (pasted by participants, kept apart from topics):")
        for seg, a_ in aud.items():
            print(f"  {seg:<16}{a_['items']:>6} items{a_['creators']:>6} creators")
    print(f"all videos incl. creator feeds: {len(store.videos())}")
    print(f"creators due a day-1/3/7 re-check: {len(store.due_rechecks(now))}")
    hour, day = ledger.used(now)
    print(f"Monid calls: {hour} in the last hour (cap {ledger.hourly}), {day} today UTC (cap {ledger.daily})")
    return 0


def _forget(a: argparse.Namespace) -> int:
    n = Store(a.data_dir).forget(a.handle)
    print(f"removed {n} video(s); this creator will not be collected again")
    return 0


def _import(a: argparse.Namespace) -> int:
    r = import_csv(Store(a.data_dir), a.csv, batch=a.batch, now=datetime.now(timezone.utc), segment=a.segment)
    print(f"imported {r['imported']}, duplicates {r['duplicates']}, skipped {r['skipped']} "
          "(participant ids and other columns are not stored)")
    return 0


def _export(a: argparse.Namespace) -> int:
    paths = write_release(Store(a.data_dir), a.out)
    print("wrote " + ", ".join(map(str, paths)) + " (video ids only: no handles, URLs or captions)")
    return 0


def _embed(a: argparse.Namespace) -> int:
    print(tiktok.embed_url(a.video_id))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.corpus", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="one collection pass within a Monid call budget")
    c.add_argument("--topic", default="all", help="'all' or comma-separated topic names from the config")
    c.add_argument("--budget", type=int, default=40, help="most Monid calls this pass may make")
    c.add_argument("--max-rounds", type=int, default=None, help="most search rounds this pass")
    c.add_argument("--config", type=Path, default=CONFIG)
    s = sub.add_parser("status", help="counts per topic and Monid usage")
    f = sub.add_parser("forget", help="delete a creator's data and block re-collection")
    f.add_argument("handle")
    i = sub.add_parser("import-audience", help="import links participants pasted from their own feeds (CSV)")
    i.add_argument("csv", type=Path)
    i.add_argument("--segment", default=None, help="audience segment, if the CSV has no 'segment' column")
    i.add_argument("--batch", required=True, help="a label for this import, e.g. seed-1")
    e = sub.add_parser("export", help="write the ids-only public release tables")
    e.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("embed", help="print the official TikTok embed player URL for a video id")
    m.add_argument("video_id")
    for p in (c, s, f, i, e):
        p.add_argument("--data-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    if hasattr(a, "data_dir"):
        a.data_dir = a.data_dir or default_data_dir()
    return {"collect": _collect, "status": _status, "forget": _forget, "import-audience": _import,
            "export": _export, "embed": _embed}[a.cmd](a)
