"""Command line for the attention corpus.

    python -m harness.corpus collect --icp all --budget 40
    python -m harness.corpus status
    python -m harness.corpus forget <handle>

Data goes to corpus/data/ (gitignored), or corpus/data/fake/ when HARNESS_FAKE=1.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from harness import config
from harness.corpus import metrics
from harness.corpus.collect import collect, load_icps
from harness.corpus.monid import CallLedger, MonidClient, MonidError
from harness.corpus.store import Store

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "corpus" / "icps.yaml"


def default_data_dir() -> Path:
    base = ROOT / "corpus" / "data"
    return base / "fake" if config.FAKE else base


def _ledger(data_dir: Path) -> CallLedger:
    return CallLedger(data_dir / "monid_calls.jsonl")


def _collect(a: argparse.Namespace) -> int:
    icps = load_icps(a.config)
    names = list(icps) if a.icp == "all" else [n.strip() for n in a.icp.split(",") if n.strip()]
    unknown = [n for n in names if n not in icps]
    if unknown:
        print(f"unknown ICP: {', '.join(unknown)} (known: {', '.join(icps)})", file=sys.stderr)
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
    report = collect(store, client, [icps[n] for n in names], max_queries=a.max_queries,
                     log=lambda m: print(f"  {m}", file=sys.stderr))
    print(f"{'icp':<18}{'searches':>9}{'new':>6}{'seen':>6}{'long':>6}{'baselines':>10}{'profiles':>9}{'404':>5}")
    for n in names:
        r = report["icps"][n]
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
    print(f"{'icp':<18}{'videos':>7}{'creators':>9}{'baselined':>10}{'snapshots':>10}{'day7_outcomes':>14}")
    for icp, s in st.items():
        n_out = sum(metrics.outcome(store, v["video_id"], at_day=metrics.SETTLED_DAYS) is not None for v in store.videos(icp=icp))
        print(f"{icp:<18}{s['videos']:>7}{s['creators']:>9}{s['creators_with_baseline']:>10}"
              f"{s['snapshots']:>10}{n_out:>14}")
    if not st:
        print("(empty)")
    print(f"all videos incl. creator feeds: {len(store.videos())}")
    print(f"creators due a day-1/3/7 re-check: {len(store.due_rechecks(now))}")
    hour, day = ledger.used(now)
    print(f"Monid calls: {hour} in the last hour (cap {ledger.hourly}), {day} today UTC (cap {ledger.daily})")
    return 0


def _forget(a: argparse.Namespace) -> int:
    n = Store(a.data_dir).forget(a.handle)
    print(f"removed {n} video(s); this creator will not be collected again")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.corpus", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="one collection pass within a Monid call budget")
    c.add_argument("--icp", default="all", help="'all' or comma-separated ICP names from the config")
    c.add_argument("--budget", type=int, default=40, help="most Monid calls this pass may make")
    c.add_argument("--max-queries", type=int, default=None, help="most searches per ICP this pass")
    c.add_argument("--config", type=Path, default=CONFIG)
    s = sub.add_parser("status", help="counts per ICP and Monid usage")
    f = sub.add_parser("forget", help="delete a creator's data and block re-collection")
    f.add_argument("handle")
    for p in (c, s, f):
        p.add_argument("--data-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    a.data_dir = a.data_dir or default_data_dir()
    return {"collect": _collect, "status": _status, "forget": _forget}[a.cmd](a)
