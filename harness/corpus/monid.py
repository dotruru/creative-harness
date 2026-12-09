"""A small client for Monid's free endpoints (monid.ai): run, inspect, and usage sync.

Rules it enforces, from attention-study/DATA-ACCESS.md section 3:

- Only the free `sft` provider, and every run sends `maxCost: 0`, so a run can never be billed.
- The free tier allows 50 calls an hour and 200 a day for the social tools (TikTok, Instagram,
  YouTube, X, Reddit, LinkedIn), reset at 00:00 UTC. A local ledger counts every call; `check`
  refuses a call that would pass either cap, and each client also has a per-run call budget.
  `sync_usage` merges the server's own run list (free to read) into the ledger, so calls made
  outside this tool count too.
- Check `output`, not `status`. A provider failure can come back as status COMPLETED with
  output null (a 500 underneath); a provider 404 ("nothing found") also comes back COMPLETED,
  with providerResponse.httpStatus 404. The first is retried, the second is not.
- Runs can take minutes (search p50 was 255 s on 2026-12-09). If the request times out, the run
  is found again through GET /v1/runs and polled, which costs no extra call.

The key is read at call time from MONID_API_KEY or the macOS Keychain (service "monid",
account "api"). It is never written to the ledger, logs or error messages.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from harness import config

API = "https://api.monid.ai/v1"
PROVIDER = "sft"
HOURLY_LIMIT = 50
DAILY_LIMIT = 200
BACKOFF_S = (2, 8)
RUN_TIMEOUT_S = 330
POLL_S = 15
POLL_MAX = 40
_TERMINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED", "CANCELED", "TIMED_OUT"}


class MonidError(Exception):
    pass


class NotFound(MonidError):
    """The provider found nothing for this input (a private, deleted or unknown target). The call is spent."""


class CallLimit(MonidError):
    """The run budget, the hourly cap or the daily cap would be passed, or Monid answered 429."""


# ---------- key and transport (patched in tests) ----------

def _keychain() -> str | None:
    r = subprocess.run(["security", "find-generic-password", "-s", "monid", "-a", "api", "-w"],
                       capture_output=True, text=True)
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def api_key() -> str:
    key = os.environ.get("MONID_API_KEY") or _keychain()
    if not key:
        raise MonidError("no Monid key: set MONID_API_KEY or add Keychain item service 'monid', account 'api'")
    return key


def _http(method: str, url: str, key: str, payload: dict | None = None,
          timeout: float | None = None) -> tuple[int, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout or 60) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body or b"null")
        except ValueError:
            return e.code, {"error": body[:200].decode(errors="replace")}


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _utc(t: str | datetime) -> datetime:
    if isinstance(t, datetime):
        return t.astimezone(timezone.utc)
    return datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(timezone.utc)


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------- ledger: the rate limiter and daily budget ----------

class CallLedger:
    """Append-only JSONL of calls: time, endpoint, run id, source. Nothing else."""

    def __init__(self, path: Path, hourly: int = HOURLY_LIMIT, daily: int = DAILY_LIMIT):
        self.path = Path(path)
        self.hourly, self.daily = hourly, daily
        self._rows: list[dict] = []
        if self.path.exists():
            self._rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def _append(self, row: dict) -> None:
        self._rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def record(self, endpoint: str, run_id: str | None = None, t: datetime | None = None,
               source: str = "local") -> None:
        self._append({"t": _iso(t or datetime.now(timezone.utc)), "endpoint": endpoint,
                      "run_id": run_id, "source": source})

    def known_run_ids(self) -> set[str]:
        return {r["run_id"] for r in self._rows if r.get("run_id")}

    def used(self, now: datetime) -> tuple[int, int]:
        """(calls in the last hour, calls since 00:00 UTC today)."""
        now = _utc(now)
        day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
        ts = [_utc(r["t"]) for r in self._rows]
        return (sum(now - timedelta(hours=1) < t <= now for t in ts), sum(day0 <= t <= now for t in ts))

    def check(self, now: datetime) -> None:
        hour, day = self.used(now)
        if hour >= self.hourly:
            raise CallLimit(f"hourly cap: {hour} of {self.hourly} calls used in the last hour")
        if day >= self.daily:
            raise CallLimit(f"daily cap: {day} of {self.daily} calls used today (UTC)")


# ---------- client ----------

class MonidClient:
    def __init__(self, ledger: CallLedger, budget: int, key: str | None = None,
                 now: Callable[[], datetime] | None = None, fake: bool | None = None):
        self.ledger = ledger
        self.budget = int(budget)
        self.calls_made = 0
        self._key = key
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.fake = config.FAKE if fake is None else fake

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self.calls_made)

    def _k(self) -> str:
        if self._key is None:
            self._key = api_key()
        return self._key

    def _reserve(self, endpoint: str) -> None:
        if self.calls_made >= self.budget:
            raise CallLimit(f"run budget: {self.calls_made} of {self.budget} calls used")
        self.ledger.check(self._now())
        self.calls_made += 1

    def inspect(self, endpoint: str) -> dict:
        """Input schema and limits for an endpoint. Free, so it is not counted."""
        if self.fake:
            return json.loads((Path(__file__).parent / "fixtures" / "inspect_tiktok_search.json").read_text())
        code, resp = _http("POST", f"{API}/inspect", self._k(), {"provider": PROVIDER, "endpoint": endpoint})
        if code != 200:
            raise MonidError(f"inspect {endpoint}: HTTP {code}")
        return resp

    def run(self, endpoint: str, body: dict) -> dict:
        """Run a free endpoint and return its `output`. Retries twice (2 s, 8 s); each attempt is a call."""
        payload = {"provider": PROVIDER, "endpoint": endpoint, "input": {"body": body}, "maxCost": 0}
        last: Exception | None = None
        for attempt in range(len(BACKOFF_S) + 1):
            if attempt:
                _sleep(BACKOFF_S[attempt - 1])
            self._reserve(endpoint)
            started = self._now()
            try:
                if self.fake:
                    from harness.corpus.fake_monid import fake_run

                    code, resp = 200, fake_run(endpoint, body)
                else:
                    code, resp = _http("POST", f"{API}/run", self._k(), payload, RUN_TIMEOUT_S)
            except (TimeoutError, urllib.error.URLError, OSError) as e:
                resp = self._recover(endpoint, started)
                if resp is None:
                    self.ledger.record(endpoint, None, started)
                    last = MonidError(f"{endpoint}: request failed ({type(e).__name__}) and no run was found")
                    continue
                code = 200
            if code == 429:
                self.ledger.record(endpoint, None, started)
                raise CallLimit(f"{endpoint}: Monid answered 429 (rate limited)")
            if code in (400, 401, 403, 422):
                self.ledger.record(endpoint, None, started)
                raise MonidError(f"{endpoint}: HTTP {code} {str(resp)[:300]}")
            if code != 200 or not isinstance(resp, dict):
                self.ledger.record(endpoint, None, started)
                last = MonidError(f"{endpoint}: HTTP {code}")
                continue
            resp = self._settle(resp)
            self.ledger.record(endpoint, resp.get("runId"), started)
            if resp.get("output") is not None:  # check output, not status
                return resp["output"]
            http = (resp.get("providerResponse") or {}).get("httpStatus")
            if http == 404:
                raise NotFound(f"{endpoint}: nothing found for {json.dumps(body)[:200]}")
            last = MonidError(f"{endpoint}: run {resp.get('runId')} is {resp.get('status')} "
                              f"with no output (provider HTTP {http})")
        raise MonidError(f"failed after {len(BACKOFF_S) + 1} attempts: {last}")

    def _settle(self, resp: dict) -> dict:
        """Poll an unfinished run (free) until it has output or a final status."""
        for _ in range(POLL_MAX):
            if resp.get("output") is not None or str(resp.get("status")).upper() in _TERMINAL:
                return resp
            _sleep(POLL_S)
            code, got = _http("GET", f"{API}/runs/{resp['runId']}", self._k(), None, 60)
            if code == 200 and isinstance(got, dict):
                resp = got
        return resp

    def _recover(self, endpoint: str, started: datetime) -> dict | None:
        """After a client timeout, find the run this request started and fetch it. Free."""
        try:
            code, listing = _http("GET", f"{API}/runs?limit=20", self._k(), None, 60)
        except Exception:  # noqa: BLE001 - recovery is best effort
            return None
        if code != 200 or not isinstance(listing, dict):
            return None
        known = self.ledger.known_run_ids()
        for item in listing.get("items", []):
            if (item.get("endpoint") == endpoint and item.get("runId") not in known
                    and _utc(item["createdAt"]) >= started - timedelta(seconds=5)):
                code, run = _http("GET", f"{API}/runs/{item['runId']}", self._k(), None, 60)
                return run if code == 200 and isinstance(run, dict) else None
        return None

    def sync_usage(self) -> int:
        """Add today's server-side runs that the ledger doesn't know. Returns how many were added."""
        if self.fake:
            return 0
        now = self._now()
        day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
        known, added, cursor = self.ledger.known_run_ids(), 0, None
        for _ in range(20):
            url = f"{API}/runs?limit=100" + (f"&cursor={urllib.request.quote(cursor)}" if cursor else "")
            code, page = _http("GET", url, self._k(), None, 60)
            if code != 200 or not isinstance(page, dict):
                break
            items = page.get("items", [])
            for item in items:
                t = _utc(item["createdAt"])
                if t >= day0 and item.get("runId") not in known:
                    self.ledger.record(item.get("endpoint", ""), item.get("runId"), t, source="server")
                    known.add(item.get("runId"))
                    added += 1
            cursor = page.get("cursor")
            if not cursor or not items or min(_utc(i["createdAt"]) for i in items) < day0:
                break
        return added
