"""Append-only trace of every step, with running cost and a hard budget cap."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from harness.contracts import TraceEvent

_EPS = 1e-9


class BudgetExceeded(Exception):
    pass


class Trace:
    def __init__(self, path: Path, budget_usd: float):
        self.path = Path(path)
        self.budget_usd = float(budget_usd)
        self._events: list[dict] = json.loads(self.path.read_text()) if self.path.exists() else []

    def spent(self) -> float:
        return sum(e["cost_usd"] for e in self._events)

    def can_spend(self, cost_usd: float) -> bool:
        return self.spent() + cost_usd <= self.budget_usd + _EPS

    def log(self, stage: int, node: str, action: str, model: str, input: str, output: str,
            cost_usd: float, note: str) -> None:
        if not self.can_spend(cost_usd):
            raise BudgetExceeded(
                f"{action} at {node} costs ${cost_usd:.4f}; spent ${self.spent():.4f} of ${self.budget_usd:.2f}")
        ev = TraceEvent(t=datetime.now(timezone.utc).isoformat(), stage=stage, node=node, action=action,
                        model=model, input=str(input), output=str(output), cost_usd=float(cost_usd), note=note)
        self._events.append(asdict(ev))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._events, indent=2))

    def events(self) -> list[dict]:
        return list(self._events)
