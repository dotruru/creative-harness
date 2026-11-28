"""Data contracts from docs/design.md. Field names are fixed: add fields, never rename."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class ICP:
    age_range: str
    region: str
    platforms: list[str]
    interests: list[str]
    confirmed_by: str


@dataclass
class Brief:
    brief: str
    goal: str
    icp: ICP
    examples: list[str]
    constraints: dict[str, Any]


@dataclass
class Audience:
    creators: list
    sounds: list
    formats: list
    accent: str
    eras: dict[str, list[int]]
    refs: dict[str, str]


@dataclass
class Option:
    id: str
    value: str
    reason: str
    by: str
    scores: dict[str, float] = field(default_factory=dict)
    status: str = ""  # "kept" | "cut" | "revised"; "" while undecided
    status_reason: str = ""

    def __post_init__(self):
        if not str(self.reason).strip():
            raise ValueError(f"option {self.id!r} has an empty reason")
        if self.status in ("kept", "cut") and not str(self.status_reason).strip():
            raise ValueError(f"option {self.id!r} is {self.status} without a status_reason")


@dataclass
class Node:
    id: str
    parent: str | None
    question: str
    options: list[Option]
    chosen: str | None

    def __post_init__(self):
        self.options = [o if isinstance(o, Option) else Option(**o) for o in self.options]
        if not 3 <= len(self.options) <= 5:
            raise ValueError(f"node {self.id!r} has {len(self.options)} options; needs 3-5")


@dataclass
class TraceEvent:
    t: str
    stage: int
    node: str
    action: str
    model: str
    input: str
    output: str
    cost_usd: float
    note: str


def _plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (list, tuple)):
        return [_plain(o) for o in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(obj), indent=2, default=str))


def _read(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def brief_from_dict(d: dict) -> Brief:
    d = dict(d)
    d["icp"] = ICP(**d["icp"])
    return Brief(**d)


def load_brief(path: Path) -> Brief:
    return brief_from_dict(_read(path))


def load_audience(path: Path) -> Audience:
    return Audience(**_read(path))


def load_tree(path: Path) -> list[Node]:
    return [Node(**n) for n in _read(path)]
