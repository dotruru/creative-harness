"""Taste maths: familiarity, novelty, returning novelty. numpy only, no LLM anywhere in here."""
from __future__ import annotations

import numpy as np

from harness import config

_EPS = 1e-12


def _unit_rows(A: np.ndarray) -> np.ndarray:
    A = np.atleast_2d(np.asarray(A, dtype=float))
    n = np.linalg.norm(A, axis=1, keepdims=True)
    return np.divide(A, n, out=np.zeros_like(A), where=n > _EPS)


def _unit(x: np.ndarray) -> np.ndarray:
    return _unit_rows(x)[0]


def _topk(x: np.ndarray, S: np.ndarray, k: int) -> float:
    S = _unit_rows(S)
    if len(S) == 0:
        return 0.0
    sims = S @ _unit(x)
    kk = max(1, min(k, len(sims)))
    return float(np.mean(np.sort(sims)[-kk:]))


def familiarity(x: np.ndarray, N: np.ndarray, k: int = config.K) -> float:
    """Mean cosine similarity of x to its k nearest items in N."""
    return _topk(x, N, k)


def novelty(x: np.ndarray, N: np.ndarray) -> float:
    """1 - cos(x, normalised centroid of N). Zero-norm centroid -> 1.0."""
    m = _unit_rows(N).mean(axis=0) if len(N) else np.zeros_like(np.asarray(x, float))
    if np.linalg.norm(m) <= _EPS:
        return 1.0
    return float(1.0 - _unit(x) @ _unit(m))


def returning(x: np.ndarray, F: np.ndarray, N: np.ndarray, k: int = config.K) -> float:
    """topk similarity to the formative set minus topk similarity to the now set."""
    return _topk(x, F, k) - _topk(x, N, k)


def score_candidate(x_by_kind: dict[str, np.ndarray], refs: dict[str, dict[str, np.ndarray]]) -> dict:
    """refs[kind] = {"now": N, "formative": F}. Scores every kind present in both inputs."""
    out = {}
    for kind, x in x_by_kind.items():
        if kind not in refs:
            continue
        N, F = refs[kind]["now"], refs[kind]["formative"]
        out[kind] = {"familiarity": familiarity(x, N), "novelty": novelty(x, N), "returning": returning(x, F, N)}
    return out
