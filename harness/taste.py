"""Taste maths: familiarity, novelty, returning novelty. numpy only, no LLM anywhere in here.

Each score is a distance in embedding space between a candidate and a reference set the
audience has actually seen. Sources for each method are in docs/research.md (Blocks 1-3).
"""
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
    """Mean cosine similarity of x to its k nearest items in N (the audience's current feed).

    Familiarity is measured against what the audience sees now, not in the abstract:
    exposure works relative to the competing stimuli around it (Mrkva & Van Boven,
    https://par.nsf.gov/servlets/purl/10198302), and liking follows an inverted U with
    exposure (Montoya et al. 2017, Psychological Bulletin meta-analysis of 268 curves).
    """
    return _topk(x, N, k)


def novelty(x: np.ndarray, N: np.ndarray) -> float:
    """1 - cos(x, normalised centroid of N). Zero-norm centroid -> 1.0.

    Distance from the typical item. The centroid is the prototype, as in typicality work on
    deep features (https://arxiv.org/html/2405.16128v1); Minegishi & Shimojo (2026,
    https://library.imaging.org/jpi/articles/9/0/000401) used 1 - cosine to a mean
    "standard vector" and found an inverted U with liking (R^2 0.55-0.61). Askin & Mauskapf
    (2017) found the same "optimal differentiation" for Billboard hits against the previous
    year's charts.
    """
    m = _unit_rows(N).mean(axis=0) if len(N) else np.zeros_like(np.asarray(x, float))
    if np.linalg.norm(m) <= _EPS:
        return 1.0
    return float(1.0 - _unit(x) @ _unit(m))


def returning(x: np.ndarray, F: np.ndarray, N: np.ndarray, k: int = config.K) -> float:
    """topk similarity to the formative set minus topk similarity to the now set.

    High when x resembles what the audience grew up on but not what they see today.
    The formative set rests on the reminiscence bump around age 14 (https://dro.dur.ac.uk/32107;
    Krumhansl & Zupnick 2013); the "familiar again" cycle on Martindale's theory of aesthetic
    evolution. The combination is this project's proposal and is untested (research.md, Block 3).
    """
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
