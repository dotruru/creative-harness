"""Taste maths: familiarity, novelty, returning novelty, and the band ("sweet spot"). numpy only,
no LLM anywhere in here.

Each score is a distance in embedding space between a candidate and a reference set the
audience has actually seen. Sources for each method are in docs/research.md (Blocks 1-3).

The band: several studies in research.md find an inverted U, each varying something different.
Montoya et al. 2017 (meta-analysis of 268 curves): liking against repeated exposure, not novelty.
Berlyne's Wundt curve: pleasure against arousal potential (novelty, complexity, uncertainty);
the Frontiers 2016 study (https://frontiersin.org/articles/10.3389/fnhum.2016.00536/full) found it
for complexity against beauty after controlling for familiarity. Chmiel & Schubert's review of 57
music-preference studies: only two fully incompatible with an inverted U. Askin & Mauskapf 2017:
chart success against typicality relative to the previous year's charts. Minegishi & Shimojo 2026:
liking against 1 - cosine to a mean image vector (R^2 0.55-0.61). None of them gives a peak that
can be reused (research.md, "Questions to settle", 3). So the band is set from the audience's own
data: from the 75th percentile of held-out feed novelty to the 25th percentile of off-topic
novelty. Applying these curves to embedding novelty, the percentiles and the linear fall-off are
this project's proposal and are untested against human preference.

Since December 2026 the fixed band is the rival claim, not the hypothesis (docs/framework.md):
the claim under test is that the best novelty moves with how much the viewer has seen nearby.
calibrate_band and band_fit stay so the rival can be scored. returning() is parked.
"""
from __future__ import annotations

from typing import NamedTuple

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


def prefix_scores(X: np.ndarray, H: np.ndarray, n_before: np.ndarray, k: int = config.K,
                  exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """novelty(X[i], H[:n_before[i]]) and familiarity(X[i], H[:n_before[i]], k) for every row of
    X, computed together. H is one viewer's history, oldest first, so each item is scored
    against a prefix of it. `exclude[i]` is the index of one history item to leave out for item
    i (-1 or beyond the prefix: none).

    The same two formulas as `novelty` and `familiarity`, arranged so the history is normalised
    once and compared with all items in one product: the cosine to the centroid of unit rows is
    the sum of the cosines divided by the length of their summed vector. Results agree with the
    one-item functions to rounding (tests/test_taste.py).
    """
    U = _unit_rows(H) if len(H) else np.zeros((0, np.atleast_2d(X).shape[1]))
    Xu = _unit_rows(X)
    n_before = np.asarray(n_before, dtype=np.int64)
    m = len(Xu)
    ex = np.full(m, -1, dtype=np.int64) if exclude is None else np.asarray(exclude, dtype=np.int64)
    sims = U @ Xu.T                                        # history x items
    nov, fam = np.ones(m), np.zeros(m)
    total, done = np.zeros(U.shape[1]), 0
    for i in np.argsort(n_before, kind="stable"):
        n = int(n_before[i])
        if n > done:
            total = total + U[done:n].sum(axis=0)
            done = n
        col, centre = sims[:n, i], total
        if 0 <= ex[i] < n:
            col = np.delete(col, ex[i])
            centre = total - U[ex[i]]
        if len(col) == 0:
            continue                                       # empty history: novelty 1, familiarity 0
        kk = max(1, min(k, len(col)))
        fam[i] = float(np.mean(np.partition(col, len(col) - kk)[len(col) - kk:]))
        # the centroid is centre / len(col); its length decides, as in novelty()
        length = float(np.linalg.norm(centre))
        if length / len(col) > _EPS:
            nov[i] = float(1.0 - col.sum() / length)
    return nov, fam


def returning(x: np.ndarray, F: np.ndarray, N: np.ndarray, k: int = config.K) -> float:
    """topk similarity to the formative set minus topk similarity to the now set.

    High when x resembles what the audience grew up on but not what they see today.
    The formative set rests on the reminiscence bump around age 14 (https://dro.dur.ac.uk/32107;
    Krumhansl & Zupnick 2013); the "familiar again" cycle on Martindale's theory of aesthetic
    evolution. The combination is this project's proposal and is untested (research.md, Block 3).
    """
    return _topk(x, F, k) - _topk(x, N, k)


def cosine_to_each(x: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Cosine of x to every row of S, in S's order. An empty S gives an empty array."""
    S = np.asarray(S, dtype=float)
    if S.size == 0:
        return np.zeros(0)
    return _unit_rows(S) @ _unit(x)


def recent_similarity(x: np.ndarray, S: np.ndarray, k: int = config.RECENT_K) -> float:
    """Mean cosine of x to the last k rows of S. S holds the videos the viewer saw earlier in
    the same session, oldest first. NaN when S is empty: the first video of a session has no
    recent similarity.

    This is `r` in docs/framework.md (H5, "repeats wear out"). With k=1 it is similarity to the
    previous video, the version the human study registers. k=5 is this project's choice.
    """
    sims = cosine_to_each(x, S)
    if len(sims) == 0:
        return float("nan")
    return float(np.mean(sims[-max(1, k):]))


def recent_share(x: np.ndarray, R: np.ndarray, threshold: float) -> float:
    """Share of the rows of R whose cosine to x is at least `threshold`. NaN when R is empty.

    The stand-in for nearby exposure that Gate 1 of docs/framework.md names: R is the 10 most
    recent history videos and the threshold is a fixed distance. The framework attributes this
    version to Li & Tuzhilin 2026 (https://arxiv.org/abs/2611.14938); the threshold rule is
    this project's own and is set without looking at any outcome.
    """
    return share_within(cosine_to_each(x, R), threshold)


def share_within(sims: np.ndarray, threshold: float) -> float:
    """Share of the cosines in `sims` that are at least `threshold`. Missing values are left
    out; NaN when nothing is left. `recent_share` on cosines that were already computed."""
    sims = np.asarray(sims, dtype=float)
    sims = sims[np.isfinite(sims)]
    if len(sims) == 0:
        return float("nan")
    return float(np.mean(sims >= threshold))


def score_candidate(x_by_kind: dict[str, np.ndarray], refs: dict[str, dict[str, np.ndarray]]) -> dict:
    """refs[kind] = {"now": N, "formative": F}. Scores every kind present in both inputs."""
    out = {}
    for kind, x in x_by_kind.items():
        if kind not in refs:
            continue
        N, F = refs[kind]["now"], refs[kind]["formative"]
        out[kind] = {"familiarity": familiarity(x, N), "novelty": novelty(x, N), "returning": returning(x, F, N)}
    return out


def holdout_split(N: np.ndarray, holdout: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Seeded shuffle of N into (train, heldout); train has round(len(N) * (1 - holdout)) rows.
    With two or more rows, both parts keep at least one."""
    N = np.atleast_2d(np.asarray(N, dtype=float))
    n = len(N)
    n_train = int(round(n * (1 - holdout)))
    if n >= 2:
        n_train = min(max(n_train, 1), n - 1)
    idx = np.random.default_rng(seed).permutation(n)
    return N[idx[:n_train]], N[idx[n_train:]]


class Band(NamedTuple):
    low: float
    high: float
    N_train: np.ndarray
    collapsed: bool  # True when low >= high and the edges were reset to midpoint -/+ 0.01


def check_calibration_sets(N: np.ndarray, far: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2-D float arrays, or ValueError naming the counts: N needs 2+ rows (one to hold out),
    far needs 1+."""
    N, far = np.atleast_2d(np.asarray(N, dtype=float)), np.atleast_2d(np.asarray(far, dtype=float))
    n_N, n_far = (len(N) if N.size else 0), (len(far) if far.size else 0)
    if n_N < 2 or n_far < 1:
        raise ValueError(f"band calibration needs at least 2 feed items and 1 off-topic item; "
                         f"got {n_N} feed and {n_far} off-topic")
    return N, far


def calibrate_band(N: np.ndarray, far: np.ndarray, holdout: float = 0.2, seed: int = 0) -> Band:
    """Band(low, high, N_train, collapsed). low = 75th pct of held-out novelty vs N_train
    ("typical"), high = 25th pct of off-topic novelty vs N_train ("far"). The centroid comes from
    N_train only. If low >= high the edges are set to their midpoint -/+ 0.01 and collapsed=True,
    so the caller can log it: a collapsed band scores almost everything 0.

    Percentiles from held-out data, not a fixed number, because the research gives no reusable
    peak (research.md, Questions to settle 3). This rule is this project's proposal.
    """
    N, far = check_calibration_sets(N, far)
    N_train, held = holdout_split(N, holdout, seed)
    typical = [novelty(x, N_train) for x in held]
    far_nov = [novelty(x, N_train) for x in far]
    low = float(np.percentile(typical, config.BAND_TYPICAL_PCT))
    high = float(np.percentile(far_nov, config.BAND_FAR_PCT))
    collapsed = low >= high
    if collapsed:
        mid = (low + high) / 2
        low, high = mid - 0.01, mid + 0.01
    return Band(low, high, N_train, collapsed)


def band_fit(nov: float, low: float, high: float) -> float:
    """1 inside [low, high]; outside, falls linearly to 0 at one band width from the nearer edge.

    A plateau rather than a single peak, since the inverted U recurs but its peak is not known for
    any one audience. The shape is this project's proposal. For the fall-off the width
    is max(high - low, 0.02): a band narrower than 0.02 falls to 0 within 0.02 of its edge. 0.02 is
    also the width calibrate_band gives a collapsed band. ValueError if low > high or nov is not
    finite.
    """
    if not np.isfinite(nov):
        raise ValueError(f"novelty must be finite, got {nov}")
    if low > high:
        raise ValueError(f"band low edge {low} is above high edge {high}")
    if low <= nov <= high:
        return 1.0
    width = max(high - low, 0.02)
    dist = low - nov if nov < low else nov - high
    return float(max(0.0, 1.0 - dist / width))
