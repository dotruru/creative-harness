"""Statistics for the KuaiRand test: regression fits with viewer-clustered errors, held-out
prediction split by viewer, the bootstrap over viewers and the two-lines test. numpy only.

The two-lines test follows Simonsohn (2018), "Two lines: a valid alternative to the invalid
testing of U-shaped relationships with quadratic regressions"
(https://journals.sagepub.com/doi/full/10.1177/2515245918805755), read from the excerpts of the
paper that describe the interrupted regression and the five "Robin Hood" steps, and from the
author's R code (twolines.R). Differences from that code, all this project's choices:
- the smoother in step 1 is an unpenalised natural cubic spline with 5 knots, not mgcv's
  penalised spline with k = 10;
- standard errors are clustered by viewer instead of heteroskedasticity-robust;
- one interrupted regression is fitted with the break point in the upper line, where the R
  code fits two that differ only in which line gets a value exactly at the break.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.stats import norm, rankdata

_RIDGE = 1e-9


class Fit(NamedTuple):
    beta: np.ndarray
    cov: np.ndarray | None

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))


def predict(X: np.ndarray, beta: np.ndarray, family: str = "logit") -> np.ndarray:
    eta = X @ beta
    return _sigmoid(eta) if family == "logit" else eta


def _cluster_sums(U: np.ndarray, groups: np.ndarray) -> np.ndarray:
    if len(groups) > 1 and np.all(groups[1:] >= groups[:-1]):
        order, g = None, groups
    else:
        order = np.argsort(groups, kind="stable")
        g = groups[order]
        U = U[order]
    starts = np.flatnonzero(np.concatenate([[True], g[1:] != g[:-1]]))
    return np.add.reduceat(U, starts, axis=0)


def fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, family: str = "logit",
        start: np.ndarray | None = None, max_iter: int = 60, tol: float = 1e-9) -> Fit:
    """Maximum-likelihood fit. `X` carries its own intercept column. With `groups`, the
    covariance is the cluster sandwich times G / (G - 1); without, no covariance is computed."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p_dim = X.shape[1]
    eye = _RIDGE * np.eye(p_dim)
    if family == "gaussian":
        bread = np.linalg.inv(X.T @ X + eye)
        beta = bread @ (X.T @ y)
        resid = y - X @ beta
    else:
        beta = np.zeros(p_dim) if start is None else np.array(start, dtype=float)
        for _ in range(max_iter):
            p = _sigmoid(X @ beta)
            w = np.maximum(p * (1 - p), 1e-10)
            step = np.linalg.solve((X * w[:, None]).T @ X + eye, X.T @ (y - p))
            beta = beta + step
            if np.max(np.abs(step)) < tol:
                break
        p = _sigmoid(X @ beta)
        w = np.maximum(p * (1 - p), 1e-10)
        bread = np.linalg.inv((X * w[:, None]).T @ X + eye)
        resid = y - p
    if groups is None:
        return Fit(beta, None)
    S = _cluster_sums(X * resid[:, None], np.asarray(groups))
    G = len(S)
    cov = bread @ (S.T @ S) @ bread * (G / max(G - 1, 1))
    return Fit(beta, cov)


def auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def row_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    return float(row_log_loss(y, p).mean())


def viewer_folds(groups: np.ndarray, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number per row. A viewer's rows all share one fold: splits are by viewer, never by
    row (CLAUDE.md)."""
    viewers = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(viewers))
    fold_of = np.empty(len(viewers), dtype=np.int64)
    fold_of[order] = np.arange(len(viewers)) % k
    return fold_of[np.searchsorted(viewers, groups)]


def cv_predict(X: np.ndarray, y: np.ndarray, folds: np.ndarray, family: str = "logit") -> np.ndarray:
    """Held-out prediction for every row from a model fitted on the other folds."""
    out = np.empty(len(y), dtype=float)
    for k in np.unique(folds):
        test = folds == k
        out[test] = predict(X[test], fit(X[~test], y[~test], family=family).beta, family)
    return out


class ViewerBootstrap:
    """Resamples viewers with replacement and returns their rows."""

    def __init__(self, groups: np.ndarray, seed: int = 0):
        groups = np.asarray(groups)
        order = np.argsort(groups, kind="stable")
        g = groups[order]
        starts = np.flatnonzero(np.concatenate([[True], g[1:] != g[:-1]]))
        self._rows = np.split(order, starts[1:])
        self.n_viewers = len(self._rows)
        self._rng = np.random.default_rng(seed)

    def draw(self, n_viewers: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(row indices, cluster number per row). A viewer drawn twice forms two clusters."""
        pick = self._rng.integers(0, self.n_viewers, size=n_viewers or self.n_viewers)
        rows = [self._rows[i] for i in pick]
        sizes = np.fromiter((len(r) for r in rows), dtype=np.int64, count=len(rows))
        return np.concatenate(rows), np.repeat(np.arange(len(rows)), sizes)


def interval(samples, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


def ncs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline basis without the constant: x, then K - 2 curved terms that are
    linear beyond the outer knots (Hastie, Tibshirani & Friedman, Elements of Statistical
    Learning, eq. 5.4)."""
    x = np.asarray(x, dtype=float)
    k = np.asarray(knots, dtype=float)
    cube = lambda t: np.maximum(t, 0.0) ** 3
    d = lambda j: (cube(x - k[j]) - cube(x - k[-1])) / (k[-1] - k[j])
    return np.column_stack([x] + [d(j) - d(len(k) - 2) for j in range(len(k) - 2)])


def _design(parts: list[np.ndarray], n: int) -> np.ndarray:
    return np.column_stack([np.ones(n)] + [p for p in parts if p is not None and p.size])


def interrupted(x, y, Z, c: float, groups, family: str = "logit", start=None) -> dict:
    """Two lines in one regression: y ~ xlow + xhigh + high + Z, with xlow = x - c below the
    break, xhigh = x - c from the break up, and a step `high` so the lines need not meet."""
    x = np.asarray(x, float)
    hi = x >= c
    X = _design([np.where(hi, 0.0, x - c), np.where(hi, x - c, 0.0), hi.astype(float), Z], len(x))
    f = fit(X, y, groups, family, start=start)
    z = f.beta[1:3] / f.se[1:3]
    pval = 2 * norm.sf(np.abs(z))
    return {"c": float(c), "b_low": float(f.beta[1]), "b_high": float(f.beta[2]),
            "se_low": float(f.se[1]), "se_high": float(f.se[2]), "z_low": float(z[0]), "z_high": float(z[1]),
            "p_low": float(pval[0]), "p_high": float(pval[1]), "n_low": int((~hi).sum()), "n_high": int(hi.sum()),
            "beta": f.beta}


SPLINE_KNOT_QUANTILES = (0.05, 0.275, 0.5, 0.725, 0.95)


def two_lines(x, y, Z, groups, family: str = "logit", alpha: float = 0.05) -> dict:
    """The two-lines test with the Robin Hood break point.

    1. Fit a smooth curve of y on x (with the covariates Z).
    2. Decide whether to look for a peak or a valley from a quadratic fit's slope at the lowest
       x, as the R code does, and take the most extreme fitted value inside the middle 80% of x.
    3. The flat set is every x there whose fitted value is within one standard error of it.
    4. Fit two lines broken at the median of the flat set; note |z| of each slope.
    5. Move the break to the z_high / (z_low + z_high) quantile of the flat set and fit again.

    Returns the break `c`, both slopes with clustered p-values, and `shape`: "peak" (up then
    down, both significant), "valley" (down then up, both significant), or the sign pattern of
    whatever is significant ("falls", "rises", "none").
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    Z = None if Z is None else np.asarray(Z, float).reshape(n, -1)
    knots = np.unique(np.quantile(x, SPLINE_KNOT_QUANTILES))
    B = ncs_basis(x, knots) if len(knots) >= 3 else x[:, None]
    smooth = fit(_design([B, Z], n), y, groups, family)
    kb = B.shape[1]
    quad = fit(_design([x, x * x, Z], n), y, None, family)
    looks_for = "peak" if quad.beta[1] + 2 * quad.beta[2] * x.min() > 0 else "valley"
    x10, x90 = np.quantile(x, [0.1, 0.9])
    mid = (x > x10) & (x < x90)
    Bm = B[mid]
    yhat = Bm @ smooth.beta[1:1 + kb]
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Bm, smooth.cov[1:1 + kb, 1:1 + kb], Bm), 0.0))
    if looks_for == "peak":
        most = yhat.max()
        flat = yhat + se > most
    else:
        most = yhat.min()
        flat = yhat - se < most
    xflat = x[mid][flat]
    first = interrupted(x, y, Z, float(np.median(xflat)), groups, family)
    z1, z2 = abs(first["z_low"]), abs(first["z_high"])
    q = z2 / (z1 + z2) if (z1 + z2) > 0 else 0.5
    out = interrupted(x, y, Z, float(np.quantile(xflat, q)), groups, family, start=first["beta"])
    out.pop("beta")
    up_low, down_low = out["b_low"] > 0 and out["p_low"] < alpha, out["b_low"] < 0 and out["p_low"] < alpha
    up_high, down_high = out["b_high"] > 0 and out["p_high"] < alpha, out["b_high"] < 0 and out["p_high"] < alpha
    if up_low and down_high:
        shape = "peak"
    elif down_low and up_high:
        shape = "valley"
    elif (down_low or down_high) and not (up_low or up_high):
        shape = "falls"
    elif (up_low or up_high) and not (down_low or down_high):
        shape = "rises"
    else:
        shape = "none"
    out.update(shape=shape, looked_for=looks_for, x_most=float(x[mid][int(np.argmax(yhat) if looks_for == "peak" else np.argmin(yhat))]),
               flat_lo=float(xflat.min()), flat_hi=float(xflat.max()), x10=float(x10), x90=float(x90), n=int(n))
    return out
