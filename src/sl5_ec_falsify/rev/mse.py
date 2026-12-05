"""Multiple-systems estimation across capture sources (FW1).

Each source (a method x model cell) is a list of detected oracle items. Items are the
"individuals"; an item's capture history is the set of lists that contain it. We fit Poisson
log-linear models to the 2^k - 1 observable history counts (Fienberg 1972), select pairwise
list interactions by AIC or BIC, and obtain a profile-likelihood interval for the number of
items seen by no list. Species identity comes from the oracle mapping, so this is a
development tool for studying estimators, not a deployable oracle-free procedure.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy.special import gammaln

from sl5_ec_falsify.estimators import chao2, ice_coverage

CHI2_95 = 3.841458820694124


def history_table(lists: list[set[str]]) -> tuple[np.ndarray, np.ndarray]:
    """Return (H, y): all 2^k - 1 non-empty capture histories and their item counts."""
    k = len(lists)
    hist = np.array([h for h in itertools.product((0, 1), repeat=k) if any(h)], dtype=float)
    index = {tuple(int(v) for v in h): i for i, h in enumerate(hist)}
    y = np.zeros(len(hist), dtype=float)
    for item in set().union(*lists) if lists else set():
        y[index[tuple(int(item in s) for s in lists)]] += 1
    return hist, y


def design(hist: np.ndarray, pairs: tuple[tuple[int, int], ...]) -> np.ndarray:
    cols = [np.ones(len(hist)), *hist.T]
    cols += [hist[:, a] * hist[:, b] for a, b in pairs]
    return np.column_stack(cols)


def fit_poisson(
    x: np.ndarray, y: np.ndarray, *, ridge: float = 1e-3, iters: int = 200
) -> tuple[np.ndarray, float]:
    """Poisson log-linear fit by IRLS with a small ridge on non-intercept terms.

    The ridge keeps estimates finite when a list contains every observed item (separation).
    Returns (beta, log-likelihood without the penalty).
    """
    p = x.shape[1]
    beta = np.zeros(p)
    beta[0] = np.log(max(y.mean(), 1e-3))
    pen = np.full(p, ridge)
    pen[0] = 0.0
    for _ in range(iters):
        eta = np.clip(x @ beta, -30, 30)
        mu = np.exp(eta)
        grad = x.T @ (y - mu) - pen * beta
        hess = (x * mu[:, None]).T @ x + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        # damped Newton step
        scale = min(1.0, 5.0 / max(1e-12, float(np.max(np.abs(step)))))
        beta = beta + scale * step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    mu = np.exp(np.clip(x @ beta, -30, 30))
    loglik = float(np.sum(y * np.log(mu) - mu - gammaln(y + 1.0)))
    return beta, loglik


def select_pairs(
    hist: np.ndarray, y: np.ndarray, criterion: str = "aic", max_terms: int | None = None
) -> tuple[tuple[tuple[int, int], ...], float]:
    """Forward selection of pairwise list interactions by AIC or BIC."""
    k = hist.shape[1]
    n = max(2.0, float(y.sum()))
    weight = 2.0 if criterion == "aic" else float(np.log(n))
    max_terms = k if max_terms is None else max_terms

    def score(pairs: tuple[tuple[int, int], ...]) -> float:
        x = design(hist, pairs)
        return -2.0 * fit_poisson(x, y)[1] + weight * x.shape[1]

    chosen: tuple[tuple[int, int], ...] = ()
    best = score(chosen)
    candidates = list(itertools.combinations(range(k), 2))
    while len(chosen) < max_terms:
        trials = [(score((*chosen, c)), c) for c in candidates if c not in chosen]
        if not trials:
            break
        s, c = min(trials)
        if s >= best - 1e-9:
            break
        best, chosen = s, (*chosen, c)
    return chosen, best


def profile_interval(
    hist: np.ndarray, y: np.ndarray, pairs: tuple[tuple[int, int], ...], *, cap_factor: float = 50.0
) -> dict[str, float]:
    """Point estimate and 95% profile-likelihood interval for the unseen count n0."""
    x_obs = design(hist, pairs)
    zero = np.zeros((1, hist.shape[1]))
    x_all = np.vstack([design(zero, pairs), x_obs])
    beta, _ = fit_poisson(x_obs, y)
    n0_hat = float(np.exp(np.clip(beta[0], -30, 30)))
    n_obs = float(y.sum())
    cap = max(10.0, cap_factor * n_obs)

    def prof(n0: float) -> float:
        return fit_poisson(x_all, np.concatenate([[n0], y]))[1]

    grid = np.unique(
        np.concatenate([np.linspace(0, min(cap, 4 * n_obs + 10), 60), np.geomspace(1e-2, cap, 60)])
    )
    vals = np.array([prof(float(g)) for g in grid])
    top = float(vals.max())
    ok = grid[2.0 * (top - vals) <= CHI2_95]
    lo, hi = float(ok.min()), float(ok.max())
    return {"n0": min(n0_hat, cap), "n0_low": lo, "n0_high": hi, "upper_at_cap": bool(hi >= cap)}


def loglinear_estimate(lists: list[set[str]], criterion: str = "aic") -> dict[str, Any]:
    hist, y = history_table(lists)
    n_obs = int(y.sum())
    if n_obs == 0 or len(lists) < 2:
        return {
            "estimate": float(n_obs),
            "low": float(n_obs),
            "high": float(n_obs),
            "pairs": [],
            "upper_at_cap": False,
        }
    pairs, _ = select_pairs(hist, y, criterion)
    prof = profile_interval(hist, y, pairs)
    return {
        "estimate": n_obs + prof["n0"],
        "low": n_obs + prof["n0_low"],
        "high": n_obs + prof["n0_high"],
        "pairs": [list(p) for p in pairs],
        "upper_at_cap": prof["upper_at_cap"],
    }


def list_incidence(lists: list[set[str]]) -> np.ndarray:
    items = sorted(set().union(*lists)) if lists else []
    return np.array([[int(i in s) for i in items] for s in lists], dtype=int).reshape(
        len(lists), len(items)
    )


def estimators_for_lists(lists: list[set[str]]) -> dict[str, dict[str, Any]]:
    """All list-level estimators: log-linear (AIC, BIC), Chao2 and ICE with lists as occasions."""
    inc = list_incidence(lists)
    out: dict[str, dict[str, Any]] = {
        "loglinear_aic": loglinear_estimate(lists, "aic"),
        "loglinear_bic": loglinear_estimate(lists, "bic"),
    }
    c2 = chao2(inc)
    out["chao2_lists"] = {"estimate": c2.estimate, "low": c2.ci_low, "high": c2.ci_high}
    ice = ice_coverage(inc)
    out["ice_lists"] = {"estimate": ice.estimate, "low": ice.ci_low, "high": ice.ci_high}
    return out


def evaluate(est: dict[str, Any], s_true: int) -> dict[str, float]:
    return {
        "covers": float(est["low"] <= s_true <= est["high"]),
        "upper_reaches": float(est["high"] >= s_true),
        "rel_bias": (est["estimate"] - s_true) / s_true,
        "rel_width": (est["high"] - est["low"]) / s_true,
        "estimate": est["estimate"],
        "low": est["low"],
        "high": est["high"],
    }
