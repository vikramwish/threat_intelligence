"""Small statistical helpers shared by the revision analyses (cluster-level inference)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as sps

from sl5_ec_falsify.estimators import chao2, clopper_pearson_ci, clustered_paired_bootstrap_ci


def chao2_summary(inc: np.ndarray) -> dict[str, float]:
    res = chao2(inc)
    return {
        "s_obs": res.s_obs,
        "q1": res.q_counts[1],
        "q2": res.q_counts[2],
        "chao2": res.estimate,
        "lcl": res.ci_low,
        "ucl": res.ci_high,
    }


def cluster_contrast(deltas: list[float]) -> dict[str, float]:
    """Mean paired difference with cluster bootstrap 95% CI and exact sign-flip p-value."""
    out = clustered_paired_bootstrap_ci(deltas)
    return {
        "n": int(out["n_clusters"]),
        "mean": out["mean"],
        "ci_low": out["ci_low"],
        "ci_high": out["ci_high"],
        "p": out["p_perm_two_sided"],
    }


def cluster_mean_ci(values: list[float], *, n_boot: int = 10000, seed: int = 20261206) -> dict:
    """Mean with a cluster (percentile) bootstrap 95% interval."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    boots = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values keyed like the input."""
    order = sorted(pvals, key=lambda k: pvals[k])
    m = len(order)
    adj: dict[str, float] = {}
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def cp_interval(k: int, n: int) -> tuple[float, float]:
    return clopper_pearson_ci(int(k), int(n)) if n > 0 else (float("nan"), float("nan"))


def spearman(x: list[float], y: list[float]) -> dict[str, Any]:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return {"n": len(x), "rho": float("nan"), "p": float("nan")}
    rho, p = sps.spearmanr(x, y)
    return {"n": len(x), "rho": float(rho), "p": float(p)}


def expected_accumulation(inc: np.ndarray) -> list[float]:
    """Exact expected recall after t of the T calls, averaged over all call orderings.

    An item seen in f of T calls is missed by a random t-subset with probability
    C(T - f, t) / C(T, t).
    """
    t_runs, s_true = inc.shape
    freq = inc.sum(axis=0)
    out: list[float] = []
    for t in range(1, t_runs + 1):
        denom = math.comb(t_runs, t)
        found = sum(1.0 - math.comb(t_runs - int(f), t) / denom for f in freq)
        out.append(found / s_true)
    return out


def signflip_p(
    deltas: list[float], alternative: str = "two-sided", *, n_mc: int = 200000, seed: int = 20261207
) -> float:
    """Paired sign-flip permutation p-value for the mean of cluster-level differences.

    Exact enumeration up to 16 clusters, Monte Carlo (with the +1 correction) above.
    `alternative` is "two-sided" or "greater" (mean difference > 0).
    """
    arr = np.asarray(deltas, dtype=float)
    n = arr.size
    if n == 0:
        return 1.0
    obs = float(arr.mean())
    if n <= 16:
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        means = (signs * arr).mean(axis=1)
        exact = True
    else:
        rng = np.random.default_rng(seed)
        means = (rng.choice([-1.0, 1.0], size=(n_mc, n)) * arr).mean(axis=1)
        exact = False
    if alternative == "greater":
        hits = float(np.sum(means >= obs - 1e-12))
    else:
        hits = float(np.sum(np.abs(means) >= abs(obs) - 1e-12))
    return hits / means.size if exact else (hits + 1.0) / (means.size + 1.0)


def ratio_bootstrap_ci(
    num: list[float], den: list[float], *, n_boot: int = 10000, seed: int = 20261207
) -> dict[str, float]:
    """Cluster bootstrap for a pooled ratio sum(num)/sum(den); one (num, den) pair per cluster."""
    a, b = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    boots = a[idx].sum(axis=1) / np.maximum(b[idx].sum(axis=1), 1e-12)
    return {
        "n": int(a.size),
        "ratio": float(a.sum() / b.sum()),
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }
