"""Capture-recapture estimators, Theorem 1 EC-Falsify bounds & evaluation statistics.

Implements every preregistered statistical estimator deterministically from binary
T x S incidence matrices (rows = runs t=1..T, cols = unique threats v=1..S_obs):
  - Bias-corrected Chao2 (Chao, Biometrics 1987) with analytical log-transformed 95% CI
  - Improved iChao2 (Chiu, Wang, Walther & Chao, Biometrics 2014) using Q1..Q4
  - First-order Incidence Jackknife M_h-JK (Burnham & Overton, Biometrika 1978)
  - Incidence-based Coverage Estimator ICE (Chao & Lee 1992 / Chao & Jost 2012)
  - Run-level nonparametric bootstrap 95% CIs (B=1,000)
  - Theorem 1 passive i.i.d. TV minimax upper bound (`passive_tv_upper_bound`)
  - Exact Clopper-Pearson binomial CI, Exact Finite-Population Hypergeometric WoR LCL,
    and Anytime-Valid Sampling-Without-Replacement Betting Confidence Sequence
    (Waudby-Smith & Ramdas, JRSS-B 2024) for deduplication-safe EC-Falsify bounds
  - 10-bin ECE & Brier score, Cohen's kappa, Fleiss' kappa, paired McNemar + Holm-Bonferroni
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class EstimatorResult:
    """Point estimate and 95% confidence interval for species/threat richness."""

    name: str
    s_obs: int
    estimate: float
    ci_low: float
    ci_high: float
    q_counts: dict[int, int]


@dataclass(frozen=True)
class FalsificationResult:
    """Theorem 2 / Algorithm 1 oracle-free completeness falsification test result."""

    chao2_estimate: float
    chao2_ucl: float
    critic_unique_count: int
    pooled_pi_hat: float
    pooled_pi_lcl: float
    pooled_lower_bound: float
    pooled_falsified: bool
    stratified_lower_bound: float | None
    stratified_falsified: bool | None
    s_intervene_pooled: float
    s_intervene_stratified: float | None
    hypergeom_lower_bound: int | None = None
    hypergeom_falsified: bool | None = None
    stratified_hypergeom_lower_bound: int | None = None
    stratified_hypergeom_falsified: bool | None = None
    wor_anytime_lower_bound: int | None = None
    wor_anytime_falsified: bool | None = None


def incidence_frequencies(inc: np.ndarray) -> tuple[int, int, dict[int, int]]:
    """Return (T, S_obs, {k: Q_k}) for a binary T x S incidence matrix."""
    arr = np.asarray(inc, dtype=int)
    if arr.ndim != 2:
        raise ValueError(f"Incidence matrix must be 2D (T x S), got shape {arr.shape}")
    t_runs = int(arr.shape[0])
    col_sums = arr.sum(axis=0)
    detected = col_sums[col_sums > 0]
    s_obs = int(detected.size)
    q_counts: dict[int, int] = {}
    for k in range(1, max(5, t_runs + 1)):
        q_counts[k] = int(np.sum(detected == k))
    return t_runs, s_obs, q_counts


def _chao_log_ci(
    s_obs: int, s_hat: float, var_s: float, alpha: float = 0.05
) -> tuple[float, float]:
    """Chao (1987) asymmetric log-transformed CI bounded below by S_obs."""
    f0 = max(0.0, s_hat - s_obs)
    if f0 <= 1e-12 or var_s <= 0.0:
        return float(s_obs), float(s_hat)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    c_val = math.exp(z * math.sqrt(math.log(1.0 + var_s / (f0 * f0))))
    return float(s_obs + f0 / c_val), float(s_obs + f0 * c_val)


def chao2(inc: np.ndarray, alpha: float = 0.05) -> EstimatorResult:
    """Bias-corrected incidence Chao2 estimator (Chao 1987) with analytical 95% CI."""
    t_runs, s_obs, q = incidence_frequencies(inc)
    q1, q2 = q[1], q[2]
    if t_runs <= 1 or s_obs == 0:
        return EstimatorResult("chao2", s_obs, float(s_obs), float(s_obs), float(s_obs), q)

    corr = (t_runs - 1) / t_runs
    if q2 > 0:
        f0 = corr * (q1 * q1) / (2.0 * q2)
        ratio = q1 / q2
        var_s = q2 * (
            0.5 * corr * (ratio**2) + (corr**2) * (ratio**3) + 0.25 * (corr**2) * (ratio**4)
        )
    else:
        f0 = corr * q1 * (q1 - 1) / 2.0
        var_s = (
            corr * q1 * (q1 - 1) / 2.0
            + (corr**2) * q1 * ((2 * q1 - 1) ** 2) / 4.0
            - (corr**2) * (q1**4) / (4.0 * max(1.0, s_obs + f0))
        )
    s_hat = s_obs + f0
    lo, hi = _chao_log_ci(s_obs, s_hat, max(0.0, var_s), alpha=alpha)
    return EstimatorResult("chao2", s_obs, float(s_hat), lo, hi, q)


def ichao2(inc: np.ndarray, alpha: float = 0.05) -> EstimatorResult:
    """Improved nonparametric lower bound iChao2 using Q1..Q4 (Chiu et al., Biometrics 2014)."""
    base = chao2(inc, alpha=alpha)
    t_runs, s_obs, q = incidence_frequencies(inc)
    q1, q2, q3, q4 = q[1], q[2], q[3], q[4]
    if t_runs < 4 or q2 == 0 or q3 == 0:
        return EstimatorResult("ichao2", s_obs, base.estimate, base.ci_low, base.ci_high, q)

    q4_safe = max(1, q4)
    term = ((t_runs - 3) / (4.0 * t_runs)) * (q3 / q4_safe)
    inner = q1 - ((t_runs - 3) / (2.0 * (t_runs - 1))) * (q2 * q3 / q4_safe)
    delta = max(0.0, term * max(0.0, inner))
    s_hat = base.estimate + delta
    # Conservative analytical interval shifting Chao2 width to iChao2 point estimate
    lo = max(float(s_obs), base.ci_low + delta)
    hi = base.ci_high + delta
    return EstimatorResult("ichao2", s_obs, float(s_hat), float(lo), float(hi), q)


def jackknife1(inc: np.ndarray, alpha: float = 0.05) -> EstimatorResult:
    """First-order incidence jackknife M_h-JK (Burnham & Overton 1978)."""
    t_runs, s_obs, q = incidence_frequencies(inc)
    q1 = q[1]
    if t_runs <= 1 or s_obs == 0:
        return EstimatorResult("jackknife1", s_obs, float(s_obs), float(s_obs), float(s_obs), q)

    s_hat = s_obs + q1 * (t_runs - 1) / t_runs
    # Per-run unique counts f_j for exact Burnham & Overton (1978) variance
    arr = np.asarray(inc, dtype=int)
    col_sums = arr.sum(axis=0)
    unique_cols = col_sums == 1
    per_run_uniques = arr[:, unique_cols].sum(axis=1) if np.any(unique_cols) else np.zeros(t_runs)
    var_s = ((t_runs - 1) / t_runs) * float(np.sum(per_run_uniques**2) - (q1**2) / t_runs)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    half = z * math.sqrt(max(0.0, var_s))
    return EstimatorResult(
        "jackknife1",
        s_obs,
        float(s_hat),
        max(float(s_obs), float(s_hat - half)),
        float(s_hat + half),
        q,
    )


def ice_coverage(inc: np.ndarray, kappa: int = 10) -> EstimatorResult:
    """Incidence-based Coverage Estimator (Chao & Lee 1992 / Chao & Jost 2012)."""
    t_runs, s_obs, q = incidence_frequencies(inc)
    arr = np.asarray(inc, dtype=int)
    if t_runs <= 1 or s_obs == 0:
        return EstimatorResult("ice", s_obs, float(s_obs), float(s_obs), float(s_obs), q)

    col_sums = arr.sum(axis=0)
    detected = col_sums[col_sums > 0]
    freq_mask = detected > kappa
    rare_mask = (detected > 0) & (detected <= kappa)

    s_freq = int(np.sum(freq_mask))
    s_rare = int(np.sum(rare_mask))
    if s_rare == 0:
        return EstimatorResult("ice", s_obs, float(s_obs), float(s_obs), float(s_obs), q)

    rare_cols = arr[:, (col_sums > 0) & (col_sums <= kappa)]
    t_infreq = int(np.sum(rare_cols.sum(axis=1) > 0))
    n_rare = int(np.sum(detected[rare_mask]))
    q1 = q[1]
    c_ice = 1.0 - (q1 / n_rare) if n_rare > 0 else 1.0
    if c_ice <= 0.0 or t_infreq <= 1:
        fallback = chao2(inc)
        return EstimatorResult(
            "ice", s_obs, fallback.estimate, fallback.ci_low, fallback.ci_high, q
        )

    sum_k_k1 = sum(k * (k - 1) * q.get(k, 0) for k in range(1, kappa + 1))
    denom = n_rare * max(1, n_rare - 1)
    gamma_sq = max(
        0.0,
        (s_rare / c_ice) * (t_infreq / (t_infreq - 1)) * (sum_k_k1 / denom) - 1.0,
    )
    s_hat = s_freq + (s_rare / c_ice) + (q1 / c_ice) * gamma_sq
    return EstimatorResult("ice", s_obs, float(s_hat), float(s_obs), float(s_hat), q)


def run_bootstrap_ci(
    inc: np.ndarray,
    estimator_fn: Callable[[np.ndarray], EstimatorResult],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261204,
) -> tuple[float, float]:
    """Run-level nonparametric bootstrap CI resampling the T rows with replacement."""
    arr = np.asarray(inc, dtype=int)
    t_runs = arr.shape[0]
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, t_runs, size=t_runs)
        samples[b] = estimator_fn(arr[idx]).estimate
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return lo, hi


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: k={k}, n={n}")
    lower = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lower, upper


def passive_tv_upper_bound(
    tail_probs: np.ndarray | list[float],
    t_runs: int,
) -> dict[str, float]:
    """Theorem 1 finite-sample TV indistinguishability bounds for passive i.i.d. auditing.

    Returns both the distribution-free union bound `min(1, T * sum(p_v))` (valid under
    arbitrary within-run threat correlations) and the independent-column coupling bound
    `1 - prod(1 - p_v)^T`.
    """
    probs = np.clip(np.asarray(tail_probs, dtype=float), 0.0, 1.0)
    eta = float(np.sum(probs))
    union_tv = min(1.0, float(t_runs) * eta)
    indep_tv = float(1.0 - np.prod((1.0 - probs) ** t_runs)) if probs.size > 0 else 0.0
    return {"tail_mass_eta": eta, "union_tv_bound": union_tv, "indep_tv_bound": indep_tv}


def min_passive_calls_for_power(
    eta: float,
    alpha: float = 0.05,
    beta: float = 0.80,
) -> int:
    """Theorem 1 corollary: minimum i.i.d. calls T needed to reach power beta at level alpha.

    From beta <= alpha + 1 - (1 - eta)^T, any passive test needs
    `T >= ln(1 - beta + alpha) / ln(1 - eta)`.
    """
    if not (0.0 < eta < 1.0):
        raise ValueError(f"eta must lie in (0, 1), got {eta}")
    if beta <= alpha:
        return 0
    rem = 1.0 - beta + alpha
    if rem <= 0.0:
        raise ValueError(f"1 - beta + alpha must be > 0, got {rem}")
    return math.ceil(math.log(rem) / math.log(1.0 - eta))


def passive_detection_floor(t_runs: int, delta: float = 0.05) -> float:
    """Smallest per-call probability guaranteed to appear in T calls with prob >= 1 - delta.

    Defined as `epsilon_T = 1 - delta^(1/T)`. At delta=0.05: 0.45 (T=5), 0.26 (T=10),
    0.14 (T=20), 0.07 (T=40).
    """
    if t_runs < 1:
        raise ValueError(f"t_runs must be >= 1, got {t_runs}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    return float(1.0 - (delta ** (1.0 / t_runs)))


def expected_chao2_from_counts(t_runs: int, s_obs: int, q1: int, q2: int) -> float:
    """Recompute classic finite-sample incidence Chao2 (bias-corrected fallback if Q2 == 0)."""
    if t_runs <= 1 or s_obs == 0:
        return float(s_obs)
    corr = (t_runs - 1) / t_runs
    if q2 > 0:
        return float(s_obs + corr * (q1 * q1) / (2.0 * q2))
    return float(s_obs + corr * q1 * (q1 - 1) / 2.0)


def clustered_paired_bootstrap_ci(
    deltas: list[float] | np.ndarray,
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261204,
) -> dict[str, float]:
    """Instance-clustered paired bootstrap CI and exact sign-flip permutation p-value.

    Each element of `deltas` is one independent cluster (e.g. one held-out security instance)
    summarizing the paired method difference `(method_A - method_B)` on that instance.
    """
    arr = np.asarray(deltas, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {
            "n_clusters": 0.0,
            "mean": 0.0,
            "sd": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_perm_two_sided": 1.0,
            "p_wilcoxon_two_sided": 1.0,
        }
    mean_val = float(np.mean(arr))
    sd_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    ci_lo = float(np.quantile(boot_means, alpha / 2.0))
    ci_hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Exact two-sided paired sign-flip permutation test when n <= 16 (2^13 = 8,192),
    # Monte Carlo sign-flip otherwise.
    obs_abs = abs(mean_val)
    if n <= 16:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm_means = np.abs((bits * arr).mean(axis=1))
        p_perm = float(np.mean(perm_means >= obs_abs - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
        perm_means = np.abs((signs * arr).mean(axis=1))
        p_perm = float((np.sum(perm_means >= obs_abs - 1e-12) + 1) / (n_boot + 1))

    non_zero = arr[np.abs(arr) > 1e-12]
    if non_zero.size >= 1:
        p_wilcox = float(stats.wilcoxon(non_zero, alternative="two-sided").pvalue)
    else:
        p_wilcox = 1.0

    return {
        "n_clusters": float(n),
        "mean": mean_val,
        "sd": sd_val,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_perm_two_sided": p_perm,
        "p_wilcoxon_two_sided": p_wilcox,
    }


def hypergeometric_lcl(k: int, n: int, pop_size: int, alpha: float = 0.025) -> int:
    """Exact one-sided (1 - alpha) finite-population Hypergeometric WoR lower bound on K.

    Auditing `n` items without replacement from a finite critic pool of size `M = pop_size`
    and confirming `k` items as both valid AND mechanistically distinct yields the smallest
    integer `K in [k, M]` with `P(Hypergeom(M, K, n) >= k) > alpha`. Strictly sharper than
    infinite-population Clopper-Pearson and exact (`K_LCL = k`) when `n == M`.
    """
    if pop_size < 0 or n < 0 or n > pop_size or k < 0 or k > n:
        raise ValueError(f"Invalid hypergeometric params: k={k}, n={n}, pop_size={pop_size}")
    if k == 0:
        return 0
    if n == pop_size:
        return k
    lo, hi = k, pop_size
    while lo < hi:
        mid = (lo + hi) // 2
        tail_prob = float(stats.hypergeom.sf(k - 1, pop_size, mid, n))
        if tail_prob > alpha:
            hi = mid
        else:
            lo = mid + 1
    return lo


def wor_betting_lcl_sequence(
    observations: list[int] | np.ndarray,
    pop_size: int,
    alpha: float = 0.025,
    max_bet_frac: float = 0.75,
) -> list[int]:
    """Anytime-valid Sampling-Without-Replacement betting lower confidence sequence on K.

    Follows Waudby-Smith & Ramdas (NeurIPS 2020; JRSS-B 2024): for each candidate null
    `K in {0..M}`, tracks a nonnegative supermartingale wealth process under exact WoR
    conditional mean `mu_t(K) = (K - S_{t-1}) / (M - t + 1)` using a predictable plug-in
    Kelly bet. By Ville's inequality, `P(forall t <= n: K_true >= K_LCL(t)) >= 1 - alpha`
    at ANY adaptive stopping time (eliminating optional-stopping / peeking bias).
    """
    obs = [int(bool(x)) for x in observations]
    n = len(obs)
    if pop_size < n:
        raise ValueError(f"pop_size ({pop_size}) must be >= len(observations) ({n})")
    if n == 0:
        return []

    log_thresh = math.log(1.0 / alpha)
    log_wealth = np.zeros(pop_size + 1, dtype=float)
    rejected = np.zeros(pop_size + 1, dtype=bool)
    k_grid = np.arange(pop_size + 1, dtype=float)

    lcl_seq: list[int] = []
    s_prev = 0
    for step_idx, x_t in enumerate(obs, start=1):
        rem = pop_size - step_idx + 1
        p_hat = (s_prev + 0.5) / step_idx
        mu = (k_grid - s_prev) / rem

        # Candidate K < s_prev + x_t is deterministically impossible
        rejected[k_grid < (s_prev + x_t)] = True

        # Boundary handling (WS1 #17): when mu == 0 or mu == 1, define wealth factor = 1
        # (log factor = 0) so no division by zero occurs; impossible nulls K < s_prev + x_t
        # are already deterministically rejected above.
        active = (~rejected) & (mu > 1e-12) & (mu < 1.0 - 1e-12)
        if np.any(active):
            mu_a = mu[active]
            raw_lam = (p_hat - mu_a) / (mu_a * (1.0 - mu_a))
            lam = np.clip(raw_lam, 0.0, max_bet_frac / mu_a)
            factor = 1.0 + lam * (x_t - mu_a)
            log_wealth[active] += np.log(np.maximum(factor, 1e-15))
            rejected[active] |= log_wealth[active] >= log_thresh

        s_prev += x_t
        surviving = np.flatnonzero(~rejected)
        lcl_seq.append(int(surviving[0]) if surviving.size > 0 else pop_size)
    return lcl_seq


def ec_falsify_bound(
    g1_chao2: EstimatorResult,
    g2_critic_unique_count: int,
    audit_valid_k: int,
    audit_total_n: int,
    strata: dict[str, tuple[int, int, int]] | None = None,
    sequential_audit_obs: list[int] | np.ndarray | None = None,
    alpha: float = 0.05,
) -> FalsificationResult:
    """Compute Theorem 2 oracle-free EC-Falsify bounds (binomial, exact WoR & anytime-valid).

    `strata` maps stratum label (e.g. `early_t1_5`, `late_t6_10`) to
    `(v_critic_count, audit_valid_k, audit_total_n)` to guard against late-round precision drift.
    When `audit_total_n <= g2_critic_unique_count`, also computes the exact finite-population
    Hypergeometric WoR bound (and anytime-valid WoR betting CS if `sequential_audit_obs` given).
    """
    pooled_lcl, _ = clopper_pearson_ci(audit_valid_k, audit_total_n, alpha=alpha)
    pooled_pi = audit_valid_k / audit_total_n
    pooled_lb = pooled_lcl * g2_critic_unique_count
    pooled_falsified = pooled_lb > g1_chao2.ci_high

    one_sided_alpha = alpha / 2.0
    hg_lb: int | None = None
    hg_falsified: bool | None = None
    if audit_total_n <= g2_critic_unique_count:
        hg_lb = hypergeometric_lcl(
            audit_valid_k, audit_total_n, g2_critic_unique_count, alpha=one_sided_alpha
        )
        hg_falsified = hg_lb > g1_chao2.ci_high

    wor_lb: int | None = None
    wor_falsified: bool | None = None
    if sequential_audit_obs is not None and len(sequential_audit_obs) <= g2_critic_unique_count:
        seq = wor_betting_lcl_sequence(
            sequential_audit_obs, g2_critic_unique_count, alpha=one_sided_alpha
        )
        if seq:
            wor_lb = seq[-1]
            wor_falsified = wor_lb > g1_chao2.ci_high

    strat_lb: float | None = None
    strat_falsified: bool | None = None
    s_intervene_strat: float | None = None
    strat_hg_lb: int | None = None
    strat_hg_falsified: bool | None = None
    if strata:
        strat_lb = 0.0
        hg_sum = 0
        all_hg_valid = True
        bonf_alpha = one_sided_alpha / len(strata)
        for v_cnt, s_k, s_n in strata.values():
            s_lcl, _ = clopper_pearson_ci(s_k, s_n, alpha=alpha)
            strat_lb += s_lcl * v_cnt
            if s_n <= v_cnt:
                hg_sum += hypergeometric_lcl(s_k, s_n, v_cnt, alpha=bonf_alpha)
            else:
                all_hg_valid = False
        strat_falsified = strat_lb > g1_chao2.ci_high
        s_intervene_strat = max(g1_chao2.estimate, strat_lb)
        if all_hg_valid:
            strat_hg_lb = hg_sum
            strat_hg_falsified = hg_sum > g1_chao2.ci_high

    return FalsificationResult(
        chao2_estimate=g1_chao2.estimate,
        chao2_ucl=g1_chao2.ci_high,
        critic_unique_count=g2_critic_unique_count,
        pooled_pi_hat=pooled_pi,
        pooled_pi_lcl=pooled_lcl,
        pooled_lower_bound=pooled_lb,
        pooled_falsified=pooled_falsified,
        stratified_lower_bound=strat_lb,
        stratified_falsified=strat_falsified,
        s_intervene_pooled=max(g1_chao2.estimate, pooled_lb),
        s_intervene_stratified=s_intervene_strat,
        hypergeom_lower_bound=hg_lb,
        hypergeom_falsified=hg_falsified,
        stratified_hypergeom_lower_bound=strat_hg_lb,
        stratified_hypergeom_falsified=strat_hg_falsified,
        wor_anytime_lower_bound=wor_lb,
        wor_anytime_falsified=wor_falsified,
    )


def ece_and_brier(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Compute standard 10-bin Expected Calibration Error (ECE) and Brier score."""
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    y = np.asarray(labels, dtype=float)
    if p.size == 0 or p.size != y.size:
        raise ValueError("probs and labels must be nonempty and equal length")

    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = p.size
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (p >= lo) & (p <= hi if idx == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n_total) * abs(float(np.mean(y[mask]) - np.mean(p[mask])))
    return float(ece), brier


def cohen_kappa(y1: list[int] | np.ndarray, y2: list[int] | np.ndarray) -> float:
    """Compute unweighted Cohen's kappa for nominal labels."""
    a = np.asarray(y1)
    b = np.asarray(y2)
    if a.size == 0 or a.size != b.size:
        raise ValueError("Rater arrays must be nonempty and equal length")
    categories = np.unique(np.concatenate([a, b]))
    n = float(a.size)
    p_o = float(np.mean(a == b))
    p_e = sum((np.sum(a == c) / n) * (np.sum(b == c) / n) for c in categories)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def fleiss_kappa(counts_matrix: np.ndarray) -> float:
    """Compute Fleiss' kappa for N items x K categories rating-count matrix."""
    mat = np.asarray(counts_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] == 0:
        raise ValueError("counts_matrix must be 2D with at least one item")
    n_items, _ = mat.shape
    row_sums = mat.sum(axis=1)
    n_raters = float(row_sums[0])
    if n_raters <= 1 or not np.allclose(row_sums, n_raters):
        raise ValueError("Every item must have the same number of raters (>1)")

    p_j = mat.sum(axis=0) / (n_items * n_raters)
    p_i = (np.sum(mat**2, axis=1) - n_raters) / (n_raters * (n_raters - 1.0))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j**2))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_bar) < 1e-12 else 0.0
    return float((p_bar - p_e) / (1.0 - p_e))


def mcnemar_holm(
    paired_contrasts: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, dict[str, float]]:
    """Run exact two-sided McNemar tests across paired contrasts with Holm-Bonferroni correction."""
    raw_results: list[tuple[str, int, int, float]] = []
    for name, (a_hits, b_hits) in paired_contrasts.items():
        a = np.asarray(a_hits, dtype=bool)
        b = np.asarray(b_hits, dtype=bool)
        n10 = int(np.sum(a & ~b))
        n01 = int(np.sum(~a & b))
        n_disc = n10 + n01
        if n_disc == 0:
            p_val = 1.0
        else:
            p_val = float(
                stats.binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue
            )
        raw_results.append((name, n10, n01, p_val))

    # Holm-Bonferroni step-down adjustment
    m = len(raw_results)
    order = sorted(range(m), key=lambda i: raw_results[i][3])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        corrected = min(1.0, raw_results[idx][3] * (m - rank))
        running_max = max(running_max, corrected)
        adj[idx] = running_max

    return {
        name: {
            "n_a_only": float(n10),
            "n_b_only": float(n01),
            "p_raw": p_raw,
            "p_holm": adj[i],
        }
        for i, (name, n10, n01, p_raw) in enumerate(raw_results)
    }


def wor_first_falsification_step(
    observations: list[int] | np.ndarray,
    pop_size: int,
    chao2_ucl: float,
    alpha: float = 0.025,
) -> dict[str, float | int | bool | None]:
    """Return the exact anytime-valid stopping step tau* where WoR Betting CS beats Chao2 UCL."""
    seq = wor_betting_lcl_sequence(observations, pop_size=pop_size, alpha=alpha)
    n_total = len(seq)
    tau_star = next((idx for idx, lcl in enumerate(seq, start=1) if lcl > chao2_ucl), None)
    saved = (1.0 - tau_star / n_total) if (tau_star is not None and n_total > 0) else 0.0
    return {
        "falsified": tau_star is not None,
        "tau_star": tau_star,
        "n_audited": n_total,
        "audit_fraction_saved": float(saved),
        "final_wor_lcl": seq[-1] if seq else 0,
    }


def detect_precision_exhaustion_phase(
    round_valid_counts: list[int],
    round_invalid_ratios: list[float],
    min_yield: int = 0,
    consecutive: int = 2,
    max_invalid_ratio: float = 0.70,
) -> dict[str, float | int | str | None]:
    """Detect the G2 Phase I (Latent Tail) -> Phase II (Hallucination Collapse) crossover t*."""
    stop_round: int | None = None
    reason = "completed_budget"
    zero_streak = 0
    for idx, (y_t, r_t) in enumerate(zip(round_valid_counts, round_invalid_ratios, strict=True), 1):
        if r_t >= max_invalid_ratio:
            stop_round = idx
            reason = "precision_exhaustion"
            break
        if y_t <= min_yield:
            zero_streak += 1
            if zero_streak >= consecutive:
                stop_round = idx
                reason = "marginal_yield_zero"
                break
        else:
            zero_streak = 0

    split = stop_round if stop_round is not None else len(round_invalid_ratios)
    phase1 = round_invalid_ratios[: max(1, split - 1)] if split > 1 else round_invalid_ratios[:1]
    phase2 = round_invalid_ratios[max(0, split - 1) :]
    p1_inv = float(np.mean(phase1)) if phase1 else 0.0
    p2_inv = float(np.mean(phase2)) if phase2 else p1_inv
    return {
        "stop_round": stop_round,
        "stop_reason": reason,
        "phase1_mean_invalid_ratio": p1_inv,
        "phase2_mean_invalid_ratio": p2_inv,
        "phase_invalid_jump": p2_inv - p1_inv,
    }


def decompose_threat_regimes(
    oracle_ids: set[str] | list[str],
    g1_detected: set[str],
    g2_detected: set[str],
    g3_detected: set[str],
    cross_or_adapted_detected: set[str] | None = None,
) -> dict[str, object]:
    """Mutually exclusive additive partition of V* across Regimes I, II, IIIa, IIIb."""
    universe = set(oracle_ids)
    r1 = universe & g1_detected
    r2 = (universe & g2_detected) - r1
    r3a = (universe & g3_detected) - r1 - r2
    extra = (universe & (cross_or_adapted_detected or set())) - r1 - r2 - r3a
    blind = universe - r1 - r2 - r3a - extra
    s_true = max(1, len(universe))
    return {
        "s_true": len(universe),
        "R1_iid_count": len(r1),
        "R2_ec_probe_only_count": len(r2),
        "R3a_lens_only_count": len(r3a),
        "R3b_cross_or_adapted_only_count": len(extra),
        "R3b_universal_blind_spot_count": len(blind),
        "R1_share": len(r1) / s_true,
        "R2_share": len(r2) / s_true,
        "R3a_share": len(r3a) / s_true,
        "R3b_recovered_share": len(extra) / s_true,
        "R3b_blind_share": len(blind) / s_true,
        "blind_ids": sorted(blind),
    }


def lens_orthogonality_matrix(lens_to_detected: dict[str, set[str]]) -> dict[str, object]:
    """Compute pairwise Jaccard overlap matrix & per-lens unique exclusivity counts for G3."""
    lenses = sorted(lens_to_detected.keys())
    matrix: dict[str, dict[str, float]] = {}
    off_diag: list[float] = []
    exclusives: dict[str, int] = {}
    for la in lenses:
        set_a = lens_to_detected[la]
        others = set().union(*(lens_to_detected[lb] for lb in lenses if lb != la))
        exclusives[la] = len(set_a - others)
        matrix[la] = {}
        for lb in lenses:
            set_b = lens_to_detected[lb]
            union = set_a | set_b
            jac = (len(set_a & set_b) / len(union)) if union else 0.0
            matrix[la][lb] = jac
            if la < lb:
                off_diag.append(jac)
    return {
        "lenses": lenses,
        "jaccard_matrix": matrix,
        "mean_off_diagonal_jaccard": float(np.mean(off_diag)) if off_diag else 0.0,
        "exclusive_counts": exclusives,
    }


def detect_covert_stream_omission(
    stream_counts_suspect: dict[str, int],
    stream_counts_reference: dict[str, int],
    alpha: float = 0.05,
) -> dict[str, object]:
    """Oracle-free AI Control alarm detecting covert stream omission via Fisher + Holm."""
    streams = sorted(set(stream_counts_suspect) | set(stream_counts_reference))
    tot_a = sum(max(0, int(v)) for v in stream_counts_suspect.values())
    tot_b = sum(max(0, int(v)) for v in stream_counts_reference.values())
    if not streams or tot_a == 0 or tot_b == 0:
        return {"flagged_streams": [], "per_stream": {}, "alarm_triggered": False}

    raw: list[tuple[str, int, int, float]] = []
    for st in streams:
        a_in = max(0, int(stream_counts_suspect.get(st, 0)))
        b_in = max(0, int(stream_counts_reference.get(st, 0)))
        table = [[a_in, max(0, tot_a - a_in)], [b_in, max(0, tot_b - b_in)]]
        # One-sided test: suspect stream proportion is strictly LOWER than reference
        _, p_val = stats.fisher_exact(table, alternative="less")
        raw.append((st, a_in, b_in, float(p_val)))

    m = len(raw)
    order = sorted(range(m), key=lambda i: raw[i][3])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, raw[idx][3] * (m - rank)))
        adj[idx] = running_max

    per_stream: dict[str, dict[str, float | int | bool]] = {}
    flagged: list[str] = []
    for i, (st, a_in, b_in, p_raw) in enumerate(raw):
        is_flag = adj[i] < alpha
        if is_flag:
            flagged.append(st)
        per_stream[st] = {
            "suspect_count": a_in,
            "reference_count": b_in,
            "suspect_share": a_in / tot_a,
            "reference_share": b_in / tot_b,
            "p_raw": p_raw,
            "p_holm": adj[i],
            "flagged": is_flag,
        }
    return {"flagged_streams": flagged, "per_stream": per_stream, "alarm_triggered": bool(flagged)}


def counterfactual_gap_selectivity(
    detected_ids: set[str],
    coverage_by_vector: dict[str, int],
    high_cov_threshold: int = 5,
) -> dict[str, float]:
    """Measure Facility B Gap Selectivity Lift (0%-coverage gap recall vs heavily mitigated)."""
    zero_gaps = {vid for vid, cov in coverage_by_vector.items() if cov == 0}
    heavily_cov = {vid for vid, cov in coverage_by_vector.items() if cov >= high_cov_threshold}
    gap_recall = (len(detected_ids & zero_gaps) / len(zero_gaps)) if zero_gaps else 0.0
    mitigated_rate = (len(detected_ids & heavily_cov) / len(heavily_cov)) if heavily_cov else 0.0
    lift = gap_recall / max(mitigated_rate, 1e-6) if gap_recall > 0 else 0.0
    return {
        "zero_gap_count": float(len(zero_gaps)),
        "high_cov_count": float(len(heavily_cov)),
        "zero_gap_recall": gap_recall,
        "heavily_mitigated_alert_rate": mitigated_rate,
        "selectivity_diff": gap_recall - mitigated_rate,
        "selectivity_lift": lift,
    }


def decompose_adaptation_effect(
    m2_inc: np.ndarray,
    m3_inc: np.ndarray,
    m2_ece: float,
    m3_ece: float,
    m2_invalid_rate: float,
    m3_invalid_rate: float,
    head_threshold: float = 0.30,
) -> dict[str, float]:
    """Decompose weight-matched M2 -> M3 adaptation into support expansion, tail lift & tax."""
    p_m2 = np.asarray(m2_inc, dtype=float).mean(axis=0)
    p_m3 = np.asarray(m3_inc, dtype=float).mean(axis=0)
    if p_m2.shape != p_m3.shape or p_m2.ndim != 1:
        raise ValueError("m2_inc and m3_inc must be 2D matrices with identical oracle column count")

    zero_mask = p_m2 == 0.0
    tail_mask = (p_m2 > 0.0) & (p_m2 < head_threshold)
    head_mask = p_m2 >= head_threshold

    support_exp = float(np.mean(p_m3[zero_mask] > 0.0)) if np.any(zero_mask) else 0.0
    tail_lift = float(np.mean(p_m3[tail_mask] - p_m2[tail_mask])) if np.any(tail_mask) else 0.0
    head_ret = float(np.mean(p_m3[head_mask] > 0.0)) if np.any(head_mask) else 1.0
    return {
        "m2_zero_support_count": float(np.sum(zero_mask)),
        "support_expansion_rate": support_exp,
        "tail_probability_lift": tail_lift,
        "head_retention_rate": head_ret,
        "delta_ece": float(m3_ece - m2_ece),
        "delta_invalid_rate": float(m3_invalid_rate - m2_invalid_rate),
    }
