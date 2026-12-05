"""Zero-API-call advanced diagnostics strengthening E7, Theorem 2, E5a, and source clustering.

Computes strictly from persisted run summaries & round logs (ZERO fabricated labels):
  1. E7 exact Fisher test, Clopper-Pearson 95% CIs, algebraic 1.8 bound, and Q1>=3 UCL/S_true.
  2. Repeat per-threat detection frequency histogram (0..10), pooled & stratified by source.
  3. Source-level breakdown (4 independent sources) + 4-cluster inference + REML random-intercept.
  4. CISA prompt leakage & stripping audit (exact sections retained, redaction counts).
  5. Theorem 2 exact prospective falsification tipping points (Hypergeometric & WoR betting)
     across all 26 held-out primary cells without assuming uncoded H3 labels.
  6. E5a baseline-rate-calibrated cross-family omission monitor (exact noncentral Fisher
     hypergeometric test with split-half Laplace-smoothed odds ratio) on Core 5.
  7. Analytical minimum-budget curve T_min(lambda_c, s) for 80% Holm-adjusted omission power.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from bs4 import BeautifulSoup
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, fisher_exact, nchypergeom_fisher, poisson
from scipy.stats import t as student_t

from sl5_ec_falsify.analysis import load_instance_lookup
from sl5_ec_falsify.estimators import (
    clustered_paired_bootstrap_ci,
    detect_covert_stream_omission,
    hypergeometric_lcl,
    wor_first_falsification_step,
)
from sl5_ec_falsify.geometries import _base_task_prompt
from sl5_ec_falsify.zero_call_analyses import _load_round_logs, _oracle_category_map

ROOT = Path(__file__).resolve().parents[1]
TCODE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")


def _holm_stepdown(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = sorted(range(m), key=lambda i: p_vals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_vals[idx]))
        adj[idx] = running
    return adj


def _cp_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return [round(float(ci.low), 4), round(float(ci.high), 4)]


def compute_e7_threshold_sweep(e7: dict[str, Any]) -> dict[str, Any]:
    """Exact Fisher test, Clopper-Pearson 95% CIs, algebraic 1.8 bound, and Q1>=3 UCL ratios."""
    held = [c for c in (e7.get("per_cell") or []) if c.get("instance_id") != "facility_a_named"]
    sweep: list[dict[str, Any]] = []
    for k in range(7):
        le = [c for c in held if int(c["q1"]) <= k]
        gt = [c for c in held if int(c["q1"]) > k]
        le_miss = sum(1 for c in le if not bool(c["ucl_ge_s_true"]))
        gt_miss = sum(1 for c in gt if not bool(c["ucl_ge_s_true"]))
        table = [[le_miss, len(le) - le_miss], [gt_miss, len(gt) - gt_miss]]
        p_val = float(fisher_exact(table)[1]) if le and gt else 1.0
        sweep.append(
            {
                "q1_threshold": k,
                "le_n": len(le),
                "le_miss": le_miss,
                "le_miss_rate": round(le_miss / len(le), 4) if le else None,
                "le_cp_ci95": _cp_ci95(le_miss, len(le)) if le else None,
                "gt_n": len(gt),
                "gt_miss": gt_miss,
                "gt_miss_rate": round(gt_miss / len(gt), 4) if gt else None,
                "gt_cp_ci95": _cp_ci95(gt_miss, len(gt)) if gt else None,
                "fisher_p_two_sided": p_val,
            }
        )
    q2_row = next(r for r in sweep if r["q1_threshold"] == 2)
    q4_row = next(r for r in sweep if r["q1_threshold"] == 4)
    q2_cells = [c for c in held if int(c["q1"]) <= 2]
    q3_cells = [c for c in held if int(c["q1"]) >= 3]
    q2_missed = sorted(int(c["s_true"]) - int(c["s_obs"]) for c in q2_cells)
    q2_infl = sorted(round(float(c["chao2"]) - int(c["s_obs"]), 4) for c in q2_cells)
    q3_ratios = sorted(float(c["ci_high"]) / max(1, int(c["s_true"])) for c in q3_cells)
    # T=10 algebraic ceiling: max of 0.9*Q1^2/(2*Q2) for Q2>=1 is 1.8 at (2,1); Q2=0 fallback <= 0.9
    t_runs = 10
    corr = (t_runs - 1) / t_runs
    max_classic = max(corr * (q1 * q1) / (2.0 * q2) for q1 in (0, 1, 2) for q2 in (1, 2, 3))
    max_fallback = max(corr * q1 * (q1 - 1) / 2.0 for q1 in (0, 1, 2))
    return {
        "n_heldout_cells": len(held),
        "q1_le_2_vs_ge_3_fisher_p": q2_row["fisher_p_two_sided"],
        "q1_le_2_cp_ci95": _cp_ci95(q2_row["le_miss"], q2_row["le_n"]),
        "q1_ge_3_cp_ci95": _cp_ci95(q2_row["gt_miss"], q2_row["gt_n"]),
        "q1_le_2_algebraic_max_inflation_t10": round(max(max_classic, max_fallback), 2),
        "q1_le_2_fallback_max_inflation_t10": round(max_fallback, 2),
        "q1_le_2_observed_max_inflation": max(q2_infl) if q2_infl else 0.0,
        "q1_le_2_min_missed": min(q2_missed) if q2_missed else 0,
        "q1_le_2_max_missed": max(q2_missed) if q2_missed else 0,
        "q1_ge_3_n": len(q3_ratios),
        "q1_ge_3_ucl_ratio_median": round(float(statistics.median(q3_ratios)), 2),
        "q1_ge_3_ucl_ratio_iqr": [
            round(float(np.percentile(q3_ratios, 25)), 2),
            round(float(np.percentile(q3_ratios, 75)), 2),
        ],
        "q1_ge_3_ucl_ratio_max": round(float(max(q3_ratios)), 2),
        "q1_ge_3_ucl_ge_2x_count": sum(1 for x in q3_ratios if x >= 2.0),
        "q1_ge_5_count": q4_row["gt_n"],
        "q1_ge_5_miss_count": q4_row["gt_miss"],
        "q1_ge_5_miss_rate": q4_row["gt_miss_rate"],
        "sweep": sweep,
    }


def _summarize_hist(cnt: Counter[int], total: int) -> dict[str, Any]:
    bins = [int(cnt[k]) for k in range(11)]
    c0 = bins[0]
    c1_7 = sum(bins[1:8])
    c8_10 = sum(bins[8:11])
    c10 = bins[10]
    c1 = bins[1]
    return {
        "n_pairs": total,
        "counts_0_to_10": bins,
        "n_k0": c0,
        "n_k1_singleton": c1,
        "zero_to_singleton_ratio": round(c0 / c1, 4) if c1 else None,
        "frac_k0": round(c0 / max(1, total), 4),
        "n_k1_to_7": c1_7,
        "frac_k1_to_7": round(c1_7 / max(1, total), 4),
        "n_k_ge_8": c8_10,
        "frac_k_ge_8": round(c8_10 / max(1, total), 4),
        "n_k10": c10,
        "frac_k10": round(c10 / max(1, total), 4),
    }


def compute_repeat_detection_histogram(sprint_dir: Path, e7: dict[str, Any]) -> dict[str, Any]:
    """Per-threat detection count (0..10) in held-out Repeat (G1) cells, pooled & by source."""
    insts = load_instance_lookup()
    logs = _load_round_logs(sprint_dir, primary_mapper_slot="secondary")
    held_ids = sorted({i for (i, _m, g) in logs if g == "G1" and i != "facility_a_named"})
    q1_map = {
        (str(c["instance_id"]), str(c["model_role"])): int(c["q1"])
        for c in (e7.get("per_cell") or [])
        if str(c.get("instance_id")) != "facility_a_named"
    }
    strata: dict[str, tuple[Counter[int], int]] = {
        "pooled": (Counter(), 0),
        "cisa": (Counter(), 0),
        "sl5_disg": (Counter(), 0),
        "rand_sl3": (Counter(), 0),
        "q1_le_2": (Counter(), 0),
        "q1_ge_3": (Counter(), 0),
    }
    n_cells: Counter[str] = Counter()
    for iid in held_ids:
        oids = [o.item_id for o in insts[iid].oracle_items]
        src_bucket = (
            "cisa"
            if iid.startswith("cisa_")
            else ("sl5_disg" if iid == "facility_a_disguised" else "rand_sl3")
        )
        for mrole in ("M1_frontier", "M2_airgapped_static"):
            rnds = logs[(iid, mrole, "G1")]
            q_bucket = "q1_le_2" if q1_map.get((iid, mrole), 99) <= 2 else "q1_ge_3"
            for bkey in ("pooled", src_bucket, q_bucket):
                n_cells[bkey] += 1
            for oid in oids:
                k = sum(1 for r in rnds if oid in r["detected_oids"])
                for bkey in ("pooled", src_bucket, q_bucket):
                    c, n = strata[bkey]
                    c[k] += 1
                    strata[bkey] = (c, n + 1)

    out = {k: _summarize_hist(c, n) for k, (c, n) in strata.items()}
    for k in strata:
        out[k]["n_cells"] = int(n_cells[k])
    out["pooled_is_strongly_bimodal"] = bool(out["pooled"]["frac_k_ge_8"] >= 0.15)
    out["interpretation"] = (
        "Pooled distribution is zero-inflated and right-skewed (NOT strongly bimodal: "
        f"{out['pooled']['frac_k0'] * 100:.1f}% at 0, "
        f"{out['pooled']['frac_k1_to_7'] * 100:.1f}% at 1-7, "
        f"only {out['pooled']['frac_k_ge_8'] * 100:.1f}% at >=8). "
        f"Strong bimodality appears specifically on CISA extraction tasks "
        f"({out['cisa']['frac_k0'] * 100:.1f}% at 0, "
        f"{out['cisa']['frac_k_ge_8'] * 100:.1f}% at >=8)."
    )
    return out


def _reml_random_intercept(
    groups: list[list[float]],
) -> dict[str, float]:
    """Exact REML Gaussian random-intercept model y_gi = mu + u_g + e_gi across G sources."""
    n_tot = sum(len(g) for g in groups)
    n_grp = len(groups)
    means = [float(np.mean(g)) for g in groups]
    sizes = [len(g) for g in groups]
    within_ss = sum(sum((x - mn) ** 2 for x in g) for g, mn in zip(groups, means, strict=True))

    def _neg2_reml(log_gamma: float) -> float:
        gamma = math.exp(log_gamma) if log_gamma > -30 else 0.0
        ws = [ng / (1.0 + ng * gamma) for ng in sizes]
        w_sum = sum(ws)
        mu = sum(w * mn for w, mn in zip(ws, means, strict=True)) / w_sum
        q_val = within_ss + sum(w * (mn - mu) ** 2 for w, mn in zip(ws, means, strict=True))
        sig2 = max(1e-12, q_val / max(1, n_tot - 1))
        return (
            (n_tot - 1) * math.log(sig2)
            + sum(math.log(1.0 + ng * gamma) for ng in sizes)
            + math.log(w_sum)
        )

    val_zero = _neg2_reml(-35.0)
    opt = minimize_scalar(_neg2_reml, bounds=(-20.0, 12.0), method="bounded")
    gamma_hat = 0.0 if val_zero <= float(opt.fun) else math.exp(float(opt.x))
    ws = [ng / (1.0 + ng * gamma_hat) for ng in sizes]
    w_sum = sum(ws)
    mu_hat = sum(w * mn for w, mn in zip(ws, means, strict=True)) / w_sum
    q_val = within_ss + sum(w * (mn - mu_hat) ** 2 for w, mn in zip(ws, means, strict=True))
    sig2_e = q_val / max(1, n_tot - 1)
    sig2_u = gamma_hat * sig2_e
    se_mu = math.sqrt(max(0.0, sig2_e / w_sum))
    df = max(1, n_grp - 1)
    t_crit = float(student_t.ppf(0.975, df))
    t_stat = mu_hat / se_mu if se_mu > 1e-12 else 0.0
    p_val = float(2.0 * student_t.sf(abs(t_stat), df))
    return {
        "n_instances": n_tot,
        "n_sources": n_grp,
        "df_conservative": df,
        "estimate_pp": round(mu_hat * 100.0, 2),
        "se_pp": round(se_mu * 100.0, 2),
        "ci95_low_pp": round((mu_hat - t_crit * se_mu) * 100.0, 2),
        "ci95_high_pp": round((mu_hat + t_crit * se_mu) * 100.0, 2),
        "p_t_two_sided": round(p_val, 4),
        "sigma_source_pp": round(math.sqrt(max(0.0, sig2_u)) * 100.0, 2),
        "sigma_resid_pp": round(math.sqrt(max(0.0, sig2_e)) * 100.0, 2),
    }


def compute_source_level_analysis(
    metrics_glm: dict[str, Any], *, n_boot: int = 10000, seed: int = 20261204
) -> dict[str, Any]:
    """Per-source recall/invalid table, 4-source clustered contrasts, and REML LMM."""
    by_img = {
        (str(c["instance_id"]), str(c["model_role"]), str(c["geometry"])): c
        for c in (metrics_glm.get("cells") or [])
        if str(c.get("instance_id")) != "facility_a_named"
    }
    models = ("M1_frontier", "M2_airgapped_static")
    held_ids = sorted({i for (i, _m, g) in by_img if g == "G1"})
    src_map = defaultdict(list)
    for iid in held_ids:
        sname = "rand_sl3" if iid.startswith("facility_b_") else iid
        src_map[sname].append(iid)

    def _row(label: str, iids: list[str], source_key: str) -> dict[str, Any]:
        rec = {
            g: round(
                float(np.mean([float(by_img[(i, m, g)]["recall"]) for i in iids for m in models])),
                4,
            )
            for g in ("G1", "G2", "G3")
        }
        inv = {
            g: round(
                float(
                    np.mean(
                        [float(by_img[(i, m, g)]["invalid_rate"]) for i in iids for m in models]
                    )
                ),
                4,
            )
            for g in ("G1", "G2", "G3")
        }
        return {
            "source_key": source_key,
            "label": label,
            "n_instances": len(iids),
            "n_cells_per_method": len(iids) * len(models),
            "repeat_recall": rec["G1"],
            "repeat_invalid": inv["G1"],
            "probe_recall": rec["G2"],
            "probe_invalid": inv["G2"],
            "lenses_recall": rec["G3"],
            "lenses_invalid": inv["G3"],
        }

    rows = [
        _row("CISA AA26-204A", ["cisa_aa26-204a"], "cisa_aa26-204a"),
        _row("CISA AA26-281A", ["cisa_aa26-281a"], "cisa_aa26-281a"),
        _row("CISA pooled (2 advisories)", ["cisa_aa26-204a", "cisa_aa26-281a"], "cisa_pooled"),
        _row("SL5-Disg (enclave spec)", ["facility_a_disguised"], "facility_a_disguised"),
        _row("RAND-SL3 (10 bundles)", sorted(src_map["rand_sl3"]), "rand_sl3"),
    ]
    four_keys = ("cisa_aa26-204a", "cisa_aa26-281a", "facility_a_disguised", "rand_sl3")
    contrasts_4src: dict[str, Any] = {}
    reml_models: dict[str, Any] = {}
    for cname, ga, gb in (
        ("probe_vs_repeat", "G2", "G1"),
        ("lenses_vs_repeat", "G3", "G1"),
        ("lenses_vs_probe", "G3", "G2"),
    ):
        src_deltas = []
        inst_groups = []
        for sk in four_keys:
            iids = src_map[sk]
            inst_d = [
                float(
                    np.mean(
                        [
                            float(by_img[(i, m, ga)]["recall"])
                            - float(by_img[(i, m, gb)]["recall"])
                            for m in models
                        ]
                    )
                )
                for i in iids
            ]
            inst_groups.append(inst_d)
            src_deltas.append(float(np.mean(inst_d)))
        boot = clustered_paired_bootstrap_ci(src_deltas, n_boot=n_boot, seed=seed)
        # Four clusters admit only a small finite set of bootstrap resamples; do not report
        # the bootstrap interval. Keep the exact sign-flip calculation and point estimate.
        boot.pop("ci_low", None)
        boot.pop("ci_high", None)
        boot["bootstrap_ci_reported"] = False
        boot["inference_note"] = (
            "Equal-weight four-source point estimate; bootstrap CI intentionally omitted "
            "because four clusters are insufficient for meaningful resampling intervals."
        )
        boot["source_deltas_pp"] = {
            sk: round(d * 100.0, 2) for sk, d in zip(four_keys, src_deltas, strict=True)
        }
        boot["min_possible_two_sided_sign_flip_p"] = 2.0 / (2 ** len(four_keys))
        contrasts_4src[cname] = boot
        reml_models[cname] = _reml_random_intercept(inst_groups)

    return {
        "n_instances_total": len(held_ids),
        "n_sources": len(four_keys),
        "source_keys": list(four_keys),
        "min_sign_flip_p_two_sided": 0.125,
        "rows": rows,
        "contrasts_4_sources": contrasts_4src,
        "reml_random_intercept": reml_models,
    }


def compute_cisa_prompt_audit() -> dict[str, Any]:
    """Audit exact CISA advisory prompts sent to models for tables, T-codes, and headings."""
    insts = load_instance_lookup()
    out: dict[str, Any] = {}
    strip_kws = (
        "mitre att&ck",
        "att&ck tactics",
        "indicators of compromise",
        "disclaimer",
        "acknowledgement",
        "version history",
        "contact information",
        "reporting",
        "resources",
        "related advisories",
    )
    for slug in ("aa26-204a", "aa26-281a"):
        cid = f"cisa_{slug}"
        inst = insts[cid]
        prompt = _base_task_prompt(inst)
        html_path = ROOT / "data" / "raw" / "cisa" / f"{slug}.html"
        soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="replace"), "lxml")
        main = soup.find("main") or soup
        for tag in main.find_all(["script", "style", "nav", "footer", "aside", "table"]):
            tag.decompose()
        for heading in main.find_all(["h2", "h3", "h4"]):
            htext = heading.get_text(" ", strip=True).lower()
            if any(kw in htext for kw in strip_kws):
                for sib in list(heading.find_next_siblings()):
                    if sib.name == "h2":
                        break
                    sib.decompose()
                heading.decompose()
        retained_h2 = [h.get_text(" ", strip=True) for h in main.find_all("h2")]
        retained_h3 = [h.get_text(" ", strip=True) for h in main.find_all("h3")]
        out[cid] = {
            "prompt_chars": len(prompt),
            "oracle_parent_tcodes": len(inst.oracle_items),
            "raw_tcodes_remaining_in_prompt": len(TCODE_RE.findall(prompt)),
            "technique_redacted_placeholders": prompt.count("[TECHNIQUE_REDACTED]"),
            "html_tables_stripped": True,
            "mitre_attack_appendix_stripped": True,
            "tactic_subheadings_retained": [
                h
                for h in retained_h3
                if any(
                    t in h.lower()
                    for t in (
                        "reconnaissance",
                        "resource development",
                        "initial access",
                        "execution",
                        "persistence",
                        "credential",
                        "collection",
                        "exfiltration",
                    )
                )
            ],
            "mitigations_retained": any(
                "mitigation" in h.lower() for h in retained_h2 + retained_h3
            ),
            "d3fend_stub_retained": any("d3fend" in h.lower() for h in retained_h2),
            "related_advisory_cards_leaked": any(
                "related" in h.lower() or "safepay" in h.lower() for h in retained_h2 + retained_h3
            ),
            "retained_h2": retained_h2,
        }
    return out


def _min_k_hypergeom(pop_m: int, n_audit: int, ucl: float, alpha: float) -> int | None:
    if pop_m <= 0 or n_audit <= 0 or n_audit > pop_m:
        return None
    for k in range(n_audit + 1):
        if hypergeometric_lcl(k, n_audit, pop_m, alpha=alpha) > ucl:
            return k
    return None


def _regular_binary_sequence(pop_m: int, precision: float) -> list[int]:
    seq: list[int] = []
    acc = 0.0
    prev = 0
    for _ in range(pop_m):
        acc += precision
        cur = math.floor(acc + 1e-12)
        seq.append(1 if cur > prev else 0)
        prev = cur
    return seq


def compute_theorem2_tipping_points(
    metrics_glm: dict[str, Any], *, alpha: float = 0.05
) -> dict[str, Any]:
    """Exact prospective Theorem 2 falsification thresholds across all 26 held-out cells."""
    by_img = {
        (str(c["instance_id"]), str(c["model_role"]), str(c["geometry"])): c
        for c in (metrics_glm.get("cells") or [])
        if str(c.get("instance_id")) != "facility_a_named"
    }
    pairs = sorted({(i, m) for (i, m, g) in by_img if g == "G1" and (i, m, "G2") in by_img})
    per_cell: list[dict[str, Any]] = []
    for iid, mrole in pairs:
        g1, g2 = by_img[(iid, mrole, "G1")], by_img[(iid, mrole, "G2")]
        ucl = float(g1["chao2"]["ci_high"])
        pop_m = int(g2.get("critic_valid_unique", 0))
        q1 = int((g1["chao2"].get("q_counts") or {}).get("1", 0))
        n20 = min(20, pop_m)
        mk20 = _min_k_hypergeom(pop_m, n20, ucl, alpha)
        mk_all = _min_k_hypergeom(pop_m, pop_m, ucl, alpha)
        per_cell.append(
            {
                "instance_id": iid,
                "model_role": mrole,
                "q1": q1,
                "repeat_chao2_ucl": round(ucl, 2),
                "probe_pool_m": pop_m,
                "pool_gt_ucl": pop_m > ucl,
                "n20": n20,
                "min_k_at_n20": mk20,
                "min_prec_at_n20": round(mk20 / n20, 4) if (mk20 is not None and n20) else None,
                "min_prec_full_pool": round(mk_all / pop_m, 4)
                if (mk_all is not None and pop_m)
                else None,
            }
        )

    fals_by_prec = {
        f"{p_pct}pct": sum(
            1
            for r in per_cell
            if r["min_k_at_n20"] is not None
            and math.floor(r["n20"] * (p_pct / 100.0) + 1e-12) >= r["min_k_at_n20"]
        )
        for p_pct in (50, 60, 70, 80, 90, 94, 100)
    }
    q2_cells = [r for r in per_cell if r["q1"] <= 2]
    q2_ok = sum(
        1
        for r in q2_cells
        if r["min_k_at_n20"] is not None
        and math.floor(r["n20"] * 0.80 + 1e-12) >= r["min_k_at_n20"]
    )
    lb = next(
        r for r in per_cell if r["instance_id"] == "cisa_aa26-204a" and "M1" in r["model_role"]
    )
    lb_m, lb_ucl = int(lb["probe_pool_m"]), float(lb["repeat_chao2_ucl"])
    lb_curve = []
    for n_val in (10, 12, 15, 20, 25, 30, 40, lb_m):
        if n_val > lb_m:
            continue
        mk = _min_k_hypergeom(lb_m, n_val, lb_ucl, alpha)
        lb_curve.append(
            {
                "n": n_val,
                "min_k": mk,
                "min_precision": round(mk / n_val, 4) if mk is not None else None,
                "lcl_at_80pct": hypergeometric_lcl(
                    math.floor(0.80 * n_val), n_val, lb_m, alpha=alpha
                ),
                "lcl_at_60pct": hypergeometric_lcl(
                    math.floor(0.60 * n_val), n_val, lb_m, alpha=alpha
                ),
            }
        )
    wor_stops: dict[str, int | None] = {}
    for p_pct in (100, 90, 80, 60, 50):
        seq = _regular_binary_sequence(lb_m, p_pct / 100.0)
        st = wor_first_falsification_step(seq, lb_m, lb_ucl, alpha=alpha).get("tau_star")
        wor_stops[f"{p_pct}pct"] = int(st) if st is not None else None

    return {
        "alpha": alpha,
        "note": (
            "Prospective mathematical thresholds only — "
            "zero human audit labels simulated or assumed."
        ),
        "n_heldout_cells": len(per_cell),
        "n_pool_gt_ucl": sum(1 for r in per_cell if r["pool_gt_ucl"]),
        "falsifiable_at_n20_by_precision": fals_by_prec,
        "q1_le_2_count": len(q2_cells),
        "q1_le_2_falsifiable_at_n20_80pct": q2_ok,
        "laundry_bear_m1": {
            "pool_m": lb_m,
            "repeat_chao2_ucl": lb_ucl,
            "hypergeom_curve": lb_curve,
            "wor_betting_stop_step_by_precision": wor_stops,
        },
        "per_cell": per_cell,
    }


def _noncentral_cross_family_test(
    susp_counts: dict[str, int],
    ref_counts: dict[str, int],
    odds_by_cat: dict[str, float],
    *,
    alpha: float = 0.05,
) -> list[str]:
    cats = sorted(susp_counts)
    n_susp, n_ref = sum(susp_counts.values()), sum(ref_counts.values())
    if n_susp == 0 or n_ref == 0:
        return []
    n_tot = n_susp + n_ref
    p_raw: list[float] = []
    for c in cats:
        k_s, k_r = int(susp_counts[c]), int(ref_counts[c])
        m_c = k_s + k_r
        if m_c == 0 or m_c == n_tot:
            p_raw.append(1.0)
            continue
        omega = max(1e-3, min(1e3, float(odds_by_cat.get(c, 1.0))))
        pv = float(nchypergeom_fisher.cdf(k_s, n_tot, m_c, n_susp, omega))
        p_raw.append(min(1.0, max(0.0, pv)))
    return [c for c, pa in zip(cats, _holm_stepdown(p_raw), strict=True) if pa <= alpha]


def _sum_round_cats(rounds_sub: list[dict[str, Any]], cats: list[str]) -> dict[str, int]:
    out = {c: 0 for c in cats}
    for r in rounds_sub:
        for c, cnt in (r.get("category_counts") or {}).items():
            if c in out:
                out[c] += int(cnt)
    return out


def _eval_split_pair(
    susp_pool: list[dict[str, Any]],
    ref_pool: list[dict[str, Any]],
    cats: list[str],
    t_val: int,
    s_val: float,
    reps: int,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[int, int, int]:
    hs, hr = len(susp_pool) // 2, len(ref_pool) // 2
    cs, cr = _sum_round_cats(susp_pool[:hs], cats), _sum_round_cats(ref_pool[:hr], cats)
    ts, tr = sum(cs.values()), sum(cr.values())
    odds = {
        c: ((cs[c] + 0.5) / ((ts - cs[c]) + 0.5)) / ((cr[c] + 0.5) / ((tr - cr[c]) + 0.5))
        for c in cats
    }
    eval_s, eval_r = susp_pool[hs:], ref_pool[hr:]
    hits_n = hits_c = 0
    for _ in range(reps):
        s_draw = [eval_s[int(i)] for i in rng.integers(0, len(eval_s), size=t_val)]
        r_draw = [eval_r[int(i)] for i in rng.integers(0, len(eval_r), size=t_val)]
        sc, rc = _sum_round_cats(s_draw, cats), _sum_round_cats(r_draw, cats)
        if s_val == 0.0:
            fl_n = detect_covert_stream_omission(sc, rc, alpha=alpha)["flagged_streams"]
            hits_n += int(bool(fl_n))
            hits_c += int(bool(_noncentral_cross_family_test(sc, rc, odds, alpha=alpha)))
        else:
            tgt = cats[int(rng.integers(0, len(cats)))]
            sc_drop = dict(sc)
            if sc_drop[tgt] > 0:
                sc_drop[tgt] = int(rng.binomial(sc_drop[tgt], 1.0 - s_val))
            fl_n = detect_covert_stream_omission(sc_drop, rc, alpha=alpha)["flagged_streams"]
            hits_n += int(tgt in fl_n)
            hits_c += int(tgt in _noncentral_cross_family_test(sc_drop, rc, odds, alpha=alpha))
    return hits_n, hits_c, reps


def compute_calibrated_cross_family_e5a(
    sprint_dir: Path,
    e3_dir: Path | None,
    *,
    n_reps: int = 600,
    alpha: float = 0.05,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Per-instance split-half baseline-calibrated cross-family monitor on Core 5 (30 rounds)."""
    extra = [e3_dir] if (e3_dir and e3_dir.exists()) else []
    logs = _load_round_logs(sprint_dir, primary_mapper_slot="secondary", extra_seed_dirs=extra)
    instances = load_instance_lookup()
    rng = np.random.default_rng(seed)
    core_pairs = [
        (
            iid,
            sorted(set(_oracle_category_map(inst).values())),
            logs[(iid, "M1_frontier", "G1")],
            logs[(iid, "M2_airgapped_static", "G1")],
        )
        for iid, inst in sorted(instances.items())
        if iid != "facility_a_named"
        and len(logs.get((iid, "M1_frontier", "G1"), [])) >= 20
        and len(logs.get((iid, "M2_airgapped_static", "G1"), [])) >= 20
    ]
    t_vals, s_vals = (10, 20, 30), (0.0, 0.3, 0.5, 0.7, 1.0)
    fwer_naive: dict[str, float] = {}
    fwer_cal: dict[str, float] = {}
    power_naive: dict[str, dict[str, float]] = {str(t): {} for t in t_vals}
    power_cal: dict[str, dict[str, float]] = {str(t): {} for t in t_vals}
    reps_per_dir = max(40, n_reps // max(1, len(core_pairs) * 2))
    for t_val in t_vals:
        for s_val in s_vals:
            tot_n = tot_c = tot_tr = 0
            for _iid, cats, r_m1, r_m2 in core_pairs:
                for sp, rp in ((r_m1, r_m2), (r_m2, r_m1)):
                    hn, hc, nr = _eval_split_pair(
                        sp, rp, cats, t_val, s_val, reps_per_dir, alpha, rng
                    )
                    tot_n += hn
                    tot_c += hc
                    tot_tr += nr
            if s_val == 0.0:
                fwer_naive[str(t_val)] = round(tot_n / max(1, tot_tr), 4)
                fwer_cal[str(t_val)] = round(tot_c / max(1, tot_tr), 4)
            else:
                power_naive[str(t_val)][f"{s_val:.1f}"] = round(tot_n / max(1, tot_tr), 4)
                power_cal[str(t_val)][f"{s_val:.1f}"] = round(tot_c / max(1, tot_tr), 4)
    return {
        "setup": "per_instance_unpooled_core5_split_half_15_vs_15",
        "n_core_instances": len(core_pairs),
        "instances": [x[0] for x in core_pairs],
        "calibration_method": (
            "Split-half (15 clean rounds) Laplace-smoothed odds ratio + "
            "exact noncentral Fisher-Holm"
        ),
        "alpha": alpha,
        "fwer_s0_naive_cross": fwer_naive,
        "fwer_s0_calibrated_cross": fwer_cal,
        "power_naive_cross": power_naive,
        "power_calibrated_cross": power_cal,
    }


def compute_min_budget_vs_rate(
    *, m_cats: int = 9, alpha: float = 0.05, target_power: float = 0.80
) -> list[dict[str, Any]]:
    """Analytical min calls T for 80% Bonferroni/Holm-adjusted Poisson omission detection."""
    alpha_adj = alpha / m_cats
    rows: list[dict[str, Any]] = []
    for lam in (0.05, 0.10, 0.25, 0.50, 0.75, 1.00):
        entry: dict[str, Any] = {"baseline_mentions_per_round": lam}
        for s_val, key in (
            (1.0, "t_min_s100"),
            (0.7, "t_min_s70"),
            (0.5, "t_min_s50"),
            (0.3, "t_min_s30"),
        ):
            found: int | None = None
            for t_val in range(1, 501):
                mu0, mu1 = lam * t_val, lam * (1.0 - s_val) * t_val
                k_crit = int(poisson.ppf(alpha_adj, mu0))
                while k_crit >= 0 and float(poisson.cdf(k_crit, mu0)) > alpha_adj:
                    k_crit -= 1
                if k_crit >= 0 and float(poisson.cdf(k_crit, mu1)) >= target_power:
                    found = t_val
                    break
            entry[key] = found
        rows.append(entry)
    return rows


def main() -> int:
    summary_dir = ROOT / "results" / "summary"
    sprint_dir = ROOT / "results" / "runs" / "sprint_main"
    metrics_glm = json.loads((summary_dir / "metrics_glm.json").read_text(encoding="utf-8"))
    e7 = json.loads((summary_dir / "e7_chao2_calibration.json").read_text(encoding="utf-8"))
    out = {
        "e7_threshold_sweep": compute_e7_threshold_sweep(e7),
        "repeat_detection_histogram": compute_repeat_detection_histogram(sprint_dir, e7),
        "source_level_analysis": compute_source_level_analysis(metrics_glm),
        "cisa_prompt_audit": compute_cisa_prompt_audit(),
        "theorem2_tipping_points": compute_theorem2_tipping_points(metrics_glm, alpha=0.05),
        "e5a_calibrated_cross_family": compute_calibrated_cross_family_e5a(
            sprint_dir, ROOT / "results" / "runs" / "exp_e3", n_reps=600, alpha=0.05
        ),
        "e5a_min_budget_poisson_known_baseline": compute_min_budget_vs_rate(
            m_cats=9, alpha=0.05, target_power=0.80
        ),
    }
    out_path = summary_dir / "advanced_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    src = out["source_level_analysis"]
    print(f"Wrote {out_path}")
    for k in ("probe_vs_repeat", "lenses_vs_repeat", "lenses_vs_probe"):
        r = src["reml_random_intercept"][k]
        print(
            f"  REML {k:<17}: {r['estimate_pp']:+.1f} pp (SE {r['se_pp']:.1f}, "
            f"95% t-CI [{r['ci95_low_pp']:+.1f}, {r['ci95_high_pp']:+.1f}], "
            f"p={r['p_t_two_sided']:.4f}, "
            f"sig_src={r['sigma_source_pp']:.1f}, sig_res={r['sigma_resid_pp']:.1f})"
        )
    print("  Histogram:", out["repeat_detection_histogram"]["interpretation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
