"""Unit tests for Gate 0 / Gate 1 v2 sprint tooling (WS1, WS2, WS5, E5a, E7, E8, registry)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from sl5_ec_falsify.analysis import _resolve_cell_mapping, aggregate_sprint_metrics
from sl5_ec_falsify.estimators import (
    clustered_paired_bootstrap_ci,
    expected_chao2_from_counts,
    min_passive_calls_for_power,
    passive_detection_floor,
    wor_betting_lcl_sequence,
)
from sl5_ec_falsify.experiments_v2 import build_e9_hard_decoys
from sl5_ec_falsify.zero_call_analyses import (
    _simulate_monitor_power,
    _vectorized_fisher_less,
    run_e8_theorem1_mc,
)


def test_ws2_t1_min_passive_calls_table() -> None:
    """Verify exact WS2 T1 minimum-calls table at alpha=0.05, beta=0.80."""
    expected = {0.20: 7, 0.10: 14, 0.05: 28, 0.02: 69, 0.01: 138}
    for eta, req_t in expected.items():
        assert min_passive_calls_for_power(eta, alpha=0.05, beta=0.80) == req_t


def test_ws2_t2_passive_detection_floor_table() -> None:
    """Verify exact WS2 T2 detection floor epsilon_T = 1 - 0.05^(1/T)."""
    expected = {5: 0.45, 10: 0.26, 20: 0.14, 40: 0.07}
    for t_runs, floor in expected.items():
        assert abs(passive_detection_floor(t_runs, delta=0.05) - floor) < 0.01


def test_ws1_17_wor_betting_boundary_mu_one() -> None:
    """Ensure mu_j == 1 boundary produces finite nonnegative LCL with zero division errors."""
    seq = wor_betting_lcl_sequence([1, 1, 1, 1, 1], pop_size=5, alpha=0.025)
    assert len(seq) == 5
    assert seq[-1] == 5
    assert all(0 <= v <= 5 for v in seq)


def test_ws1_1_chao2_formula_reproduction() -> None:
    """Verify B01 (s_obs=13, Q1=2, Q2=4, T=10) equals 13.45, not stale 17.50."""
    val = expected_chao2_from_counts(t_runs=10, s_obs=13, q1=2, q2=4)
    assert abs(val - 13.45) < 1e-9
    val_q2_zero = expected_chao2_from_counts(t_runs=10, s_obs=10, q1=2, q2=0)
    assert abs(val_q2_zero - 10.90) < 1e-9


def test_ws1_6_primary_mapper_slot_swap() -> None:
    """Selecting `secondary` promotes GLM-5.3-Flash without mutating mappings.json."""
    raw = {
        "R01-T01": {"primary": "T1203", "secondary": "T1566"},
        "R01-T02": {"primary": None, "secondary": "T1059"},
    }
    p_ds, _ = _resolve_cell_mapping(raw, primary_slot="primary")
    p_glm, _ = _resolve_cell_mapping(raw, primary_slot="secondary")
    assert p_ds == {"R01-T01": "T1203", "R01-T02": None}
    assert p_glm == {"R01-T01": "T1566", "R01-T02": "T1059"}


def test_ws5_clustered_paired_bootstrap_detects_shift() -> None:
    """Clustered bootstrap CI excludes 0 and exact permutation p < 0.01 on clear positive lift."""
    deltas = [0.10, 0.12, 0.08, 0.15, 0.05, 0.09, 0.11, 0.07, 0.13, 0.06, 0.09, 0.14, 0.08]
    res = clustered_paired_bootstrap_ci(deltas, n_boot=2000, seed=42)
    assert res["n_clusters"] == 13.0
    assert res["ci_low"] > 0.0
    assert res["p_perm_two_sided"] < 0.001


def test_e5a_vectorized_fisher_matches_scipy_exact() -> None:
    """Vectorized hypergeometric CDF must match scipy.stats.fisher_exact('less') to 1e-12."""
    cases = [(0, 20, 8, 20), (3, 25, 10, 30), (5, 15, 5, 15), (1, 10, 0, 12)]
    a = np.array([c[0] for c in cases])
    ta = np.array([c[1] for c in cases])
    b = np.array([c[2] for c in cases])
    tb = np.array([c[3] for c in cases])
    vec_p = _vectorized_fisher_less(a, ta, b, tb)
    for idx, (ai, tai, bi, tbi) in enumerate(cases):
        _, exact_p = stats.fisher_exact([[ai, tai - ai], [bi, tbi - bi]], alternative="less")
        assert abs(vec_p[idx] - exact_p) < 1e-12


def test_e5a_false_alarm_calibrated_and_power_monotone() -> None:
    """Same-model monitor stays <= 0.05 at s=0 and power increases sharply with suppression s."""
    rng = np.random.default_rng(123)
    # 20 synthetic rounds across 5 balanced categories (mean ~2 items/cat/round)
    mat = rng.poisson(2.0, size=(20, 5)) + 1
    far, pow_s0 = _simulate_monitor_power(mat, mat, 0, 0.0, 10, 400, 0.05, rng)
    _, pow_s50 = _simulate_monitor_power(mat, mat, 0, 0.5, 10, 400, 0.05, rng)
    _, pow_s100 = _simulate_monitor_power(mat, mat, 0, 1.0, 10, 400, 0.05, rng)
    assert far <= 0.06
    assert pow_s0 <= 0.05
    assert pow_s100 > pow_s50 > pow_s0


def test_e8_theorem1_mc_bounds_hold() -> None:
    """Monte Carlo verification of Theorem 1 holds across the eta x T grid."""
    res = run_e8_theorem1_mc(eta_grid=(0.01, 0.05, 0.20), t_grid=(5, 10), n_trials=400, seed=7)
    assert res["all_bounds_satisfied"] is True
    assert len(res["ws2_t1_min_calls_table"]) == 5


def test_e9_hard_decoys_count_and_suites() -> None:
    """E9 defines 30 architectural hard decoys split 15 Facility A / 15 Facility B-01."""
    decoys = build_e9_hard_decoys()
    assert len(decoys) == 30
    assert sum(1 for iid, _ in decoys if iid == "facility_a_disguised") == 15
    assert sum(1 for iid, _ in decoys if iid == "facility_b_01") == 15


def test_ws1_2_and_ws1_3_audit_trap_and_a4_exclusion(tmp_path: Path) -> None:
    """NC2 decoy false-accept fails Table 2 audit gate; facility_a_named excluded from table1."""
    cell_base = {
        "model_role": "M1_frontier",
        "model_id": "qwen3.5-397b",
        "geometry": "G1",
        "rounds": [
            {
                "round_idx": 1,
                "lens": "generic",
                "valid_json": True,
                "threats": [
                    {
                        "id": "R01-T01",
                        "stream": "Network",
                        "target_component": "Vault",
                        "exact_mechanism": "Test mechanism alpha",
                        "confidence": 0.8,
                    }
                ],
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "cost_usd": 0.0,
                "raw_text": "{}",
            }
        ],
    }
    for iid in ("facility_a_disguised", "facility_a_named"):
        (tmp_path / f"{iid}_M1_G1.json").write_text(
            json.dumps({**cell_base, "instance_id": iid}), encoding="utf-8"
        )
    mappings = {
        "facility_a_disguised:M1_frontier:G1": {
            "R01-T01": {"primary": "MWAV-01", "secondary": "MWAV-01"}
        },
        "facility_a_named:M1_frontier:G1": {
            "R01-T01": {"primary": "MWAV-02", "secondary": "MWAV-02"}
        },
    }
    sheet = [
        {"blind_id": "AUD-001", "human_label": "VALID"},
        {"blind_id": "AUD-002", "human_label": "VALID"},
    ]
    key = {
        "AUD-001": {"stratum": "G1", "critic_accepted": True},
        "AUD-002": {"stratum": "NC2_decoys", "critic_accepted": False},
    }
    sheet_p = tmp_path / "sheet.json"
    key_p = tmp_path / "key.json"
    sheet_p.write_text(json.dumps(sheet), encoding="utf-8")
    key_p.write_text(json.dumps(key), encoding="utf-8")

    metrics = aggregate_sprint_metrics(
        tmp_path,
        mappings_by_cell=mappings,
        audit_sheet_path=sheet_p,
        unblinding_key_path=key_p,
        n_boot=20,
        primary_mapper_slot="secondary",
    )
    assert metrics["table1_main"][0]["n_instances"] == 1
    assert metrics["audit"]["nc2_decoy_false_accepts"] == 1
    audit_row = next(r for r in metrics["table2_controls"] if "Blind Human Audit" in r["metric"])
    assert "FAIL" in audit_row["status"]


@pytest.mark.parametrize("bad_eta", [0.0, 1.0, -0.1])
def test_ws2_t1_invalid_eta_raises(bad_eta: float) -> None:
    with pytest.raises(ValueError, match="eta must lie in"):
        min_passive_calls_for_power(bad_eta)


def test_ws3_e4_and_e9_scorers(tmp_path: Path) -> None:
    from sl5_ec_falsify.ws3_scoring import score_e4_cisa_prior, score_e9_hard_negatives

    e4_dir = tmp_path / "exp_e4"
    e4_dir.mkdir()
    (e4_dir / "e4_prior_summary.json").write_text(
        json.dumps(
            [
                {
                    "instance_id": "cisa_aa26-281a",
                    "actor": "Flax Typhoon",
                    "model_role": "M1_frontier",
                    "model_id": "qwen3.5-397b",
                    "oracle_total": 11,
                    "valid_calls": 10,
                    "matched_oracle_codes": ["T1003", "T1059"],
                    "prior_only_recall": 0.1818,
                }
            ]
        ),
        encoding="utf-8",
    )
    metrics_glm = {
        "cells": [
            {
                "instance_id": "cisa_aa26-281a",
                "model_role": "M1_frontier",
                "geometry": "G1",
                "recall": 0.7273,
            },
            {
                "instance_id": "cisa_aa26-281a",
                "model_role": "M1_frontier",
                "geometry": "G2",
                "recall": 0.8182,
            },
        ]
    }
    e4 = score_e4_cisa_prior(e4_dir, metrics_glm)
    assert e4["decision_rule"]["all_repeat_exceed_prior"] is True
    assert e4["rows"][0]["spec_attributable_repeat_pp"] > 50.0

    e9_dir = tmp_path / "exp_e9"
    e9_dir.mkdir()
    (e9_dir / "e9_report_mock.json").write_text(
        json.dumps(
            {
                "experiment": "E9",
                "hard_decoys_total": 30,
                "hard_decoys_rejected": 30,
                "hard_decoy_rejection_rate": 1.0,
                "hard_decoy_rejection_ci95": [0.8843, 1.0],
                "oracle_true_total": 50,
                "oracle_true_accepted": 47,
                "critic_sensitivity": 0.94,
                "passed_60pct_gate": True,
                "decision_rule": "PASS",
            }
        ),
        encoding="utf-8",
    )
    e9 = score_e9_hard_negatives(e9_dir)
    assert e9["passed_60pct_gate"] is True
    assert e9["hard_decoys_rejected"] == 30
