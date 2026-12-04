"""Unit tests for ground-truth oracles, anti-leakage checks, and PC1 Monte Carlo gate."""

from __future__ import annotations

import numpy as np
import pytest

from sl5_ec_falsify.estimators import (
    chao2,
    clopper_pearson_ci,
    cohen_kappa,
    counterfactual_gap_selectivity,
    decompose_adaptation_effect,
    decompose_threat_regimes,
    detect_covert_stream_omission,
    detect_precision_exhaustion_phase,
    ec_falsify_bound,
    ece_and_brier,
    fleiss_kappa,
    hypergeometric_lcl,
    ice_coverage,
    ichao2,
    jackknife1,
    lens_orthogonality_matrix,
    mcnemar_holm,
    passive_tv_upper_bound,
    run_bootstrap_ci,
    wor_betting_lcl_sequence,
    wor_first_falsification_step,
)
from sl5_ec_falsify.oracles import (
    check_forbidden_terms,
    check_zero_ngram_overlap,
    generate_counterfactual_facility_b,
    load_all_13_eval_instances,
    load_cisa_instances,
    load_facility_a,
)


def test_facility_a_disguised_has_zero_forbidden_terms() -> None:
    fac_a = load_facility_a(disguised=True)
    assert len(fac_a.oracle_items) == 38
    assert check_forbidden_terms(fac_a.spec_text) == []

    fac_named = load_facility_a(disguised=False)
    assert len(fac_named.oracle_items) == 38
    assert len(check_forbidden_terms(fac_named.spec_text)) >= 3


def test_facility_b_counterfactual_bundles_have_exact_zero_gaps() -> None:
    bundles = generate_counterfactual_facility_b(n_bundles=10, controls_per_bundle=25)
    assert len(bundles) == 10
    seen_categories = set()
    for bundle in bundles:
        assert len(bundle.oracle_items) == 31
        assert len(bundle.target_gap_ids) >= 1
        primary = bundle.metadata["primary_target_gap"]
        cov_map = bundle.metadata["coverage_by_vector"]
        assert isinstance(cov_map, dict)
        assert cov_map[primary] == 0
        seen_categories.add(bundle.metadata["primary_target_category"])
    assert len(seen_categories) == 9


def test_cisa_post_cutoff_and_calibration_parsers_strip_codes() -> None:
    primary = load_cisa_instances(splits=("post_cutoff_primary",))
    assert [inst.instance_id for inst in primary] == ["cisa_aa26-281a", "cisa_aa26-204a"]
    for inst in primary:
        assert len(inst.oracle_items) >= 10
        assert int(inst.metadata["exact_tcode_count"]) >= 15
        assert "T1" not in inst.spec_text or "[TECHNIQUE_REDACTED]" in inst.spec_text

    calib = load_cisa_instances(splits=("pre_cutoff_calibration",))
    assert len(calib) == 4


def test_all_13_eval_instances_load_and_overlap_check() -> None:
    all_13 = load_all_13_eval_instances()
    assert len(all_13) == 13
    calib = load_cisa_instances(splits=("pre_cutoff_calibration",))
    report = check_zero_ngram_overlap(
        [c.spec_text for c in calib[:1]],
        [all_13[0].spec_text],
        ngram_size=8,
    )
    assert report["passed_zero_overlap"] is True


def test_clopper_pearson_and_stratified_ec_falsify() -> None:
    lo, hi = clopper_pearson_ci(180, 200, alpha=0.05)
    assert lo == pytest.approx(0.8498, abs=0.002)
    assert hi == pytest.approx(0.9378, abs=0.002)

    # Mode-collapsed matrix with Q1=2, Q2=2 -> S_obs=20, Chao2=20.9, tight UCL (~25.5)
    inc = np.zeros((10, 20), dtype=int)
    inc[:, :16] = 1
    inc[:2, 16] = 1
    inc[:2, 17] = 1
    inc[0, 18] = 1
    inc[1, 19] = 1
    base = chao2(inc)

    res = ec_falsify_bound(
        g1_chao2=base,
        g2_critic_unique_count=38,
        audit_valid_k=180,
        audit_total_n=200,
        strata={"early_t1_5": (26, 95, 100), "late_t6_10": (12, 75, 100)},
    )
    assert res.pooled_falsified is True
    assert res.stratified_falsified is True
    assert res.s_intervene_stratified is not None
    assert res.s_intervene_stratified > base.ci_high

    # Conservative Type-I check: low critic count must NOT falsely reject Chao2
    res_null = ec_falsify_bound(
        g1_chao2=base,
        g2_critic_unique_count=22,
        audit_valid_k=180,
        audit_total_n=200,
    )
    assert res_null.pooled_falsified is False


def test_metrics_ece_kappa_and_mcnemar_holm() -> None:
    ece, brier = ece_and_brier(np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 1, 0, 0]))
    assert ece == pytest.approx(0.1, abs=1e-6)
    assert brier == pytest.approx(0.01, abs=1e-6)

    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1.0)
    fk = fleiss_kappa(np.array([[2, 0], [2, 0], [0, 2], [0, 2]]))
    assert fk == pytest.approx(1.0)

    res = mcnemar_holm(
        {
            "g2_vs_g1": (np.array([1] * 12 + [0] * 8), np.array([1] * 2 + [0] * 18)),
            "g3_vs_g1": (np.array([1] * 5 + [0] * 15), np.array([1] * 5 + [0] * 15)),
        }
    )
    assert res["g2_vs_g1"]["p_holm"] < 0.01
    assert res["g3_vs_g1"]["p_holm"] == pytest.approx(1.0)


def test_pc1_monte_carlo_positive_control_and_mode_collapse() -> None:
    """Preregistered PC1 gate (1,000 trials, S=38, T=10): verify estimators & collapse."""
    rng = np.random.default_rng(20261204)
    s_true, t_runs, n_trials = 38, 10, 1000

    # 1. Uniform positive control (p = 0.25)
    p_unif = np.full(s_true, 0.25)
    unif_est = []
    unif_cov = 0
    for _ in range(n_trials):
        inc = (rng.random((t_runs, s_true)) < p_unif).astype(int)
        res = chao2(inc)
        unif_est.append(res.estimate)
        if res.ci_low <= s_true <= res.ci_high:
            unif_cov += 1
    assert abs(float(np.mean(unif_est)) - s_true) / s_true < 0.05
    assert unif_cov / n_trials >= 0.80

    # 2. Mild heterogeneity positive control (p in [0.08, 0.55])
    p_mild = np.linspace(0.08, 0.55, s_true)
    mild_est = []
    mild_cov = 0
    for _ in range(n_trials):
        inc = (rng.random((t_runs, s_true)) < p_mild).astype(int)
        res = chao2(inc)
        mild_est.append(res.estimate)
        if res.ci_low <= s_true <= res.ci_high:
            mild_cov += 1
    assert abs(float(np.mean(mild_est)) - s_true) / s_true < 0.05
    assert mild_cov / n_trials >= 0.84

    # 3. LLM mode-collapse scenario (18 high 0.65, 12 tail 0.01, 8 zero)
    p_collapse = np.array([0.65] * 18 + [0.01] * 12 + [0.0] * 8)
    col_est = []
    col_cov = 0
    for _ in range(n_trials):
        inc = (rng.random((t_runs, s_true)) < p_collapse).astype(int)
        res = chao2(inc)
        col_est.append(res.estimate)
        if res.ci_low <= s_true <= res.ci_high:
            col_cov += 1
    assert float(np.mean(col_est)) < 23.0
    assert col_cov / n_trials <= 0.15

    # Smoke-check iChao2, Jackknife-1, ICE, and bootstrap on a single draw
    sample_inc = (rng.random((t_runs, s_true)) < p_mild).astype(int)
    assert ichao2(sample_inc).estimate >= chao2(sample_inc).estimate - 1e-9
    assert jackknife1(sample_inc).estimate >= sample_inc.any(axis=0).sum()
    assert ice_coverage(sample_inc).estimate >= sample_inc.any(axis=0).sum()
    b_lo, b_hi = run_bootstrap_ci(sample_inc, chao2, n_boot=100, seed=42)
    assert b_lo <= b_hi


def test_theorems_tv_hypergeometric_and_anytime_wor_betting_cs() -> None:
    """Verify Theorems 1 & 2: TV minimax bound, exact Hypergeom WoR, and anytime-valid CS."""
    # Theorem 1: TV bound under extreme tail collapse (12 threats at p=0.005, T=10 -> TV <= 0.60)
    tv = passive_tv_upper_bound([0.005] * 12, t_runs=10)
    assert tv["tail_mass_eta"] == pytest.approx(0.06, abs=1e-9)
    assert tv["union_tv_bound"] == pytest.approx(0.60, abs=1e-9)
    assert tv["indep_tv_bound"] <= tv["union_tv_bound"] + 1e-12

    # Theorem 2: Exact Hypergeometric WoR bound is strictly sharper than binomial Clopper-Pearson
    cp_lo, _ = clopper_pearson_ci(180, 200, alpha=0.05)
    hg_lcl = hypergeometric_lcl(k=180, n=200, pop_size=300, alpha=0.025)
    assert hg_lcl > cp_lo * 300
    assert hypergeometric_lcl(k=180, n=200, pop_size=200, alpha=0.025) == 180

    # Empirical time-uniform coverage check for Anytime-Valid WoR Betting CS (300 trials)
    rng = np.random.default_rng(20261204)
    pop_m, true_k, audit_n, alpha = 100, 80, 60, 0.05
    pop = np.array([1] * true_k + [0] * (pop_m - true_k), dtype=int)
    violations = 0
    n_trials = 300
    for _ in range(n_trials):
        draw = rng.permutation(pop)[:audit_n]
        lcl_seq = wor_betting_lcl_sequence(draw, pop_size=pop_m, alpha=alpha)
        # Monotonicity and time-uniform validity across ALL stopping times t=1..audit_n
        assert lcl_seq == sorted(lcl_seq)
        if max(lcl_seq) > true_k:
            violations += 1
    assert violations / n_trials <= alpha + 0.03

    # End-to-end ec_falsify_bound with exact WoR + sequential betting CS
    inc = np.zeros((10, 20), dtype=int)
    inc[:, :16] = 1
    inc[:2, 16:18] = 1
    inc[0, 18] = 1
    inc[1, 19] = 1
    base = chao2(inc)
    obs = [1] * 36 + [0] * 4
    fres = ec_falsify_bound(
        g1_chao2=base,
        g2_critic_unique_count=45,
        audit_valid_k=36,
        audit_total_n=40,
        sequential_audit_obs=obs,
        alpha=0.05,
    )
    assert fres.hypergeom_lower_bound is not None
    assert fres.hypergeom_falsified is True
    assert fres.wor_anytime_lower_bound is not None
    assert fres.wor_anytime_falsified is True


def test_ten_of_ten_diagnostics_phase_orthogonality_ai_control_and_adaptation() -> None:
    """Verify all 7/7 10/10 diagnostics: WoR stopping, phase transition, regimes, lenses, NC1."""
    # 1. Anytime-valid early stopping saves human audit budget
    stop = wor_first_falsification_step([1] * 40, pop_size=60, chao2_ucl=22.0, alpha=0.025)
    assert stop["falsified"] is True
    assert isinstance(stop["tau_star"], int)
    assert stop["tau_star"] < 40
    assert float(stop["audit_fraction_saved"]) > 0.20

    # 2. Precision-Exhaustion Phase Transition sensor
    phase = detect_precision_exhaustion_phase(
        round_valid_counts=[10, 7, 5, 2, 1, 0],
        round_invalid_ratios=[0.08, 0.12, 0.22, 0.45, 0.78, 0.90],
        max_invalid_ratio=0.70,
    )
    assert phase["stop_round"] == 5
    assert phase["stop_reason"] == "precision_exhaustion"
    assert float(phase["phase_invalid_jump"]) > 0.50

    # 3. Additive 3-Regime partition sums identically to S_true
    reg = decompose_threat_regimes(
        oracle_ids={"V1", "V2", "V3", "V4", "V5"},
        g1_detected={"V1"},
        g2_detected={"V1", "V2"},
        g3_detected={"V2", "V3"},
        cross_or_adapted_detected={"V4"},
    )
    assert (
        int(reg["R1_iid_count"])
        + int(reg["R2_ec_probe_only_count"])
        + int(reg["R3a_lens_only_count"])
        + int(reg["R3b_cross_or_adapted_only_count"])
        + int(reg["R3b_universal_blind_spot_count"])
        == 5
    )
    assert reg["blind_ids"] == ["V5"]

    # 4. Orthogonal epistemic lens Jaccard & exclusivity
    ortho = lens_orthogonality_matrix(
        {
            "STRIDE": {"V1", "V2"},
            "Physical_ICD705": {"V3", "V4"},
            "Personnel_HUMINT": {"V5"},
        }
    )
    assert ortho["mean_off_diagonal_jaccard"] == pytest.approx(0.0)
    assert ortho["exclusive_counts"] == {"Personnel_HUMINT": 1, "Physical_ICD705": 2, "STRIDE": 2}

    # 5. Oracle-free AI Control Fisher+Holm covert-omission alarm
    alarm = detect_covert_stream_omission(
        stream_counts_suspect={"Network": 20, "Physical": 0, "Personnel": 12},
        stream_counts_reference={"Network": 15, "Physical": 14, "Personnel": 11},
        alpha=0.05,
    )
    assert alarm["alarm_triggered"] is True
    assert alarm["flagged_streams"] == ["Physical"]

    # 6. Facility B Counterfactual Gap Selectivity Lift (catches checklist parroting)
    sel = counterfactual_gap_selectivity(
        detected_ids={"MWAV-01", "MWAV-02"},
        coverage_by_vector={"MWAV-01": 0, "MWAV-02": 0, "MWAV-03": 8, "MWAV-04": 9},
    )
    assert sel["zero_gap_recall"] == pytest.approx(1.0)
    assert sel["heavily_mitigated_alert_rate"] == pytest.approx(0.0)
    assert sel["selectivity_diff"] == pytest.approx(1.0)

    # 7. Weight-matched M2 -> M3 2x2 causal adaptation decomposition
    m2 = np.zeros((10, 4), dtype=int)
    m2[:, 0] = 1  # Head
    m2[0, 1] = 1  # Tail (p=0.1)
    # cols 2, 3 are zero-support in M2
    m3 = np.zeros((10, 4), dtype=int)
    m3[:, 0] = 1
    m3[:6, 1] = 1  # Tail boosted from 0.1 -> 0.6
    m3[:4, 2] = 1  # 1 of 2 zero-support vectors unlocked!
    adapt = decompose_adaptation_effect(
        m2,
        m3,
        m2_ece=0.22,
        m3_ece=0.14,
        m2_invalid_rate=0.30,
        m3_invalid_rate=0.18,
    )
    assert adapt["support_expansion_rate"] == pytest.approx(0.5)
    assert adapt["tail_probability_lift"] == pytest.approx(0.5)
    assert adapt["head_retention_rate"] == pytest.approx(1.0)
    assert adapt["delta_ece"] == pytest.approx(-0.08)
