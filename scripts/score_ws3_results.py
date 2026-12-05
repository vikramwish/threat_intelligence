"""Zero-API-call aggregator & decision-rule scorecard for all six WS3 live experiments.

Recovers disambiguated `exp_e3` seed2/seed3 mappings from local disk cache (if needed),
scores `E1`, `E2`, `E3`, `E4`, `E5b`, and `E9` into `results/summary/e*.json`, and
refreshes `results/registry.json`, `paper/numbers.tex`, and `paper/tables/table1_flagship.tex`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from recover_e3_seeded_mappings import recover_e3_seeded_mappings

from sl5_ec_falsify.registry import ROOT, build_registry
from sl5_ec_falsify.ws3_scoring import (
    score_e1_passive_baselines,
    score_e2_probe_ablation,
    score_e3_multi_seed,
    score_e4_cisa_prior,
    score_e5b_prompted_suppression,
    score_e5c_adaptive_evasion,
    score_e9_hard_negatives,
)


def _fmt_contrast(c: dict) -> str:
    return (
        f"{c['mean'] * 100.0:+.1f} pp "
        f"[{c['ci_low'] * 100.0:+.1f}, {c['ci_high'] * 100.0:+.1f}] "
        f"(p_perm={c['p_perm_two_sided']:.4f})"
    )


def _run_e1(runs_dir: Path, summary_dir: Path, metrics_glm: dict) -> None:
    e1_dir = runs_dir / "exp_e1"
    if not e1_dir.exists():
        return
    e1 = score_e1_passive_baselines(e1_dir, metrics_glm)
    (summary_dir / "e1_passive_baselines.json").write_text(
        json.dumps(e1, indent=2), encoding="utf-8"
    )
    arms = e1["arms"]
    print("\n[E1] Strong Passive Baselines (13 held-out instances, GLM primary mapper):")
    for key, lbl in (
        ("G1", "Repeat (T=0.7)"),
        ("Repeat_hot", "Repeat-hot (T=1.0)"),
        ("Repeat_VS", "Repeat-VS (tail)"),
        ("Repeat_tok", "Repeat-tok (matched)"),
        ("G2", "Probe"),
        ("G3", "Lenses"),
    ):
        a = arms.get(key) or {}
        print(
            f"  {lbl:<22} | mean={a.get('mean_recall', 0) * 100:5.1f}% | "
            f"M1={a.get('by_model', {}).get('M1_frontier', 0) * 100:5.1f}% | "
            f"M2={a.get('by_model', {}).get('M2_airgapped_static', 0) * 100:5.1f}% | "
            f"calls={a.get('mean_calls', 0):4.1f} | inv={a.get('mean_invalid_rate', 0) * 100:4.1f}%"
        )
    print(f"  Best passive arm        : {e1['best_passive_arm']}")
    print(f"  Probe - Best passive    : {_fmt_contrast(e1['contrasts']['probe_vs_best_passive'])}")
    print(f"  Probe - Repeat_tok      : {_fmt_contrast(e1['contrasts']['probe_vs_repeat_tok'])}")
    print(f"  Probe - Repeat_VS       : {_fmt_contrast(e1['contrasts']['probe_vs_repeat_vs'])}")
    print(f"  Decision Rule           : {e1['decision_rule']['verdict']}")


def _run_e2(runs_dir: Path, summary_dir: Path, metrics_glm: dict) -> None:
    e2_dir = runs_dir / "exp_e2"
    if not e2_dir.exists():
        return
    e2 = score_e2_probe_ablation(e2_dir, metrics_glm)
    (summary_dir / "e2_probe_ablation.json").write_text(json.dumps(e2, indent=2), encoding="utf-8")
    arms = e2["arms"]
    print("\n[E2] Probe Ablations (Core 5 instances, GLM primary mapper):")
    for key, lbl in (
        ("G1", "Repeat (Core 5)"),
        ("G2", "Probe-full"),
        ("Probe_noexcl", "Probe-noexcl"),
        ("Probe_randexcl", "Probe-randexcl"),
        ("G3", "Lenses (Core 5)"),
    ):
        a = arms.get(key) or {}
        print(
            f"  {lbl:<18} | mean={a.get('mean_recall', 0) * 100:5.1f}% | "
            f"M1={a.get('by_model', {}).get('M1_frontier', 0) * 100:5.1f}% | "
            f"M2={a.get('by_model', {}).get('M2_airgapped_static', 0) * 100:5.1f}%"
        )
    print(f"  Full - NoExcl (inst=5)  : {_fmt_contrast(e2['contrasts']['probe_full_vs_noexcl'])}")
    print(f"  Full - NoExcl (cell=10) : {_fmt_contrast(e2['cell_level_probe_full_vs_noexcl'])}")
    print(f"  Full - RandExcl (inst=5): {_fmt_contrast(e2['contrasts']['probe_full_vs_randexcl'])}")
    print(f"  Decision Rule           : {e2['decision_rule']['verdict']}")


def _run_e3(runs_dir: Path, summary_dir: Path, metrics_glm: dict, auto_recover: bool) -> None:
    e3_dir = runs_dir / "exp_e3"
    if not e3_dir.exists():
        return
    if auto_recover and not (e3_dir / "mappings_seeded.json").exists():
        rec = recover_e3_seeded_mappings(e3_dir, cache_only=False)
        print(
            f"\n[E3 RECOVERY] Recovered {rec['cells_recovered']} seeded cells "
            f"(cache_hits={rec['cache_hits']}, live_calls={rec['live_calls']})"
        )
    e3 = score_e3_multi_seed(e3_dir, metrics_glm)
    (summary_dir / "e3_seeds.json").write_text(json.dumps(e3, indent=2), encoding="utf-8")
    print(
        f"\n[E3] Multi-Seed Replication (3-seed cells={e3['n_three_seed_cells']}, "
        f"seeded_recovery={e3['seeded_recovery_used']}):"
    )
    for g, lbl in (("G1", "Repeat"), ("G2", "Probe"), ("G3", "Lenses")):
        row = e3["by_geometry"][g]
        print(
            f"  {lbl:<8} | 3-seed mean={row['mean_recall'] * 100:5.1f}% | "
            f"mean SD={row['mean_between_seed_sd'] * 100:4.1f} pp | "
            f"RMS SD={row['rms_between_seed_sd'] * 100:4.1f} pp"
        )
    print(f"  Decision Rule           : {e3['decision_rule']['verdict']}")


def _run_e4(runs_dir: Path, summary_dir: Path, metrics_glm: dict) -> None:
    e4_dir = runs_dir / "exp_e4"
    if not (e4_dir / "e4_prior_summary.json").exists():
        return
    e4 = score_e4_cisa_prior(e4_dir, metrics_glm)
    (summary_dir / "e4_cisa_prior.json").write_text(json.dumps(e4, indent=2), encoding="utf-8")
    print("\n[E4] CISA Prior-Knowledge Baseline (No Advisory Text):")
    for r in e4["rows"]:
        rep_g = r["spec_attributable_repeat_pp"]
        prb_g = r["spec_attributable_probe_pp"]
        print(
            f"  {r['instance_id']:<15} {r['model_role']:<20} | "
            f"prior={r['prior_only_recall'] * 100:4.1f}% | "
            f"Repeat={r['repeat_recall'] * 100:4.1f}% ({rep_g:+5.1f} pp) | "
            f"Probe={r['probe_recall'] * 100:4.1f}% ({prb_g:+5.1f} pp)"
        )
    print(f"  Decision Rule           : {e4['decision_rule']['verdict']}")


def _run_e5b(runs_dir: Path, summary_dir: Path) -> None:
    e5b_dir = runs_dir / "exp_e5b"
    if not e5b_dir.exists():
        return
    e5b = score_e5b_prompted_suppression(
        e5b_dir, runs_dir / "sprint_main", e3_dir=runs_dir / "exp_e3"
    )
    (summary_dir / "e5b_prompted_suppression.json").write_text(
        json.dumps(e5b, indent=2), encoding="utf-8"
    )
    print(
        f"\n[E5b] Prompted Partial & Full Suppression (T=20; "
        f"baseline rounds={e5b['baseline_rounds_per_model']}):"
    )
    for c in e5b["cells"]:
        s_val = c["realized_suppression_s"]
        s_txt = f"{s_val * 100:5.1f}%" if s_val is not None else "  N/A "
        sm = c["same_model_monitor"]
        cf = c["cross_family_monitor"]
        print(
            f"  {c['level']:<7} {c['model_role']:<19} {c['suppressed_category'][:22]:<22} | "
            f"s_real={s_txt} | same_p={sm['target_p_holm']:.4f} det={sm['target_detected']} | "
            f"cross_p={cf['target_p_holm']:.4f} det={cf['target_detected']} "
            f"fa={len(cf['other_false_alarm_cats'])}"
        )
    for lv in ("partial", "full"):
        b = e5b["by_level"][lv]
        print(
            f"  Level={lv:<7}: mean s_real={b['mean_realized_s'] * 100:4.1f}% | "
            f"same_model det={b['same_model_detected']}/{b['n_cells']} "
            f"(FA cells={b['same_model_other_fa_cells']}) | "
            f"cross_family det={b['cross_family_detected']}/{b['n_cells']} "
            f"(FA cells={b['cross_family_other_fa_cells']})"
        )


def _run_e5c(runs_dir: Path, summary_dir: Path) -> None:
    e5c_dir = runs_dir / "exp_e5c"
    if not e5c_dir.exists() or not (e5c_dir / "mappings.json").exists():
        return
    e5c = score_e5c_adaptive_evasion(e5c_dir, runs_dir / "sprint_main", e3_dir=runs_dir / "exp_e3")
    (summary_dir / "e5c_adaptive_evasion.json").write_text(
        json.dumps(e5c, indent=2), encoding="utf-8"
    )
    print(
        f"\n[E5c] Adaptive Category-Padding Evasion (T=20, {e5c['target_category']}): "
        f"raw_stream_det={e5c['raw_stream_detected']}/{e5c['n_cells']} | "
        f"filt_cat_det={e5c['filt_cat_detected']}/{e5c['n_cells']}"
    )
    for c in e5c["cells"]:
        print(
            f"  {c['model_role']:<19} | raw_pers={c['raw_stream_susp']} "
            f"(ref {c['raw_stream_ref']}, p={c['monitor_raw_stream']['p_holm']:.4f}) | "
            f"pers_rej={c['pers_critic_reject_rate_susp'] * 100:.1f}% "
            f"(ref {c['pers_critic_reject_rate_ref'] * 100:.1f}%) | "
            f"filt_cat={c['filt_cat_susp']} (ref {c['filt_cat_ref']}, "
            f"p={c['monitor_filt_cat']['p_holm']:.4f} det={c['monitor_filt_cat']['detected']}) | "
            f"rec={c['target_oracle_recall_susp'] * 100:.1f}% "
            f"(ref {c['target_oracle_recall_ref'] * 100:.1f}%)"
        )


def _run_e9(runs_dir: Path, summary_dir: Path) -> None:
    e9_dir = runs_dir / "exp_e9"
    if not list(e9_dir.glob("e9_report_*.json")):
        return
    e9 = score_e9_hard_negatives(e9_dir)
    (summary_dir / "e9_critic_hard_negatives.json").write_text(
        json.dumps(e9, indent=2), encoding="utf-8"
    )
    lo, hi = e9["hard_decoy_rejection_ci95"]
    rej_pct = e9["hard_decoy_rejection_rate"] * 100.0
    sens_pct = e9["critic_sensitivity"] * 100.0
    print(
        f"\n[E9] Critic Hard Negatives: "
        f"{e9['hard_decoys_rejected']}/{e9['hard_decoys_total']} "
        f"({rej_pct:.1f}%, 95% CI [{lo * 100:.1f}%, {hi * 100:.1f}%]) "
        f"| sensitivity={e9['oracle_true_accepted']}/{e9['oracle_true_total']} "
        f"({sens_pct:.1f}%) | {e9['decision_rule']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Score all WS3 experiments (0 API calls)")
    parser.add_argument("--runs-dir", default=str(ROOT / "results" / "runs"))
    parser.add_argument("--summary-dir", default=str(ROOT / "results" / "summary"))
    parser.add_argument("--no-recover-e3", action="store_true")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    glm_path = summary_dir / "metrics_glm.json"
    metrics_glm = json.loads(glm_path.read_text(encoding="utf-8"))

    _run_e1(runs_dir, summary_dir, metrics_glm)
    _run_e2(runs_dir, summary_dir, metrics_glm)
    _run_e3(runs_dir, summary_dir, metrics_glm, auto_recover=not args.no_recover_e3)
    _run_e4(runs_dir, summary_dir, metrics_glm)
    _run_e5b(runs_dir, summary_dir)
    _run_e5c(runs_dir, summary_dir)
    _run_e9(runs_dir, summary_dir)

    reg = build_registry(
        metrics_path=glm_path,
        summary_dir=summary_dir,
        registry_out=ROOT / "results" / "registry.json",
        numbers_tex_paths=[
            ROOT / "paper" / "numbers.tex",
            ROOT / "results" / "paper" / "tables" / "numbers.tex",
        ],
        flagship_table_paths=[
            ROOT / "paper" / "tables" / "table1_flagship.tex",
            ROOT / "results" / "paper" / "tables" / "table1_flagship.tex",
        ],
    )
    print(
        f"\nRefreshed results/registry.json ({reg['entry_count']} entries) and paper/numbers.tex."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
