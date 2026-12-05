"""Run all zero-API-call analyses (WS5, E5a, E6, E7, E8) and refresh registry/figures."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from sl5_ec_falsify.analysis import aggregate_sprint_metrics
from sl5_ec_falsify.figures_v2 import (
    plot_e5a_calibration,
    plot_e5a_omission_power,
    plot_e7_chao2_plateau,
    plot_e8_theorem1_mc,
    plot_efficiency,
    plot_method_gains,
    plot_never_proposed_chao2,
    plot_omission_budget_law,
    plot_thm2_prospective,
)
from sl5_ec_falsify.registry import ROOT, build_registry
from sl5_ec_falsify.reviewer_revision import compute_revision_diagnostics, write_source_table
from sl5_ec_falsify.zero_call_analyses import (
    run_e5a_omission_power,
    run_e6_portfolio,
    run_e7_chao2_calibration,
    run_e8_theorem1_mc,
    run_ws5_clustered_stats,
)


def write_detection_histogram_table(hist: dict, out_paths: list[Path]) -> None:
    """Write full 0--10 Repeat detection-frequency counts as a generated LaTeX table."""
    labels = (
        ("pooled", "Pooled"),
        ("cisa", "CISA"),
        ("sl5_disg", "SL5-Disg"),
        ("rand_sl3", "RAND-SL3"),
    )
    lines = [
        r"\begin{tabular}{lrrrrrrrrrrrr}",
        r"\toprule",
        r"Stratum & 0 & 1 & 2 & 3 & 4 & 5 & 6 & 7 & 8 & 9 & 10 & 0/1 ratio \\",
        r"\midrule",
    ]
    for key, label in labels:
        row = hist.get(key) or {}
        counts = row.get("counts_0_to_10") or [0] * 11
        ratio = row.get("zero_to_singleton_ratio")
        ratio_txt = f"{float(ratio):.2f}$\\times$" if ratio is not None else "---"
        vals = " & ".join(str(int(x)) for x in counts)
        lines.append(f"{label} & {vals} & {ratio_txt} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    text = "\n".join(lines)
    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run zero-call v2 analyses (WS5, E5a, E6, E7, E8)")
    parser.add_argument("--run-dir", default=str(ROOT / "results" / "runs" / "sprint_main"))
    parser.add_argument("--summary-dir", default=str(ROOT / "results" / "summary"))
    parser.add_argument("--fig-dir", default=str(ROOT / "results" / "paper" / "figures"))
    parser.add_argument("--e5a-reps", type=int, default=1000)
    parser.add_argument("--e6-draws", type=int, default=200)
    parser.add_argument("--e8-trials", type=int, default=2000)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    summary_dir = Path(args.summary_dir)
    fig_dir = Path(args.fig_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    mappings = json.loads((run_dir / "mappings.json").read_text(encoding="utf-8"))
    critics = json.loads((run_dir / "critic_verdicts.json").read_text(encoding="utf-8"))
    nc2 = (
        json.loads((run_dir / "nc2_report.json").read_text(encoding="utf-8"))
        if (run_dir / "nc2_report.json").exists()
        else None
    )

    print("[1/6] Scoring frozen sprint_main with GLM-5.3-Flash as primary mapper (WS1 #6)...")
    metrics_glm = aggregate_sprint_metrics(
        run_dir,
        mappings_by_cell=mappings,
        critic_verdicts_by_cell=critics,
        nc2_report=nc2,
        primary_mapper_slot="secondary",
    )
    glm_path = summary_dir / "metrics_glm.json"
    glm_path.write_text(json.dumps(metrics_glm, indent=2), encoding="utf-8")

    metrics_ds_path = summary_dir / "metrics.json"
    metrics_ds = (
        json.loads(metrics_ds_path.read_text(encoding="utf-8"))
        if metrics_ds_path.exists()
        else None
    )

    print("[2/6] Running WS5 instance-clustered bootstrap & exact permutation tests...")
    ws5 = run_ws5_clustered_stats(metrics_glm, metrics_ds)
    (summary_dir / "ws5_clustered_stats.json").write_text(
        json.dumps(ws5, indent=2), encoding="utf-8"
    )
    pvr = ws5["contrasts"]["probe_vs_repeat"]
    lvr = ws5["contrasts"]["lenses_vs_repeat"]
    print(
        f"  Probe - Repeat : {pvr['mean'] * 100:+.1f} pp "
        f"[{pvr['ci_low'] * 100:+.1f}, {pvr['ci_high'] * 100:+.1f}] "
        f"(p_perm={pvr['p_perm_two_sided']:.4f})"
    )
    print(
        f"  Lenses - Repeat: {lvr['mean'] * 100:+.1f} pp "
        f"[{lvr['ci_low'] * 100:+.1f}, {lvr['ci_high'] * 100:+.1f}] "
        f"(p_perm={lvr['p_perm_two_sided']:.4f})"
    )

    extra_seeds = [
        ROOT / "results" / "runs" / "exp_e3",
        ROOT / "results" / "raw" / "e3_seeds",
    ]
    print(f"[3/6] Running E5a simulated covert-omission power ({args.e5a_reps} reps/cell)...")
    e5a = run_e5a_omission_power(
        run_dir,
        primary_mapper_slot="secondary",
        extra_seed_dirs=[p for p in extra_seeds if p.exists()],
        n_reps=args.e5a_reps,
    )
    (summary_dir / "e5a_omission_power.json").write_text(
        json.dumps(e5a, indent=2), encoding="utf-8"
    )
    plot_e5a_omission_power(e5a, fig_dir)
    for mon, hl in e5a["headlines"].items():
        print(
            f"  E5a [{mon:<12}]: FAR(s=0,T=10)={hl['false_alarm_s0_t10'] * 100:4.1f}% | "
            f"Pow(s=30%)={hl['power_s030_t10'] * 100:4.1f}% | "
            f"Pow(s=50%)={hl['power_s050_t10'] * 100:4.1f}% | "
            f"Pow(s=100%)={hl['power_s100_t10'] * 100:4.1f}%"
        )

    print(f"[4/6] Running E6 portfolio & complementarity subsampling ({args.e6_draws} draws)...")
    e6 = run_e6_portfolio(run_dir, primary_mapper_slot="secondary", n_draws=args.e6_draws)
    (summary_dir / "e6_portfolio.json").write_text(json.dumps(e6, indent=2), encoding="utf-8")
    print(
        f"  E6 best single-model: {e6['best_single_model_portfolio'].get('model')} "
        f"{e6['best_single_model_portfolio'].get('split')} -> "
        f"{e6['best_single_model_portfolio'].get('mean_recall', 0) * 100:.1f}%"
    )
    if e6["best_cross_model_portfolio"]:
        print(
            f"  E6 best 5+5 cross  : {e6['best_cross_model_portfolio'].get('portfolio')} -> "
            f"{e6['best_cross_model_portfolio'].get('mean_recall', 0) * 100:.1f}%"
        )

    print("[5/6] Running E7 Chao2 empirical CI coverage & T=2..10 plateau...")
    e7 = run_e7_chao2_calibration(run_dir, metrics_glm, primary_mapper_slot="secondary")
    (summary_dir / "e7_chao2_calibration.json").write_text(
        json.dumps(e7, indent=2), encoding="utf-8"
    )
    plot_e7_chao2_plateau(e7, fig_dir)
    h26 = e7["heldout_26"]
    print(
        f"  E7 held-out (n={h26['n_cells']}): CI covers S_true in "
        f"{h26['ci_contains_s_true_count']}/{h26['n_cells']} "
        f"({h26['ci_contains_s_true_rate'] * 100:.1f}%), UCL >= S_true in "
        f"{h26['ucl_ge_s_true_count']}/{h26['n_cells']} ({h26['ucl_ge_s_true_rate'] * 100:.1f}%)"
    )

    print(f"[6/6] Running E8 Theorem 1 Monte Carlo ({args.e8_trials} trials/cell)...")
    e8 = run_e8_theorem1_mc(n_trials=args.e8_trials)
    (summary_dir / "e8_theorem1_mc.json").write_text(json.dumps(e8, indent=2), encoding="utf-8")
    plot_e8_theorem1_mc(e8, fig_dir)
    print(f"  E8 all Theorem 1 bounds satisfied: {e8['all_bounds_satisfied']}")

    print(
        "[post] Running reviewer-revision diagnostics (detection frequencies/source clustering)..."
    )
    e1_path = summary_dir / "e1_passive_baselines.json"
    e3_path = summary_dir / "e3_seeds.json"
    e1_data = json.loads(e1_path.read_text(encoding="utf-8")) if e1_path.exists() else {}
    e3_data = json.loads(e3_path.read_text(encoding="utf-8")) if e3_path.exists() else None
    revision = compute_revision_diagnostics(
        run_dir=run_dir,
        metrics_glm=metrics_glm,
        e1=e1_data,
        e3=e3_data,
        e7=e7,
    )
    rev_path = summary_dir / "reviewer_revision.json"
    rev_path.write_text(json.dumps(revision, indent=2), encoding="utf-8")
    write_source_table(
        revision["source_recall_table"],
        [
            ROOT / "paper" / "tables" / "table_source_recall.tex",
            ROOT / "results" / "paper" / "tables" / "table_source_recall.tex",
        ],
    )
    det = revision["repeat_detection_frequency"]
    print(
        f"  Repeat detection frequency: 0/10={det['frac_zero'] * 100:.1f}%, "
        f">=8/10={det['frac_ge8'] * 100:.1f}%, bimodal={det['bimodal_descriptive']}"
    )
    sc = revision["source_clustered_contrasts"]["probe_vs_repeat"]
    print(
        f"  Source-clustered Probe-Repeat: {sc['mean'] * 100:+.1f} pp "
        f"(bootstrap CI omitted; p={sc['p_perm_two_sided']:.3f}, {sc['n_clusters']} clusters)"
    )

    print("[post] Running advanced zero-call diagnostics and rendering paper figures...")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_advanced_diagnostics.py")],
        cwd=ROOT,
        check=True,
    )
    adv = json.loads((summary_dir / "advanced_diagnostics.json").read_text(encoding="utf-8"))
    plot_never_proposed_chao2(adv["repeat_detection_histogram"], e7, fig_dir)
    plot_method_gains(revision, ws5, fig_dir)
    plot_efficiency(revision, fig_dir)
    plot_e5a_calibration(adv, fig_dir)
    plot_thm2_prospective(adv, fig_dir)
    plot_omission_budget_law(adv, fig_dir)
    write_detection_histogram_table(
        adv.get("repeat_detection_histogram") or {},
        [
            ROOT / "paper" / "tables" / "table_repeat_detection_histogram.tex",
            ROOT / "results" / "paper" / "tables" / "table_repeat_detection_histogram.tex",
        ],
    )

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
