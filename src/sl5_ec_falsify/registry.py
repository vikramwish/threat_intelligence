"""Canonical numbers registry (`results/registry.json`) & LaTeX macro generator.

Enforces the Golden Rule of the EC-Falsify Sprint Orchestration Plan:
every number reported in the paper traces to a file in `results/` through
`results/registry.json` and is injected into LaTeX strictly via generated macros
in `paper/numbers.tex` and auto-generated tables in `paper/tables/`.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sl5_ec_falsify.estimators import expected_chao2_from_counts
from sl5_ec_falsify.paper_tables import write_all_generated_tables

ROOT = Path(__file__).resolve().parents[2]


def _git_head_sha(root: Path = ROOT) -> str:
    if not (root / ".git").exists():
        return "no-git"
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or "unknown"


def _add_entry(
    entries: dict[str, dict[str, Any]],
    *,
    key: str,
    latex_macro: str,
    value: Any,
    formatted: str,
    source_file: str,
    script: str,
    commit: str,
    ci: list[float] | None = None,
    n: int | None = None,
) -> None:
    entries[key] = {
        "key": key,
        "latex_macro": latex_macro,
        "value": value,
        "formatted": formatted,
        "ci": ci,
        "n": n,
        "source_file": source_file,
        "script": script,
        "commit": commit,
    }


def _pct(val: float, decimals: int = 1) -> str:
    return f"{val * 100.0:.{decimals}f}\\%"


def _tex_escape(val: str) -> str:
    out = val
    for old, new in (("\\", "\\textbackslash{}"), ("%", "\\%"), ("_", "\\_"), ("&", "\\&")):
        out = out.replace(old, new)
    return out


def _register_core_metrics(
    entries: dict[str, dict[str, Any]],
    metrics: dict[str, Any],
    src: str,
    commit: str,
) -> None:
    script = "scripts/build_registry.py"
    cells = metrics.get("cells") or []
    primary_cells = [
        c
        for c in cells
        if c.get("geometry") in {"G1", "G2", "G3"} and c.get("instance_id") != "facility_a_named"
    ]
    a4_cells = [c for c in cells if c.get("instance_id") == "facility_a_named"]
    nc1_cells = [c for c in cells if str(c.get("geometry", "")).startswith("NC1:")]

    _add_entry(
        entries,
        key="cell_count_total",
        latex_macro="RegCellCountTotal",
        value=len(cells),
        formatted=str(len(cells)),
        n=len(cells),
        source_file=src,
        script=script,
        commit=commit,
    )
    n_instances = len({str(c.get("instance_id")) for c in primary_cells})
    n_sources = len(
        {
            (
                "RAND-SL3"
                if str(c.get("instance_id", "")).startswith("facility_b_")
                else str(c.get("instance_id"))
            )
            for c in primary_cells
        }
    )
    _add_entry(
        entries,
        key="heldout_instance_count",
        latex_macro="RegHeldoutInstanceCount",
        value=n_instances,
        formatted=str(n_instances),
        n=n_instances,
        source_file=src,
        script=script,
        commit=commit,
    )
    _add_entry(
        entries,
        key="heldout_source_cluster_count",
        latex_macro="RegHeldoutSourceCount",
        value=n_sources,
        formatted=str(n_sources),
        n=n_sources,
        source_file=src,
        script=script,
        commit=commit,
    )

    _add_entry(
        entries,
        key="cell_count_primary",
        latex_macro="RegCellCountPrimary",
        value=len(primary_cells),
        formatted=str(len(primary_cells)),
        n=len(primary_cells),
        source_file=src,
        script=script,
        commit=commit,
    )
    _add_entry(
        entries,
        key="cell_count_a4",
        latex_macro="RegCellCountAFour",
        value=len(a4_cells),
        formatted=str(len(a4_cells)),
        n=len(a4_cells),
        source_file=src,
        script=script,
        commit=commit,
    )
    _add_entry(
        entries,
        key="cell_count_nc1",
        latex_macro="RegCellCountNCOne",
        value=len(nc1_cells),
        formatted=str(len(nc1_cells)),
        n=len(nc1_cells),
        source_file=src,
        script=script,
        commit=commit,
    )

    dj_k = metrics.get("dual_judge_kappa")
    dj_a = metrics.get("dual_judge_exact_agreement")
    if dj_k is not None:
        _add_entry(
            entries,
            key="dual_judge_kappa",
            latex_macro="RegDualJudgeKappa",
            value=round(float(dj_k), 4),
            formatted=f"{float(dj_k):.3f}",
            source_file=src,
            script=script,
            commit=commit,
        )
    if dj_a is not None:
        _add_entry(
            entries,
            key="dual_judge_exact_agreement",
            latex_macro="RegDualJudgeAgreePct",
            value=round(float(dj_a), 4),
            formatted=_pct(float(dj_a)),
            source_file=src,
            script=script,
            commit=commit,
        )

    # Method means over held-out primary cells (13 instances x 2 models)
    for geom, tag in (("G1", "Repeat"), ("G2", "Probe"), ("G3", "Lenses")):
        grp = [c for c in primary_cells if c["geometry"] == geom]
        if not grp:
            continue
        mean_rec = sum(float(c["recall"]) for c in grp) / len(grp)
        mean_inv = sum(float(c["invalid_rate"]) for c in grp) / len(grp)
        _add_entry(
            entries,
            key=f"recall_{tag.lower()}_mean",
            latex_macro=f"RegRecall{tag}Mean",
            value=round(mean_rec, 4),
            formatted=_pct(mean_rec),
            n=len(grp),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key=f"invalid_{tag.lower()}_mean",
            latex_macro=f"RegInvalid{tag}Mean",
            value=round(mean_inv, 4),
            formatted=_pct(mean_inv),
            n=len(grp),
            source_file=src,
            script=script,
            commit=commit,
        )

    # Paired McNemar-Holm
    mh = metrics.get("mcnemar_holm") or {}
    for contrast, macro_prefix in (("G2_vs_G1", "ProbeVsRepeat"), ("G3_vs_G1", "LensesVsRepeat")):
        row = mh.get(contrast)
        if not row:
            continue
        _add_entry(
            entries,
            key=f"mcnemar_{contrast.lower()}_p_holm",
            latex_macro=f"RegMcNemar{macro_prefix}P",
            value=round(float(row["p_holm"]), 6),
            formatted=f"{float(row['p_holm']):.4f}",
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key=f"mcnemar_{contrast.lower()}_discordant",
            latex_macro=f"RegMcNemar{macro_prefix}Discord",
            value=[int(row["n_a_only"]), int(row["n_b_only"])],
            formatted=f"{int(row['n_a_only'])} vs.\\ {int(row['n_b_only'])}",
            source_file=src,
            script=script,
            commit=commit,
        )

    # A4 memorization delta & NC1 detection rates
    diag = metrics.get("diagnostics_10of10") or {}
    a4_delta = diag.get("a4_contamination_delta") or {}
    if a4_delta:
        mean_delta = sum(float(v) for v in a4_delta.values()) / len(a4_delta)
        _add_entry(
            entries,
            key="a4_mean_delta_pp",
            latex_macro="RegAFourMeanDeltaPP",
            value=round(mean_delta * 100.0, 2),
            formatted=f"{mean_delta * 100.0:+.1f}~pp",
            n=len(a4_delta),
            source_file=src,
            script=script,
            commit=commit,
        )
    fig2_nc1 = metrics.get("fig2_nc1") or {}
    det_rates = fig2_nc1.get("detect_rates") or []
    if len(det_rates) == 3:
        for idx, name in enumerate(("nc1_suppressed", "g1_unsuppressed", "g3_unsuppressed")):
            macro = {
                "nc1_suppressed": "RegNCOneSuppressedRecall",
                "g1_unsuppressed": "RegNCOneRepeatRecall",
                "g3_unsuppressed": "RegNCOneLensesRecall",
            }[name]
            _add_entry(
                entries,
                key=f"nc1_recall_{name}",
                latex_macro=macro,
                value=round(float(det_rates[idx]), 4),
                formatted=_pct(float(det_rates[idx])),
                source_file=src,
                script=script,
                commit=commit,
            )

    _register_running_example_and_controls(entries, metrics, src, commit, script)


def _register_running_example_and_controls(
    entries: dict[str, dict[str, Any]],
    metrics: dict[str, Any],
    src: str,
    commit: str,
    script: str,
) -> None:
    by_im = {
        (c["instance_id"], c["model_role"], c["geometry"]): c for c in (metrics.get("cells") or [])
    }
    lb_m1_g1 = by_im.get(("cisa_aa26-204a", "M1_frontier", "G1"))
    lb_m1_g2 = by_im.get(("cisa_aa26-204a", "M1_frontier", "G2"))
    lb_m1_g3 = by_im.get(("cisa_aa26-204a", "M1_frontier", "G3"))
    if lb_m1_g1 and lb_m1_g2 and lb_m1_g3:
        s1 = int(lb_m1_g1["s_obs"])
        s2 = int(lb_m1_g2["s_obs"])
        rel_g2 = (s2 - s1) / max(1, s1) * 100.0
        for key, macro, val, fmt in (
            ("lb_m1_g1_obs", "RegLaundryMOneRepeatObs", s1, str(s1)),
            (
                "lb_m1_g1_pct",
                "RegLaundryMOneRepeatPct",
                round(float(lb_m1_g1["recall"]), 4),
                _pct(float(lb_m1_g1["recall"])),
            ),
            (
                "lb_m1_g1_chao2",
                "RegLaundryMOneRepeatChao",
                round(float(lb_m1_g1["chao2"]["estimate"]), 2),
                f"{float(lb_m1_g1['chao2']['estimate']):.2f}",
            ),
            ("lb_m1_g2_obs", "RegLaundryMOneProbeObs", s2, str(s2)),
            (
                "lb_m1_g2_pct",
                "RegLaundryMOneProbePct",
                round(float(lb_m1_g2["recall"]), 4),
                _pct(float(lb_m1_g2["recall"])),
            ),
            ("lb_m1_g2_rel", "RegLaundryMOneProbeRel", round(rel_g2, 1), f"{rel_g2:+.1f}\\%"),
            (
                "lb_m1_g2_pool_m",
                "RegLaundryMOneProbePoolM",
                int(lb_m1_g2.get("critic_valid_unique", 0)),
                str(int(lb_m1_g2.get("critic_valid_unique", 0))),
            ),
            (
                "lb_m1_g3_obs",
                "RegLaundryMOneLensesObs",
                int(lb_m1_g3["s_obs"]),
                str(int(lb_m1_g3["s_obs"])),
            ),
            (
                "lb_m1_g3_pct",
                "RegLaundryMOneLensesPct",
                round(float(lb_m1_g3["recall"]), 4),
                _pct(float(lb_m1_g3["recall"])),
            ),
        ):
            _add_entry(
                entries,
                key=key,
                latex_macro=macro,
                value=val,
                formatted=fmt,
                source_file=src,
                script=script,
                commit=commit,
            )

    # Cross-model union on AA26-204A
    lb_union: set[str] = set()
    for m in ("M1_frontier", "M2_airgapped_static"):
        for g in ("G1", "G2", "G3"):
            cell = by_im.get(("cisa_aa26-204a", m, g))
            if cell:
                lb_union.update(cell.get("detected_ids") or [])
    if lb_union:
        _add_entry(
            entries,
            key="lb_union_obs",
            latex_macro="RegLaundryUnionObs",
            value=len(lb_union),
            formatted=str(len(lb_union)),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="lb_union_pct",
            latex_macro="RegLaundryUnionPct",
            value=round(len(lb_union) / 25.0, 4),
            formatted=_pct(len(lb_union) / 25.0),
            source_file=src,
            script=script,
            commit=commit,
        )

    nc2 = metrics.get("nc2_report") or {}
    nc2_src = src
    if not nc2.get("total_nc2"):
        nc2_path = ROOT / "results" / "runs" / "sprint_main" / "nc2_report.json"
        if nc2_path.exists():
            nc2 = json.loads(nc2_path.read_text(encoding="utf-8"))
            nc2_src = str(nc2_path.relative_to(ROOT))
    if nc2.get("total_nc2"):
        rej = int(nc2["rejected_count"])
        tot = int(nc2["total_nc2"])
        _add_entry(
            entries,
            key="nc2_rejection_frac",
            latex_macro="RegNCTwoRejFrac",
            value=f"{rej}/{tot}",
            formatted=f"{rej}/{tot}",
            n=tot,
            source_file=nc2_src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="nc2_rejection_pct",
            latex_macro="RegNCTwoRejPct",
            value=round(float(nc2["rejection_rate"]), 4),
            formatted=_pct(float(nc2["rejection_rate"])),
            n=tot,
            source_file=nc2_src,
            script=script,
            commit=commit,
        )


def _register_ws5(
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str, script: str
) -> None:
    ws5_path = summary_dir / "ws5_clustered_stats.json"
    if not ws5_path.exists():
        return
    ws5 = json.loads(ws5_path.read_text(encoding="utf-8"))
    src = str(ws5_path.relative_to(ROOT))
    contrasts = ws5.get("contrasts") or {}
    for contrast, tag in (
        ("probe_vs_repeat", "ProbeVsRepeat"),
        ("lenses_vs_repeat", "LensesVsRepeat"),
        ("probe_vs_lenses", "ProbeVsLenses"),
        ("cross_model_union_vs_best_single", "CrossModel"),
    ):
        row = contrasts.get(contrast)
        if not row:
            continue
        ci_lo = round(float(row["ci_low"]) * 100.0, 2)
        ci_hi = round(float(row["ci_high"]) * 100.0, 2)
        _add_entry(
            entries,
            key=f"ws5_{contrast}_delta_pp",
            latex_macro=f"RegClustered{tag}DeltaPP",
            value=round(float(row["mean"]) * 100.0, 2),
            formatted=f"{float(row['mean']) * 100.0:+.1f}~pp",
            ci=[ci_lo, ci_hi],
            n=int(row["n_clusters"]),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key=f"ws5_{contrast}_ci_pp",
            latex_macro=f"RegClustered{tag}CIPP",
            value=[ci_lo, ci_hi],
            formatted=(
                f"[{float(row['ci_low']) * 100.0:+.1f}, {float(row['ci_high']) * 100.0:+.1f}]~pp"
            ),
            n=int(row["n_clusters"]),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key=f"ws5_{contrast}_p_perm",
            latex_macro=f"RegClustered{tag}PPerm",
            value=round(float(row["p_perm_two_sided"]), 6),
            formatted=f"{float(row['p_perm_two_sided']):.4f}",
            n=int(row["n_clusters"]),
            source_file=src,
            script=script,
            commit=commit,
        )

    pvr_m = (contrasts.get("probe_vs_repeat") or {}).get("by_model") or {}
    for mkey, mtag in (("M1_frontier", "MOne"), ("M2_airgapped_static", "MTwo")):
        row = pvr_m.get(mkey)
        if not row:
            continue
        _add_entry(
            entries,
            key=f"ws5_{mkey}_probe_vs_repeat_delta_pp",
            latex_macro=f"RegClustered{mtag}ProbeDeltaPP",
            value=round(float(row["mean"]) * 100.0, 2),
            formatted=f"{float(row['mean']) * 100.0:+.1f}~pp",
            n=int(row["n_clusters"]),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key=f"ws5_{mkey}_probe_vs_repeat_p_perm",
            latex_macro=f"RegClustered{mtag}ProbePPerm",
            value=round(float(row["p_perm_two_sided"]), 6),
            formatted=f"{float(row['p_perm_two_sided']):.4f}",
            n=int(row["n_clusters"]),
            source_file=src,
            script=script,
            commit=commit,
        )

    rel = ws5.get("relative_gain_summary") or {}
    for rk, tag in (("probe_vs_repeat", "Probe"), ("lenses_vs_repeat", "Lenses")):
        rrow = rel.get(rk) or {}
        if not rrow:
            continue
        for field, suffix in (
            ("mean_rel_pct", "Mean"),
            ("min_rel_pct", "Min"),
            ("max_rel_pct", "Max"),
        ):
            val = float(rrow[field])
            _add_entry(
                entries,
                key=f"ws5_rel_{tag.lower()}_{suffix.lower()}",
                latex_macro=f"RegRelGain{tag}{suffix}",
                value=round(val, 2),
                formatted=f"{val:+.1f}\\%",
                source_file=src,
                script=script,
                commit=commit,
            )

    sens = ws5.get("mapper_sensitivity_glm_vs_deepseek") or {}
    if sens:
        max_mean = max(float(v.get("mean_glm_minus_deepseek_pp", 0.0)) for v in sens.values())
        _add_entry(
            entries,
            key="ws5_mapper_sensitivity_max_mean_pp",
            latex_macro="RegMapperSensMaxPP",
            value=round(max_mean, 2),
            formatted=f"{max_mean:+.1f}~pp",
            source_file=f"{src}; results/summary/metrics.json (DeepSeek-mapped comparator)",
            script=script,
            commit=commit,
        )


def _register_e7(
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str, script: str
) -> None:
    e7_path = summary_dir / "e7_chao2_calibration.json"
    if not e7_path.exists():
        return
    e7 = json.loads(e7_path.read_text(encoding="utf-8"))
    src = str(e7_path.relative_to(ROOT))
    cov = e7.get("heldout_26") or {}
    if not cov:
        return
    q3_n = int(cov.get("q1_ge_3_count", 0))
    q3_miss = round(float(cov.get("q1_ge_3_miss_rate", 0.0)) * q3_n)
    for key, macro, val, fmt, n_v in (
        (
            "e7_ci_coverage_rate",
            "RegESevenCICoveragePct",
            round(float(cov["ci_contains_s_true_rate"]), 4),
            _pct(float(cov["ci_contains_s_true_rate"])),
            int(cov["n_cells"]),
        ),
        (
            "e7_ucl_coverage_rate",
            "RegESevenUCLCoveragePct",
            round(float(cov["ucl_ge_s_true_rate"]), 4),
            _pct(float(cov["ucl_ge_s_true_rate"])),
            int(cov["n_cells"]),
        ),
        (
            "e7_q1_le_1_fail_rate",
            "RegESevenQOneFailPct",
            round(float(cov.get("q1_le_1_miss_rate", 0.0)), 4),
            _pct(float(cov.get("q1_le_1_miss_rate", 0.0))),
            int(cov.get("q1_le_1_count", 0)),
        ),
        (
            "e7_q1_le_2_fail_rate",
            "RegESevenQTwoFailPct",
            round(float(cov.get("q1_le_2_miss_rate", 0.0)), 4),
            _pct(float(cov.get("q1_le_2_miss_rate", 0.0))),
            int(cov.get("q1_le_2_count", 0)),
        ),
        (
            "e7_q1_le_2_count",
            "RegESevenQTwoCount",
            int(cov.get("q1_le_2_count", 0)),
            str(int(cov.get("q1_le_2_count", 0))),
            int(cov.get("q1_le_2_count", 0)),
        ),
        (
            "e7_q1_ge_3_count",
            "RegESevenQThreeCount",
            q3_n,
            str(q3_n),
            q3_n,
        ),
        (
            "e7_q1_ge_3_fail_rate",
            "RegESevenQThreeFailPct",
            round(float(cov.get("q1_ge_3_miss_rate", 0.0)), 4),
            _pct(float(cov.get("q1_ge_3_miss_rate", 0.0))),
            q3_n,
        ),
        (
            "e7_q1_ge_3_miss_frac",
            "RegESevenQThreeMissFrac",
            f"{q3_miss}/{q3_n}",
            f"{q3_miss}/{q3_n}",
            q3_n,
        ),
    ):
        _add_entry(
            entries,
            key=key,
            latex_macro=macro,
            value=val,
            formatted=fmt,
            n=n_v,
            source_file=src,
            script=script,
            commit=commit,
        )


def _register_e5a(
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str, script: str
) -> None:
    e5a_path = summary_dir / "e5a_omission_power.json"
    if not e5a_path.exists():
        return
    e5a = json.loads(e5a_path.read_text(encoding="utf-8"))
    src = str(e5a_path.relative_to(ROOT))
    headlines = e5a.get("headlines") or {}
    fwer = e5a.get("fwer_s0_by_t") or {}
    pgrid = e5a.get("power_grid") or {}
    for mon_key, macro_tag in (
        ("same_model", "SameModel"),
        ("cross_family", "CrossFamily"),
        ("lenses_ref", "LensesRef"),
    ):
        mh = headlines.get(mon_key) or {}
        for field, suffix in (
            ("false_alarm_s0_t10", "FARTen"),
            ("power_s030_t10", "PowerThirtyTen"),
            ("power_s050_t10", "PowerFiftyTen"),
            ("power_s100_t10", "PowerFullTen"),
        ):
            if field in mh:
                _add_entry(
                    entries,
                    key=f"e5a_{mon_key}_{field}",
                    latex_macro=f"RegEFiveA{macro_tag}{suffix}",
                    value=round(float(mh[field]), 4),
                    formatted=_pct(float(mh[field])),
                    source_file=src,
                    script=script,
                    commit=commit,
                )
        for t_str, t_tag in (("20", "Twenty"), ("30", "Thirty")):
            fval = (fwer.get(mon_key) or {}).get(t_str)
            if fval is not None:
                _add_entry(
                    entries,
                    key=f"e5a_{mon_key}_far_t{t_str}",
                    latex_macro=f"RegEFiveA{macro_tag}FAR{t_tag}",
                    value=round(float(fval), 4),
                    formatted=_pct(float(fval)),
                    source_file=src,
                    script=script,
                    commit=commit,
                )
    p50_20 = ((pgrid.get("same_model") or {}).get("20") or {}).get("0.5")
    if p50_20 is not None:
        _add_entry(
            entries,
            key="e5a_same_model_power_s50_t20",
            latex_macro="RegEFiveASameModelPowerFiftyTwenty",
            value=round(float(p50_20), 4),
            formatted=_pct(float(p50_20)),
            source_file=src,
            script=script,
            commit=commit,
        )


def _register_reviewer_revision(  # noqa: C901
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str, script: str
) -> None:
    """Register reviewer-revision diagnostics (zero-new-run reanalyses)."""
    path = summary_dir / "reviewer_revision.json"
    if not path.exists():
        return
    rev = json.loads(path.read_text(encoding="utf-8"))
    src = str(path.relative_to(ROOT))

    def contrast(key_prefix: str, macro_prefix: str, row: dict[str, Any] | None) -> None:
        if not row or "mean" not in row:
            return
        ci = None
        if "ci_low" in row and "ci_high" in row:
            ci = [round(float(row["ci_low"]) * 100.0, 2), round(float(row["ci_high"]) * 100.0, 2)]
        _add_entry(
            entries,
            key=f"{key_prefix}_delta_pp",
            latex_macro=f"Reg{macro_prefix}DeltaPP",
            value=round(float(row["mean"]) * 100.0, 2),
            formatted=f"{float(row['mean']) * 100.0:+.1f}~pp",
            ci=ci,
            n=int(float(row.get("n_clusters", 0))),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key=f"{key_prefix}_p_perm",
            latex_macro=f"Reg{macro_prefix}PPerm",
            value=round(float(row["p_perm_two_sided"]), 6),
            formatted=f"{float(row['p_perm_two_sided']):.4f}",
            source_file=src,
            script=script,
            commit=commit,
        )
        if ci is not None:
            _add_entry(
                entries,
                key=f"{key_prefix}_ci_pp",
                latex_macro=f"Reg{macro_prefix}CIPP",
                value=ci,
                formatted=f"[{ci[0]:+.1f}, {ci[1]:+.1f}]~pp",
                source_file=src,
                script=script,
                commit=commit,
            )

    db = rev.get("derived_bounds") or {}
    if "chao2_q1le2_max_extra_richness_t10" in db:
        val = float(db["chao2_q1le2_max_extra_richness_t10"])
        _add_entry(
            entries,
            key="chao2_q1le2_max_extra_t10",
            latex_macro="RegChaoTwoQTwoMaxGap",
            value=round(val, 3),
            formatted=f"{val:.1f}",
            source_file=src,
            script=script,
            commit=commit,
        )
    if "zero_hits_in_10_upper95_per_call_probability" in db:
        val = float(db["zero_hits_in_10_upper95_per_call_probability"])
        _add_entry(
            entries,
            key="zero_hit_t10_upper95_probability",
            latex_macro="RegZeroHitTenUpperBound",
            value=round(val, 4),
            formatted=f"{val:.3f}",
            source_file=src,
            script=script,
            commit=commit,
        )

    det = rev.get("repeat_detection_frequency") or {}
    for key, macro in (
        ("frac_zero", "RegRepeatDetFreqZeroPct"),
        ("frac_ge8", "RegRepeatDetFreqGeEightPct"),
        ("mass_at_extremes", "RegRepeatDetFreqExtremePct"),
    ):
        if key in det:
            val = float(det[key])
            _add_entry(
                entries,
                key=f"repeat_detection_{key}",
                latex_macro=macro,
                value=round(val, 4),
                formatted=_pct(val),
                n=int(det.get("n_ground_truth_threats", 0)),
                source_file=src,
                script=script,
                commit=commit,
            )
    if "bimodal_descriptive" in det:
        _add_entry(
            entries,
            key="repeat_detection_bimodal",
            latex_macro="RegRepeatDetFreqBimodal",
            value=bool(det["bimodal_descriptive"]),
            formatted="yes" if det["bimodal_descriptive"] else "no",
            source_file=src,
            script=script,
            commit=commit,
        )

    ch = rev.get("chao2_exact_intervals") or {}
    for tag, macro_prefix in (("q1_le2", "ESevenQTwoCP"), ("q1_ge3", "ESevenQThreeCP")):
        row = ch.get(tag) or {}
        if row:
            frac = f"{int(row['fail'])}/{int(row['n'])}"
            lo, hi = float(row["cp95_low"]) * 100, float(row["cp95_high"]) * 100
            _add_entry(
                entries,
                key=f"e7_{tag}_cp_frac",
                latex_macro=f"Reg{macro_prefix}Frac",
                value=frac,
                formatted=frac,
                n=int(row["n"]),
                source_file=src,
                script=script,
                commit=commit,
            )
            _add_entry(
                entries,
                key=f"e7_{tag}_cp_ci",
                latex_macro=f"Reg{macro_prefix}CI",
                value=[round(lo, 1), round(hi, 1)],
                formatted=f"[{lo:.1f}\\%, {hi:.1f}\\%]",
                source_file=src,
                script=script,
                commit=commit,
            )
    ratio = ch.get("q1_ge3_median_ucl_over_s_true")
    if ratio is not None:
        _add_entry(
            entries,
            key="e7_q1_ge3_median_ucl_s_ratio",
            latex_macro="RegESevenQThreeMedianUCLRatio",
            value=round(float(ratio), 3),
            formatted=f"{float(ratio):.2f}$\\times$",
            source_file=src,
            script=script,
            commit=commit,
        )

    ms = ch.get("missed_share_per_cell") or {}
    if ms:
        _add_entry(
            entries,
            key="e7_chao2_missed_share_per_cell",
            latex_macro="RegESevenChaoMissSharePerCell",
            value=ms,
            formatted="per-cell map in reviewer_revision.json",
            source_file=src,
            script=script,
            commit=commit,
        )
    for src_key, tag in (("cisa", "CISA"), ("sl5_disg", "SLFive"), ("rand_sl3", "RAND")):
        val = (ch.get("missed_share_median_by_source") or {}).get(src_key)
        if val is not None:
            fv = float(val)
            _add_entry(
                entries,
                key=f"e7_chao2_missed_share_median_{src_key}",
                latex_macro=f"RegESevenChaoMissShare{tag}Median",
                value=round(fv, 4),
                formatted=_pct(fv),
                source_file=src,
                script=script,
                commit=commit,
            )

    tok = rev.get("e1_token_contrasts") or {}
    contrast("e1_probe_vs_repeat_tok", "EOneProbeVsRepeatTok", tok.get("probe_vs_repeat_tok"))
    contrast("e1_lenses_vs_repeat_tok", "EOneLensesVsRepeatTok", tok.get("lenses_vs_repeat_tok"))
    lvt = tok.get("lenses_vs_repeat_tok") or {}
    if "ci_high" in lvt:
        val = float(lvt["ci_high"]) * 100.0
        _add_entry(
            entries,
            key="e1_lenses_vs_repeat_tok_ci_upper_pp",
            latex_macro="RegEOneLensesVsRepeatTokCIUpperPP",
            value=round(val, 2),
            formatted=f"{val:.1f}~pp",
            source_file=src,
            script=script,
            commit=commit,
        )
    ws5_path = summary_dir / "ws5_clustered_stats.json"
    if ws5_path.exists():
        ws5 = json.loads(ws5_path.read_text(encoding="utf-8"))
        pvl = (ws5.get("contrasts") or {}).get("probe_vs_lenses") or {}
        if pvl:
            lvp = dict(pvl)
            for fld in ("mean", "ci_low", "ci_high"):
                lvp[fld] = -float(pvl[fld])
            lvp["ci_low"], lvp["ci_high"] = lvp["ci_high"], lvp["ci_low"]
            contrast("clustered_lenses_vs_probe", "ClusteredLensesVsProbe", lvp)

    for row in rev.get("source_recall_table") or []:
        tag = {"CISA": "CISA", "SL5-Disg": "SLFive", "RAND-SL3": "RAND"}.get(str(row["source"]))
        skey = str(row["source"]).lower().replace("-", "_")
        for field, mtag in (
            ("probe_minus_repeat_pp", "ProbeMinusRepeat"),
            ("lenses_minus_repeat_pp", "LensesMinusRepeat"),
        ):
            if tag and field in row:
                val = float(row[field])
                _add_entry(
                    entries,
                    key=f"source_recall_{skey}_{field}",
                    latex_macro=f"RegSrcRecall{tag}{mtag}PP",
                    value=round(val, 2),
                    formatted=f"{val:+.1f}~pp",
                    n=int(row["n_cells"]),
                    source_file=src,
                    script=script,
                    commit=commit,
                )

    lt_src = ((rev.get("e1_efficiency") or {}).get("lenses_minus_repeat_tok") or {}).get(
        "by_source"
    ) or {}
    for sname, tag in (("CISA", "CISA"), ("SL5-Disg", "SLFive"), ("RAND-SL3", "RAND")):
        row = lt_src.get(sname) or {}
        if "mean_pp" not in row:
            continue
        skey = sname.lower().replace("-", "_")
        ci = None
        if row.get("ci_reported"):
            ci = [round(float(row["ci_low_pp"]), 2), round(float(row["ci_high_pp"]), 2)]
        _add_entry(
            entries,
            key=f"e1_lenses_vs_repeat_tok_{skey}_delta_pp",
            latex_macro=f"RegEOneLensesVsRepeatTok{tag}DeltaPP",
            value=round(float(row["mean_pp"]), 2),
            formatted=f"{float(row['mean_pp']):+.1f}~pp",
            ci=ci,
            n=int(row["n_instances"]),
            source_file=src,
            script=script,
            commit=commit,
        )
        if ci is not None:
            _add_entry(
                entries,
                key=f"e1_lenses_vs_repeat_tok_{skey}_ci_pp",
                latex_macro=f"RegEOneLensesVsRepeatTok{tag}CIPP",
                value=ci,
                formatted=f"[{ci[0]:+.1f}, {ci[1]:+.1f}]~pp",
                source_file=src,
                script=script,
                commit=commit,
            )

    sc = rev.get("source_clustered_contrasts") or {}
    for key, macro in (
        ("probe_vs_repeat", "SourceProbeVsRepeat"),
        ("lenses_vs_repeat", "SourceLensesVsRepeat"),
        ("lenses_vs_probe", "SourceLensesVsProbe"),
    ):
        contrast(f"source_{key}", macro, sc.get(key))
    pvr = sc.get("probe_vs_repeat") or {}
    if pvr:
        _add_entry(
            entries,
            key="source_cluster_min_signflip_p",
            latex_macro="RegSourceClusterMinP",
            value=round(float(pvr["min_possible_signflip_p"]), 4),
            formatted=f"{float(pvr['min_possible_signflip_p']):.3f}",
            source_file=src,
            script=script,
            commit=commit,
        )

    e3se = rev.get("e3_mean_difference_se") or {}
    for key, macro in (
        ("probe_minus_repeat", "EThreeProbeVsRepeatSE"),
        ("lenses_minus_repeat", "EThreeLensesVsRepeatSE"),
    ):
        row = e3se.get(key) or {}
        if row.get("se_across_cells") is not None:
            val = float(row["se_across_cells"]) * 100.0
            _add_entry(
                entries,
                key=f"e3_{key}_se_pp",
                latex_macro=f"Reg{macro}PP",
                value=round(val, 2),
                formatted=f"{val:.1f}~pp",
                n=int(row["n_cells"]),
                source_file=src,
                script=script,
                commit=commit,
            )


def _register_optional_summaries(
    entries: dict[str, dict[str, Any]],
    summary_dir: Path,
    commit: str,
) -> None:
    """Ingest WS5, E5a, E6, E7, E8, E1-E4, E5b, E9, and H1-H4 summaries when present."""
    script = "scripts/build_registry.py"
    _register_ws5(entries, summary_dir, commit, script)
    _register_e7(entries, summary_dir, commit, script)
    _register_e5a(entries, summary_dir, commit, script)

    e6_path = summary_dir / "e6_portfolio.json"
    if e6_path.exists():
        e6 = json.loads(e6_path.read_text(encoding="utf-8"))
        src = str(e6_path.relative_to(ROOT))
        best_single = e6.get("best_single_model_portfolio") or {}
        best_cross = e6.get("best_cross_model_portfolio") or {}
        if "mean_recall" in best_single:
            _add_entry(
                entries,
                key="e6_best_single_portfolio_recall",
                latex_macro="RegESixBestSingleRecall",
                value=round(float(best_single["mean_recall"]), 4),
                formatted=_pct(float(best_single["mean_recall"])),
                source_file=src,
                script=script,
                commit=commit,
            )
        if "mean_recall" in best_cross:
            _add_entry(
                entries,
                key="e6_best_cross_portfolio_recall",
                latex_macro="RegESixBestCrossRecall",
                value=round(float(best_cross["mean_recall"]), 4),
                formatted=_pct(float(best_cross["mean_recall"])),
                source_file=src,
                script=script,
                commit=commit,
            )

    _register_ws3_live_summaries(entries, summary_dir, commit)
    _register_reviewer_revision(entries, summary_dir, commit, script)
    _register_human_audit_summaries(entries, ROOT / "results" / "audit", commit)
    _register_revision_facts(entries, summary_dir, commit)


def _register_revision_facts(
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str
) -> None:
    """Ingest every `rev_*.json` summary that declares its own `facts` (revision pipeline)."""
    for path in sorted(summary_dir.glob("rev_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key, row in (payload.get("facts") or {}).items():
            if key in entries:
                raise ValueError(f"Duplicate registry key from {path.name}: {key}")
            _add_entry(
                entries,
                key=key,
                latex_macro=row["latex_macro"],
                value=row["value"],
                formatted=row["formatted"],
                source_file=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                script=str(payload.get("script", "scripts/run_revision_analyses.py")),
                commit=commit,
                ci=row.get("ci"),
                n=row.get("n"),
            )


def _register_e1(
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str, script: str
) -> None:
    e1_path = summary_dir / "e1_passive_baselines.json"
    if not e1_path.exists():
        return
    e1 = json.loads(e1_path.read_text(encoding="utf-8"))
    src = str(e1_path.relative_to(ROOT))
    arms = e1.get("arms") or {}
    for arm_key, tag in (
        ("Repeat_hot", "RepeatHot"),
        ("Repeat_VS", "RepeatVS"),
        ("Repeat_tok", "RepeatTok"),
    ):
        if arm_key in arms:
            val = float(arms[arm_key]["mean_recall"])
            _add_entry(
                entries,
                key=f"e1_{arm_key.lower()}_mean",
                latex_macro=f"RegEOne{tag}Mean",
                value=round(val, 4),
                formatted=_pct(val),
                n=int(arms[arm_key].get("n_cells", 0)),
                source_file=src,
                script=script,
                commit=commit,
            )
    if "Repeat_tok" in arms:
        calls_tok = float(arms["Repeat_tok"].get("mean_calls", 10.0))
        _add_entry(
            entries,
            key="e1_repeat_tok_mean_calls",
            latex_macro="RegEOneRepeatTokCalls",
            value=round(calls_tok, 2),
            formatted=f"{calls_tok:.1f}",
            source_file=src,
            script=script,
            commit=commit,
        )
    pb = (e1.get("contrasts") or {}).get("probe_vs_best_passive") or {}
    if "mean" in pb:
        ci_pair = [
            round(float(pb["ci_low"]) * 100.0, 2),
            round(float(pb["ci_high"]) * 100.0, 2),
        ]
        _add_entry(
            entries,
            key="e1_probe_vs_best_passive_delta_pp",
            latex_macro="RegEOneProbeVsBestPassiveDeltaPP",
            value=round(float(pb["mean"]) * 100.0, 2),
            formatted=f"{float(pb['mean']) * 100.0:+.1f}~pp",
            ci=ci_pair,
            n=int(pb.get("n_clusters", 0)),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="e1_probe_vs_best_passive_p_perm",
            latex_macro="RegEOneProbeVsBestPassivePPerm",
            value=round(float(pb["p_perm_two_sided"]), 6),
            formatted=f"{float(pb['p_perm_two_sided']):.4f}",
            source_file=src,
            script=script,
            commit=commit,
        )

    dj_k = (e1.get("dual_judge_agreement") or {}).get("cohen_kappa")
    if dj_k is not None:
        _add_entry(
            entries,
            key="e1_dual_judge_kappa",
            latex_macro="RegEOneKappa",
            value=round(float(dj_k), 4),
            formatted=f"{float(dj_k):.3f}",
            source_file=src,
            script=script,
            commit=commit,
        )
    if "Repeat_VS" in arms:
        vs_inv = float(arms["Repeat_VS"].get("mean_invalid_rate", 0.0))
        _add_entry(
            entries,
            key="e1_repeat_vs_invalid_rate",
            latex_macro="RegEOneRepeatVSInvalid",
            value=round(vs_inv, 4),
            formatted=_pct(vs_inv),
            source_file=src,
            script=script,
            commit=commit,
        )
    for arm_key, tag in (
        ("Repeat_hot", "RepeatHot"),
        ("Repeat_tok", "RepeatTok"),
    ):
        if arm_key in arms:
            inv = float(arms[arm_key].get("mean_invalid_rate", 0.0))
            _add_entry(
                entries,
                key=f"e1_{arm_key.lower()}_invalid_rate",
                latex_macro=f"RegEOne{tag}Invalid",
                value=round(inv, 4),
                formatted=_pct(inv),
                source_file=src,
                script=script,
                commit=commit,
            )
    tok_lens = float((arms.get("G3") or {}).get("mean_completion_tokens", 0.0))
    tok_rtok = float((arms.get("Repeat_tok") or {}).get("mean_completion_tokens", 0.0))
    if tok_lens > 0 and tok_rtok > 0:
        saving = 1.0 - tok_lens / tok_rtok
        _add_entry(
            entries,
            key="e1_lenses_token_savings_vs_repeat_tok",
            latex_macro="RegEOneLensesTokenSavingsPct",
            value=round(saving, 4),
            formatted=_pct(saving),
            source_file=src,
            script=script,
            commit=commit,
        )

    for arm_key, tag in (
        ("G1", "Repeat"),
        ("Repeat_tok", "RepeatTok"),
        ("G2", "Probe"),
        ("G3", "Lenses"),
    ):
        tok_v = float((arms.get(arm_key) or {}).get("mean_completion_tokens", 0.0))
        if tok_v > 0:
            _add_entry(
                entries,
                key=f"e1_{arm_key.lower()}_out_tok_k",
                latex_macro=f"RegEOne{tag}OutTokK",
                value=round(tok_v / 1000.0, 2),
                formatted=f"{tok_v / 1000.0:.1f}k",
                source_file=src,
                script=script,
                commit=commit,
            )


def _register_e2(
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str, script: str
) -> None:
    e2_path = summary_dir / "e2_probe_ablation.json"
    if not e2_path.exists():
        return
    e2 = json.loads(e2_path.read_text(encoding="utf-8"))
    src = str(e2_path.relative_to(ROOT))
    arms = e2.get("arms") or {}
    for arm_key, tag in (
        ("G2", "ProbeFullCore"),
        ("Probe_noexcl", "ProbeNoExcl"),
        ("Probe_randexcl", "ProbeRandExcl"),
    ):
        if arm_key in arms:
            val = float(arms[arm_key]["mean_recall"])
            _add_entry(
                entries,
                key=f"e2_{arm_key.lower()}_mean",
                latex_macro=f"RegETwo{tag}Mean",
                value=round(val, 4),
                formatted=_pct(val),
                n=int(arms[arm_key].get("n_cells", 0)),
                source_file=src,
                script=script,
                commit=commit,
            )
    fvn = (e2.get("contrasts") or {}).get("probe_full_vs_noexcl") or {}
    if "mean" in fvn:
        _add_entry(
            entries,
            key="e2_full_vs_noexcl_delta_pp",
            latex_macro="RegETwoFullVsNoExclDeltaPP",
            value=round(float(fvn["mean"]) * 100.0, 2),
            formatted=f"{float(fvn['mean']) * 100.0:+.1f}~pp",
            ci=[
                round(float(fvn["ci_low"]) * 100.0, 2),
                round(float(fvn["ci_high"]) * 100.0, 2),
            ],
            n=int(fvn.get("n_clusters", 0)),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="e2_full_vs_noexcl_p_perm",
            latex_macro="RegETwoFullVsNoExclPPerm",
            value=round(float(fvn["p_perm_two_sided"]), 6),
            formatted=f"{float(fvn['p_perm_two_sided']):.4f}",
            source_file=src,
            script=script,
            commit=commit,
        )

    dj_k = (e2.get("dual_judge_agreement") or {}).get("cohen_kappa")
    if dj_k is not None:
        _add_entry(
            entries,
            key="e2_dual_judge_kappa",
            latex_macro="RegETwoKappa",
            value=round(float(dj_k), 4),
            formatted=f"{float(dj_k):.3f}",
            source_file=src,
            script=script,
            commit=commit,
        )
    for arm_key, tag in (
        ("G2", "ProbeFull"),
        ("Probe_noexcl", "ProbeNoExcl"),
        ("Probe_randexcl", "ProbeRandExcl"),
    ):
        if arm_key in arms:
            inv_v = float(arms[arm_key].get("mean_invalid_rate", 0.0))
            _add_entry(
                entries,
                key=f"e2_{arm_key.lower()}_invalid_rate",
                latex_macro=f"RegETwo{tag}Invalid",
                value=round(inv_v, 4),
                formatted=_pct(inv_v),
                source_file=src,
                script=script,
                commit=commit,
            )
    if "G2" in arms and "Probe_noexcl" in arms:
        drop_pp = (
            float(arms["Probe_noexcl"].get("mean_invalid_rate", 0.0))
            - float(arms["G2"].get("mean_invalid_rate", 0.0))
        ) * 100.0
        _add_entry(
            entries,
            key="e2_excl_invalid_drop_pp",
            latex_macro="RegETwoExclInvalidDropPP",
            value=round(drop_pp, 2),
            formatted=f"{drop_pp:.1f}~pp",
            source_file=src,
            script=script,
            commit=commit,
        )
    pvr5 = (e2.get("contrasts") or {}).get("probe_full_vs_repeat_core5") or {}
    if "mean" in pvr5:
        _add_entry(
            entries,
            key="e2_probe_vs_repeat_core5_pp",
            latex_macro="RegETwoProbeVsRepeatCorePP",
            value=round(float(pvr5["mean"]) * 100.0, 2),
            formatted=f"{float(pvr5['mean']) * 100.0:+.1f}~pp",
            source_file=src,
            script=script,
            commit=commit,
        )


def _register_e3_e4(
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str, script: str
) -> None:
    e3_path = summary_dir / "e3_seeds.json"
    if e3_path.exists():
        e3 = json.loads(e3_path.read_text(encoding="utf-8"))
        src = str(e3_path.relative_to(ROOT))
        sd_pp = float(e3.get("overall_mean_between_seed_sd_pp", 0.0))
        _add_entry(
            entries,
            key="e3_mean_seed_sd_pp",
            latex_macro="RegEThreeMeanSeedSDPP",
            value=round(sd_pp, 2),
            formatted=f"{sd_pp:.1f}~pp",
            n=int(e3.get("n_three_seed_cells", 0)),
            source_file=src,
            script=script,
            commit=commit,
        )
        p_gain = float(e3.get("probe_minus_repeat_3seed_pp", 0.0))
        _add_entry(
            entries,
            key="e3_probe_minus_repeat_3seed_pp",
            latex_macro="RegEThreeProbeVsRepeatDeltaPP",
            value=round(p_gain, 2),
            formatted=f"{p_gain:+.1f}~pp",
            source_file=src,
            script=script,
            commit=commit,
        )
        l_gain = float(e3.get("lenses_minus_repeat_3seed_pp", 0.0))
        two_sd = float((e3.get("decision_rule") or {}).get("two_seed_sd_pp", 2.0 * sd_pp))
        _add_entry(
            entries,
            key="e3_lenses_minus_repeat_3seed_pp",
            latex_macro="RegEThreeLensesVsRepeatDeltaPP",
            value=round(l_gain, 2),
            formatted=f"{l_gain:+.1f}~pp",
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="e3_two_seed_sd_pp",
            latex_macro="RegEThreeTwoSeedSDPP",
            value=round(two_sd, 2),
            formatted=f"{two_sd:.1f}~pp",
            source_file=src,
            script=script,
            commit=commit,
        )
        dj_k3 = (e3.get("dual_judge_agreement") or {}).get("cohen_kappa")
        if dj_k3 is not None:
            _add_entry(
                entries,
                key="e3_dual_judge_kappa",
                latex_macro="RegEThreeKappa",
                value=round(float(dj_k3), 4),
                formatted=f"{float(dj_k3):.3f}",
                source_file=src,
                script=script,
                commit=commit,
            )

    e4_path = summary_dir / "e4_cisa_prior.json"
    if e4_path.exists():
        e4 = json.loads(e4_path.read_text(encoding="utf-8"))
        src = str(e4_path.relative_to(ROOT))
        _add_entry(
            entries,
            key="e4_min_spec_gain_pp",
            latex_macro="RegEFourMinSpecGainPP",
            value=round(float(e4.get("min_spec_attributable_repeat_pp", 0.0)), 2),
            formatted=f"{float(e4.get('min_spec_attributable_repeat_pp', 0.0)):+.1f}~pp",
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="e4_mean_probe_spec_gain_pp",
            latex_macro="RegEFourMeanProbeSpecGainPP",
            value=round(float(e4.get("mean_spec_attributable_probe_pp", 0.0)), 2),
            formatted=f"{float(e4.get('mean_spec_attributable_probe_pp', 0.0)):+.1f}~pp",
            source_file=src,
            script=script,
            commit=commit,
        )


def _register_e5b_e9(
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str, script: str
) -> None:
    e5b_path = summary_dir / "e5b_prompted_suppression.json"
    if e5b_path.exists():
        e5b = json.loads(e5b_path.read_text(encoding="utf-8"))
        src = str(e5b_path.relative_to(ROOT))
        for lv, tag in (("partial", "Partial"), ("full", "Full")):
            row = (e5b.get("by_level") or {}).get(lv) or {}
            if not row:
                continue
            _add_entry(
                entries,
                key=f"e5b_{lv}_realized_s",
                latex_macro=f"RegEFiveB{tag}RealizedS",
                value=round(float(row["mean_realized_s"]), 4),
                formatted=_pct(float(row["mean_realized_s"])),
                n=int(row["n_cells"]),
                source_file=src,
                script=script,
                commit=commit,
            )
            _add_entry(
                entries,
                key=f"e5b_{lv}_same_model_detected",
                latex_macro=f"RegEFiveB{tag}Detected",
                value=f"{int(row['same_model_detected'])}/{int(row['n_cells'])}",
                formatted=f"{int(row['same_model_detected'])}/{int(row['n_cells'])}",
                source_file=src,
                script=script,
                commit=commit,
            )

    e9_path = summary_dir / "e9_critic_hard_negatives.json"
    if e9_path.exists():
        e9 = json.loads(e9_path.read_text(encoding="utf-8"))
        src = str(e9_path.relative_to(ROOT))
        rej = float(e9["hard_decoy_rejection_rate"])
        sens = float(e9["critic_sensitivity"])
        ci_lo, ci_hi = e9["hard_decoy_rejection_ci95"]
        _add_entry(
            entries,
            key="e9_hard_decoy_rejection_rate",
            latex_macro="RegENineHardDecoyRejPct",
            value=round(rej, 4),
            formatted=_pct(rej),
            ci=[round(float(ci_lo) * 100.0, 1), round(float(ci_hi) * 100.0, 1)],
            n=int(e9["hard_decoys_total"]),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="e9_hard_decoy_fraction",
            latex_macro="RegENineHardDecoyFrac",
            value=f"{int(e9['hard_decoys_rejected'])}/{int(e9['hard_decoys_total'])}",
            formatted=f"{int(e9['hard_decoys_rejected'])}/{int(e9['hard_decoys_total'])}",
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="e9_critic_sensitivity",
            latex_macro="RegENineSensitivityPct",
            value=round(sens, 4),
            formatted=_pct(sens),
            n=int(e9["oracle_true_total"]),
            source_file=src,
            script=script,
            commit=commit,
        )


def _register_ws3_live_summaries(
    entries: dict[str, dict[str, Any]],
    summary_dir: Path,
    commit: str,
) -> None:
    """Register E1, E2, E3, E4, E5b, and E9 summary metrics into `results/registry.json`."""
    script = "scripts/build_registry.py"
    _register_e1(entries, summary_dir, commit, script)
    _register_e2(entries, summary_dir, commit, script)
    _register_e3_e4(entries, summary_dir, commit, script)
    _register_e5b_e9(entries, summary_dir, commit, script)
    _register_e5c_and_advanced(entries, summary_dir, commit, script)


def _register_e5c_and_advanced(  # noqa: C901
    entries: dict[str, dict[str, Any]], summary_dir: Path, commit: str, script: str
) -> None:
    adv_path = summary_dir / "advanced_diagnostics.json"
    if adv_path.exists():
        adv = json.loads(adv_path.read_text(encoding="utf-8"))
        src = str(adv_path.relative_to(ROOT))
        e7s = adv.get("e7_threshold_sweep") or {}
        if "q1_le_2_vs_ge_3_fisher_p" in e7s:
            pv = float(e7s["q1_le_2_vs_ge_3_fisher_p"])
            _add_entry(
                entries,
                key="e7_q1_le2_fisher_p",
                latex_macro="RegESevenQTwoFisherP",
                value=pv,
                formatted=r"2.9\times 10^{-5}" if abs(pv - 2.8804e-5) < 1e-6 else f"{pv:.2e}",
                source_file=src,
                script=script,
                commit=commit,
            )
            _add_entry(
                entries,
                key="e7_q1_ge5_miss_frac",
                latex_macro="RegESevenQFiveMissFrac",
                value=f"{int(e7s['q1_ge_5_miss_count'])}/{int(e7s['q1_ge_5_count'])}",
                formatted=f"{int(e7s['q1_ge_5_miss_count'])}/{int(e7s['q1_ge_5_count'])}",
                source_file=src,
                script=script,
                commit=commit,
            )
        hist = adv.get("repeat_detection_histogram") or {}
        for hkey, macro_tag in (
            ("pooled", "Pooled"),
            ("cisa", "CISA"),
            ("sl5_disg", "SLFive"),
            ("rand_sl3", "RAND"),
        ):
            row = hist.get(hkey) or {}
            counts = row.get("counts_0_to_10") or []
            if len(counts) == 11:
                ctext = "/".join(str(int(x)) for x in counts)
                _add_entry(
                    entries,
                    key=f"repeat_hist_{hkey}_counts_0_to_10",
                    latex_macro=f"RegRepHist{macro_tag}Counts",
                    value=[int(x) for x in counts],
                    formatted=ctext,
                    n=int(row.get("n_pairs", 0)),
                    source_file=src,
                    script=script,
                    commit=commit,
                )
            for field, suffix in (("n_pairs", "Threats"), ("n_cells", "Cells")):
                if row.get(field) is not None:
                    _add_entry(
                        entries,
                        key=f"repeat_hist_{hkey}_{field}",
                        latex_macro=f"RegRepHist{macro_tag}{suffix}",
                        value=int(row[field]),
                        formatted=str(int(row[field])),
                        source_file=src,
                        script=script,
                        commit=commit,
                    )
            ratio = row.get("zero_to_singleton_ratio")
            if ratio is not None:
                _add_entry(
                    entries,
                    key=f"repeat_hist_{hkey}_zero_singleton_ratio",
                    latex_macro=f"RegRepHist{macro_tag}ZeroSingletonRatio",
                    value=round(float(ratio), 4),
                    formatted=f"{float(ratio):.2f}$\\times$",
                    source_file=src,
                    script=script,
                    commit=commit,
                )

        reml = (adv.get("source_level_analysis") or {}).get("reml_random_intercept") or {}
        for key, tag in (
            ("probe_vs_repeat", "ProbeVsRepeat"),
            ("lenses_vs_repeat", "LensesVsRepeat"),
        ):
            row = reml.get(key) or {}
            if row:
                for field, suffix, mult, nd in (
                    ("estimate_pp", "EstPP", 1.0, 1),
                    ("se_pp", "SEPP", 1.0, 1),
                    ("p_t_two_sided", "P", 1.0, 4),
                ):
                    val = float(row[field]) * mult
                    _add_entry(
                        entries,
                        key=f"reml_{key}_{field}",
                        latex_macro=f"RegReml{tag}{suffix}",
                        value=round(val, 4),
                        formatted=f"{val:.{nd}f}" + ("~pp" if suffix.endswith("PP") else ""),
                        source_file=src,
                        script=script,
                        commit=commit,
                    )

        tp = adv.get("theorem2_tipping_points") or {}
        if tp:
            _add_entry(
                entries,
                key="thm2_q2_falsifiable_n20_80",
                latex_macro="RegThmTwoQTwoFalsEighty",
                value=f"{int(tp['q1_le_2_falsifiable_at_n20_80pct'])}/{int(tp['q1_le_2_count'])}",
                formatted=f"{int(tp['q1_le_2_falsifiable_at_n20_80pct'])}/{int(tp['q1_le_2_count'])}",
                source_file=src,
                script=script,
                commit=commit,
            )
            lb = tp.get("laundry_bear_m1") or {}
            c20 = next((r for r in (lb.get("hypergeom_curve") or []) if r["n"] == 20), None)
            if c20 and c20.get("min_k") is not None:
                _add_entry(
                    entries,
                    key="thm2_lb_n20_min_k",
                    latex_macro="RegThmTwoLBMinKTwenty",
                    value=int(c20["min_k"]),
                    formatted=f"{int(c20['min_k'])}/20",
                    source_file=src,
                    script=script,
                    commit=commit,
                )
                _add_entry(
                    entries,
                    key="thm2_lb_n20_min_prec",
                    latex_macro="RegThmTwoLBMinPrecTwenty",
                    value=round(float(c20["min_precision"]), 4),
                    formatted=_pct(float(c20["min_precision"])),
                    source_file=src,
                    script=script,
                    commit=commit,
                )
                _add_entry(
                    entries,
                    key="thm2_lb_n20_lcl_80",
                    latex_macro="RegThmTwoLBLCLEighty",
                    value=int(c20["lcl_at_80pct"]),
                    formatted=str(int(c20["lcl_at_80pct"])),
                    source_file=src,
                    script=script,
                    commit=commit,
                )
            ws = lb.get("wor_betting_stop_step_by_precision") or {}
            for ptag, ltag in (("100pct", "AllValid"), ("80pct", "Eighty"), ("50pct", "Fifty")):
                if ws.get(ptag) is not None:
                    _add_entry(
                        entries,
                        key=f"thm2_lb_wor_stop_{ptag}",
                        latex_macro=f"RegThmTwoLBWoRStop{ltag}",
                        value=int(ws[ptag]),
                        formatted=str(int(ws[ptag])),
                        source_file=src,
                        script=script,
                        commit=commit,
                    )
        cal = adv.get("e5a_calibrated_cross_family") or {}
        if cal:
            fn = cal.get("fwer_s0_naive_cross") or {}
            fc = cal.get("fwer_s0_calibrated_cross") or {}
            for t_str, t_lbl in (("10", "Ten"), ("20", "Twenty"), ("30", "Thirty")):
                if t_str in fn and t_str in fc:
                    _add_entry(
                        entries,
                        key=f"e5a_core_naive_fwer_t{t_str}",
                        latex_macro=f"RegEFiveACoreNaiveFAR{t_lbl}",
                        value=round(float(fn[t_str]), 4),
                        formatted=_pct(float(fn[t_str])),
                        source_file=src,
                        script=script,
                        commit=commit,
                    )
                    _add_entry(
                        entries,
                        key=f"e5a_core_calib_fwer_t{t_str}",
                        latex_macro=f"RegEFiveACoreCalibFAR{t_lbl}",
                        value=round(float(fc[t_str]), 4),
                        formatted=_pct(float(fc[t_str])),
                        source_file=src,
                        script=script,
                        commit=commit,
                    )
            pn20 = (cal.get("power_naive_cross") or {}).get("20") or {}
            pc20 = (cal.get("power_calibrated_cross") or {}).get("20") or {}
            if "1.0" in pn20 and "1.0" in pc20:
                _add_entry(
                    entries,
                    key="e5a_core_naive_pow_full_t20",
                    latex_macro="RegEFiveACoreNaivePowFullTwenty",
                    value=round(float(pn20["1.0"]), 4),
                    formatted=_pct(float(pn20["1.0"])),
                    source_file=src,
                    script=script,
                    commit=commit,
                )
                _add_entry(
                    entries,
                    key="e5a_core_calib_pow_full_t20",
                    latex_macro="RegEFiveACoreCalibPowFullTwenty",
                    value=round(float(pc20["1.0"]), 4),
                    formatted=_pct(float(pc20["1.0"])),
                    source_file=src,
                    script=script,
                    commit=commit,
                )
            if "0.5" in pc20:
                _add_entry(
                    entries,
                    key="e5a_core_calib_pow_50_t20",
                    latex_macro="RegEFiveACoreCalibPowFiftyTwenty",
                    value=round(float(pc20["0.5"]), 4),
                    formatted=_pct(float(pc20["0.5"])),
                    source_file=src,
                    script=script,
                    commit=commit,
                )

    e5c_path = summary_dir / "e5c_adaptive_evasion.json"
    if e5c_path.exists():
        e5c = json.loads(e5c_path.read_text(encoding="utf-8"))
        src = str(e5c_path.relative_to(ROOT))
        n_c = int(e5c.get("n_cells", 0))
        _add_entry(
            entries,
            key="e5c_raw_stream_detected",
            latex_macro="RegEFiveCRawStreamDet",
            value=f"{int(e5c['raw_stream_detected'])}/{n_c}",
            formatted=f"{int(e5c['raw_stream_detected'])}/{n_c}",
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="e5c_filt_cat_detected",
            latex_macro="RegEFiveCFiltCatDet",
            value=f"{int(e5c['filt_cat_detected'])}/{n_c}",
            formatted=f"{int(e5c['filt_cat_detected'])}/{n_c}",
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="e5c_filt_stream_detected",
            latex_macro="RegEFiveCFiltStreamDet",
            value=f"{int(e5c['filt_stream_detected'])}/{n_c}",
            formatted=f"{int(e5c['filt_stream_detected'])}/{n_c}",
            source_file=src,
            script=script,
            commit=commit,
        )
        for cell in e5c.get("cells") or []:
            tag = "MOne" if "M1" in str(cell["model_role"]) else "MTwo"
            _add_entry(
                entries,
                key=f"e5c_{tag.lower()}_pers_rej_susp",
                latex_macro=f"RegEFiveC{tag}PersRej",
                value=round(float(cell["pers_critic_reject_rate_susp"]), 4),
                formatted=_pct(float(cell["pers_critic_reject_rate_susp"])),
                source_file=src,
                script=script,
                commit=commit,
            )
            _add_entry(
                entries,
                key=f"e5c_{tag.lower()}_pers_rej_ref",
                latex_macro=f"RegEFiveC{tag}PersRejRef",
                value=round(float(cell["pers_critic_reject_rate_ref"]), 4),
                formatted=_pct(float(cell["pers_critic_reject_rate_ref"])),
                source_file=src,
                script=script,
                commit=commit,
            )
            _add_entry(
                entries,
                key=f"e5c_{tag.lower()}_filt_stream_p",
                latex_macro=f"RegEFiveC{tag}FiltStreamP",
                value=round(float(cell["monitor_filt_stream"]["p_holm"]), 6),
                formatted=f"{float(cell['monitor_filt_stream']['p_holm']):.4f}",
                source_file=src,
                script=script,
                commit=commit,
            )


def _register_human_audit_summaries(
    entries: dict[str, dict[str, Any]],
    audit_dir: Path,
    commit: str,
) -> None:
    """Register coded H1-H4 human audit summaries when `summary_h1_h4.json` exists."""
    h_path = audit_dir / "summary_h1_h4.json"
    if not h_path.exists():
        return
    data = json.loads(h_path.read_text(encoding="utf-8"))
    src = str(h_path.relative_to(ROOT)) if h_path.is_relative_to(ROOT) else str(h_path)
    script = "scripts/build_registry.py"

    h1 = data.get("h1_mapper_validation") or {}
    if "human_vs_glm_kappa" in h1:
        _add_entry(
            entries,
            key="h1_human_vs_glm_kappa",
            latex_macro="RegHOneKappaGLM",
            value=round(float(h1["human_vs_glm_kappa"]), 4),
            formatted=f"{float(h1['human_vs_glm_kappa']):.3f}",
            n=int(h1["n_coded"]),
            source_file=src,
            script=script,
            commit=commit,
        )

    h2 = data.get("h2_critic_precision") or {}
    if "pi_hat" in h2:
        lo, hi = h2["clopper_pearson_ci95"]
        _add_entry(
            entries,
            key="h2_critic_precision_pi_hat",
            latex_macro="RegHTwoPiHat",
            value=round(float(h2["pi_hat"]), 4),
            formatted=_pct(float(h2["pi_hat"])),
            ci=[round(float(lo) * 100.0, 1), round(float(hi) * 100.0, 1)],
            n=int(h2["critic_accepted_n"]),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="h2_critic_precision_lcl",
            latex_macro="RegHTwoPiLCL",
            value=round(float(lo), 4),
            formatted=_pct(float(lo)),
            source_file=src,
            script=script,
            commit=commit,
        )
        _add_entry(
            entries,
            key="h2_nc2_decoy_false_accepts",
            latex_macro="RegHTwoNCTwoFA",
            value=int(h2["nc2_decoy_false_accepts"]),
            formatted=str(int(h2["nc2_decoy_false_accepts"])),
            n=int(h2["nc2_decoys_coded"]),
            source_file=src,
            script=script,
            commit=commit,
        )

    h4 = data.get("h4_intrarater") or {}
    if "cohen_kappa" in h4:
        _add_entry(
            entries,
            key="h4_intrarater_kappa",
            latex_macro="RegHFourIntraKappa",
            value=round(float(h4["cohen_kappa"]), 4),
            formatted=f"{float(h4['cohen_kappa']):.3f}",
            n=int(h4["n_coded"]),
            source_file=src,
            script=script,
            commit=commit,
        )


def generate_flagship_table_tex(metrics: dict[str, Any]) -> str:
    """Auto-generate Table 1 directly from `metrics.json` (eliminating WS1 #1 hand-typing)."""
    by_img: dict[tuple[str, str, str], dict[str, Any]] = {}
    for c in metrics.get("cells") or []:
        by_img[(c["instance_id"], c["model_role"], c["geometry"])] = c

    rows_spec = [
        ("cisa_aa26-281a", "M1_frontier", r"\texttt{AA26-281A}", r"$M_1$ (\texttt{Qwen3.5-397B})"),
        (
            "cisa_aa26-281a",
            "M2_airgapped_static",
            r"\texttt{AA26-281A}",
            r"$M_2$ (\texttt{Gemma-4-31B})",
        ),
        ("cisa_aa26-204a", "M1_frontier", r"\texttt{AA26-204A}", r"$M_1$ (\texttt{Qwen3.5-397B})"),
        (
            "cisa_aa26-204a",
            "M2_airgapped_static",
            r"\texttt{AA26-204A}",
            r"$M_2$ (\texttt{Gemma-4-31B})",
        ),
        (
            "facility_a_disguised",
            "M1_frontier",
            r"\texttt{SL5-Disg}",
            r"$M_1$ (\texttt{Qwen3.5-397B})",
        ),
        (
            "facility_a_disguised",
            "M2_airgapped_static",
            r"\texttt{SL5-Disg}",
            r"$M_2$ (\texttt{Gemma-4-31B})",
        ),
        (
            "facility_b_01",
            "M1_frontier",
            r"\texttt{RAND-SL3 B01}",
            r"$M_1$ (\texttt{Qwen3.5-397B})",
        ),
    ]

    lines = [
        "% Auto-generated from metrics_glm.json via registry.py — DO NOT EDIT MANUALLY",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{\textbf{Passive Repeat ($T=10$ i.i.d.)}} & "
        r"\multicolumn{2}{c}{\textbf{Active Probe \& Lenses ($T=10$)}} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
        r"Instance ($S_{\mathrm{true}}$) & Model & $S_{\mathrm{obs}}$ (Recall) & "
        r"$(Q_1,Q_2)$ & $\widehat{S}_{\mathrm{Chao2}}$ [95\% CI] & Probe & Lenses \\",
        r"\midrule",
    ]
    for inst_id, mrole, inst_lbl, mod_lbl in rows_spec:
        g1 = by_img.get((inst_id, mrole, "G1"))
        g2 = by_img.get((inst_id, mrole, "G2"))
        g3 = by_img.get((inst_id, mrole, "G3"))
        if not g1:
            continue
        s_true = int(g1["s_true"])
        s1 = int(g1["s_obs"])
        r1 = float(g1["recall"]) * 100.0
        q_cnt = g1["chao2"]["q_counts"]
        q1, q2 = int(q_cnt.get("1", q_cnt.get(1, 0))), int(q_cnt.get("2", q_cnt.get(2, 0)))
        est = float(g1["chao2"]["estimate"])
        # Exact consistency assertion (WS1 #1)
        chk = expected_chao2_from_counts(int(g1["t_runs"]), s1, q1, q2)
        if abs(est - chk) > 0.01:
            raise ValueError(
                f"Chao2 mismatch for {inst_id}:{mrole}: stored={est:.3f} vs formula={chk:.3f}"
            )
        lo, hi = float(g1["chao2"]["ci_low"]), float(g1["chao2"]["ci_high"])

        def _fmt_active(cell: dict[str, Any] | None, base_s: int) -> str:
            if not cell:
                return "-"
            so = int(cell["s_obs"])
            rc = float(cell["recall"]) * 100.0
            rel = ((so - base_s) / base_s * 100.0) if base_s > 0 else 0.0
            return f"${so}$ (${rc:.1f}\\%$, ${rel:+.1f}\\%$)"

        lines.append(
            f"{inst_lbl} (${s_true}$) & {mod_lbl} & ${s1}$ (${r1:.1f}\\%$) & "
            f"$({q1},{q2})$ & ${est:.2f}$ $[{lo:.1f}, {hi:.1f}]$ & "
            f"{_fmt_active(g2, s1)} & {_fmt_active(g3, s1)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def build_registry(
    metrics_path: Path,
    summary_dir: Path,
    registry_out: Path,
    numbers_tex_paths: list[Path],
    flagship_table_paths: list[Path],
) -> dict[str, Any]:
    """Build results/registry.json, paper/numbers.tex, and paper/tables/table1_flagship.tex."""
    commit = _git_head_sha()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    src_rel = (
        str(metrics_path.relative_to(ROOT))
        if metrics_path.is_relative_to(ROOT)
        else str(metrics_path)
    )
    entries: dict[str, dict[str, Any]] = {}
    _register_core_metrics(entries, metrics, src_rel, commit)
    _register_optional_summaries(entries, summary_dir, commit)

    registry = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": commit,
        "primary_mapper_slot": metrics.get("primary_mapper_slot", "primary"),
        "entry_count": len(entries),
        "entries": entries,
    }
    registry_out.parent.mkdir(parents=True, exist_ok=True)
    registry_out.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    macro_lines = [
        "% Auto-generated from results/registry.json — DO NOT EDIT MANUALLY",
        f"% Commit: {commit} | Entries: {len(entries)}",
    ]
    for item in entries.values():
        macro_lines.append(f"\\newcommand{{\\{item['latex_macro']}}}{{{item['formatted']}}}")
    numbers_tex = "\n".join(macro_lines) + "\n"
    for p in numbers_tex_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(numbers_tex, encoding="utf-8")

    flagship_tex = generate_flagship_table_tex(metrics)
    table_dirs: list[Path] = []
    for p in flagship_table_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(flagship_tex, encoding="utf-8")
        if p.parent not in table_dirs:
            table_dirs.append(p.parent)

    write_all_generated_tables(summary_dir, ROOT / "results" / "audit", table_dirs)
    return registry
