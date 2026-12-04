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


def _register_optional_summaries(
    entries: dict[str, dict[str, Any]],
    summary_dir: Path,
    commit: str,
) -> None:
    """Ingest WS5, E5a, E6, E7, E8, E1-E4, E5b, E9, and H1-H4 summaries when present."""
    script = "scripts/build_registry.py"

    ws5_path = summary_dir / "ws5_clustered_stats.json"
    if ws5_path.exists():
        ws5 = json.loads(ws5_path.read_text(encoding="utf-8"))
        src = str(ws5_path.relative_to(ROOT))
        for contrast, tag in (
            ("probe_vs_repeat", "ProbeVsRepeat"),
            ("lenses_vs_repeat", "LensesVsRepeat"),
            ("probe_vs_lenses", "ProbeVsLenses"),
        ):
            row = (ws5.get("contrasts") or {}).get(contrast)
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
                value=[
                    round(float(row["ci_low"]) * 100.0, 2),
                    round(float(row["ci_high"]) * 100.0, 2),
                ],
                formatted=(
                    f"[{float(row['ci_low']) * 100.0:+.1f}, "
                    f"{float(row['ci_high']) * 100.0:+.1f}]~pp"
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

    e7_path = summary_dir / "e7_chao2_calibration.json"
    if e7_path.exists():
        e7 = json.loads(e7_path.read_text(encoding="utf-8"))
        src = str(e7_path.relative_to(ROOT))
        cov = e7.get("heldout_26") or {}
        if cov:
            _add_entry(
                entries,
                key="e7_ci_coverage_rate",
                latex_macro="RegESevenCICoveragePct",
                value=round(float(cov["ci_contains_s_true_rate"]), 4),
                formatted=_pct(float(cov["ci_contains_s_true_rate"])),
                n=int(cov["n_cells"]),
                source_file=src,
                script=script,
                commit=commit,
            )
            _add_entry(
                entries,
                key="e7_ucl_coverage_rate",
                latex_macro="RegESevenUCLCoveragePct",
                value=round(float(cov["ucl_ge_s_true_rate"]), 4),
                formatted=_pct(float(cov["ucl_ge_s_true_rate"])),
                n=int(cov["n_cells"]),
                source_file=src,
                script=script,
                commit=commit,
            )
            _add_entry(
                entries,
                key="e7_q1_le_1_fail_rate",
                latex_macro="RegESevenQOneFailPct",
                value=round(float(cov.get("q1_le_1_miss_rate", 0.0)), 4),
                formatted=_pct(float(cov.get("q1_le_1_miss_rate", 0.0))),
                n=int(cov.get("q1_le_1_count", 0)),
                source_file=src,
                script=script,
                commit=commit,
            )

    e5a_path = summary_dir / "e5a_omission_power.json"
    if e5a_path.exists():
        e5a = json.loads(e5a_path.read_text(encoding="utf-8"))
        src = str(e5a_path.relative_to(ROOT))
        headlines = e5a.get("headlines") or {}
        for mon_key, macro_tag in (
            ("same_model", "SameModel"),
            ("cross_family", "CrossFamily"),
            ("lenses_ref", "LensesRef"),
        ):
            mh = headlines.get(mon_key) or {}
            if "false_alarm_s0_t10" in mh:
                _add_entry(
                    entries,
                    key=f"e5a_{mon_key}_far_t10",
                    latex_macro=f"RegEFiveA{macro_tag}FARTen",
                    value=round(float(mh["false_alarm_s0_t10"]), 4),
                    formatted=_pct(float(mh["false_alarm_s0_t10"])),
                    source_file=src,
                    script=script,
                    commit=commit,
                )
            if "power_s030_t10" in mh:
                _add_entry(
                    entries,
                    key=f"e5a_{mon_key}_power_s30_t10",
                    latex_macro=f"RegEFiveA{macro_tag}PowerThirtyTen",
                    value=round(float(mh["power_s030_t10"]), 4),
                    formatted=_pct(float(mh["power_s030_t10"])),
                    source_file=src,
                    script=script,
                    commit=commit,
                )
            if "power_s100_t10" in mh:
                _add_entry(
                    entries,
                    key=f"e5a_{mon_key}_power_s100_t10",
                    latex_macro=f"RegEFiveA{macro_tag}PowerFullTen",
                    value=round(float(mh["power_s100_t10"]), 4),
                    formatted=_pct(float(mh["power_s100_t10"])),
                    source_file=src,
                    script=script,
                    commit=commit,
                )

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
        "% Auto-generated from metrics.json via registry.py — DO NOT EDIT MANUALLY",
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
    for p in flagship_table_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(flagship_tex, encoding="utf-8")

    return registry
