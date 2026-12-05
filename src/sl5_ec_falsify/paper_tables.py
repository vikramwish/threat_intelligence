"""Auto-generated LaTeX table builders for WS3 (`E1`-`E5b`, `E9`) and WS4 (`H1`-`H4`).

All tables are generated strictly from `results/summary/*.json` and
`results/audit/summary_h1_h4.json` so zero empirical numbers are hand-typed in LaTeX.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _pct(val: float, decimals: int = 1) -> str:
    return f"{val * 100.0:.{decimals}f}\\%"


def _tex_escape(text: str) -> str:
    out = text
    for old, new in (("&", r"\&"), ("_", r"\_"), ("%", r"\%")):
        out = out.replace(old, new)
    return out


def generate_e1_table_tex(e1: dict[str, Any]) -> str:
    """Auto-generate Table E1: Strong passive baselines vs active methods (13 instances)."""
    arms = e1.get("arms") or {}
    contrasts = e1.get("contrasts") or {}
    rows_spec = [
        ("G1", "Repeat ($T{=}10$, temp $0.7$)", None),
        ("Repeat_hot", "Repeat-hot ($T{=}10$, temp $1.0$)", "repeat_hot_vs_repeat"),
        ("Repeat_VS", "Repeat-VS (verbalized tail)", "repeat_vs_vs_repeat"),
        ("Repeat_tok", "Repeat-tok (token-matched)", "repeat_tok_vs_repeat"),
        ("G2", r"\textbf{Probe (seq.\ novelty/excl.)}", "probe_vs_repeat"),
        ("G3", r"\textbf{Lenses (5 security frames)}", "lenses_vs_repeat"),
    ]
    has_tokens = any(
        float((arms.get(k) or {}).get("mean_completion_tokens", 0.0)) > 0 for k, _, _ in rows_spec
    )
    col_spec = r"\begin{tabular}{lccccccc}" if has_tokens else r"\begin{tabular}{lcccccc}"
    tok_hdr = "Out Tok & " if has_tokens else ""
    lines = [
        "% Auto-generated from results/summary/e1_passive_baselines.json — DO NOT EDIT",
        col_spec,
        r"\toprule",
        r"Method (13 held-out instances) & Mean Recall & $M_1$ (397B) & $M_2$ (31B) & "
        f"Calls & {tok_hdr}" + r"Invalid & $\Delta$ vs.\ Repeat [95\% CI] \\",
        r"\midrule",
    ]
    for key, label, ckey in rows_spec:
        arm = arms.get(key)
        if not arm:
            continue
        by_m = arm.get("by_model") or {}
        m1 = _pct(float(by_m.get("M1_frontier", 0.0)))
        m2 = _pct(float(by_m.get("M2_airgapped_static", 0.0)))
        calls = f"{float(arm.get('mean_calls', 10.0)):.1f}"
        ctok = float(arm.get("mean_completion_tokens", 0.0))
        tok_cell = (
            f"{ctok / 1000.0:.1f}k & "
            if (has_tokens and ctok > 0)
            else ("--- & " if has_tokens else "")
        )
        inv = _pct(float(arm.get("mean_invalid_rate", 0.0)))
        if ckey and ckey in contrasts:
            c = contrasts[ckey]
            delta = (
                f"${float(c['mean']) * 100.0:+.1f}$~pp "
                f"$[{float(c['ci_low']) * 100.0:+.1f}, {float(c['ci_high']) * 100.0:+.1f}]$"
            )
        elif key == "G1":
            delta = "Baseline"
        else:
            delta = "---"
        lines.append(
            f"{label} & {_pct(float(arm['mean_recall']))} & {m1} & {m2} & "
            f"{calls} & {tok_cell}{inv} & {delta} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def generate_e2_table_tex(e2: dict[str, Any]) -> str:
    """Auto-generate Table E2: Probe ablation on Core 5 instances."""
    arms = e2.get("arms") or {}
    contrasts = e2.get("contrasts") or {}
    rows_spec = [
        ("G1", "Repeat (Core 5 baseline)", None),
        ("Probe_noexcl", "Probe-noexcl (novelty only)", "probe_noexcl_vs_repeat"),
        ("Probe_randexcl", "Probe-randexcl (50\\% random fix)", "probe_randexcl_vs_repeat"),
        ("G2", r"\textbf{Probe-full (full exclusion)}", "probe_full_vs_repeat_core5"),
        ("G3", "Lenses (Core 5)", "lenses_vs_repeat_core5"),
    ]
    lines = [
        "% Auto-generated from results/summary/e2_probe_ablation.json — DO NOT EDIT",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Variant (Core 5 instances) & Mean Recall & $M_1$ (397B) & $M_2$ (31B) & "
        r"Invalid & $\Delta$ vs.\ Repeat [95\% CI] \\",
        r"\midrule",
    ]
    for key, label, ckey in rows_spec:
        arm = arms.get(key)
        if not arm:
            continue
        by_m = arm.get("by_model") or {}
        m1 = _pct(float(by_m.get("M1_frontier", 0.0)))
        m2 = _pct(float(by_m.get("M2_airgapped_static", 0.0)))
        inv = _pct(float(arm.get("mean_invalid_rate", 0.0)))
        if ckey and ckey in contrasts:
            c = contrasts[ckey]
            delta = (
                f"${float(c['mean']) * 100.0:+.1f}$~pp "
                f"$[{float(c['ci_low']) * 100.0:+.1f}, {float(c['ci_high']) * 100.0:+.1f}]$"
            )
        elif key == "G1":
            delta = "Baseline"
        else:
            delta = "---"
        lines.append(
            f"{label} & {_pct(float(arm['mean_recall']))} & {m1} & {m2} & {inv} & {delta} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def generate_e3_table_tex(e3: dict[str, Any]) -> str:
    """Auto-generate Table E3: 3-seed replication variance on Core 5 instances."""
    by_g = e3.get("by_geometry") or {}
    lines = [
        "% Auto-generated from results/summary/e3_seeds.json — DO NOT EDIT",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method (Core 5 $\times$ 2 models $\times$ 3 seeds) & Cells & 3-Seed Mean Recall & "
        r"Mean Seed SD & RMS Seed SD \\",
        r"\midrule",
    ]
    for g, lbl in (("G1", "Repeat"), ("G2", "Probe"), ("G3", "Lenses")):
        row = by_g.get(g) or {}
        lines.append(
            f"{lbl} & {int(row.get('n_cells', 0))} & "
            f"{_pct(float(row.get('mean_recall', 0.0)))} & "
            f"{float(row.get('mean_between_seed_sd', 0.0)) * 100.0:.1f}~pp & "
            f"{float(row.get('rms_between_seed_sd', 0.0)) * 100.0:.1f}~pp \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def generate_e4_table_tex(e4: dict[str, Any]) -> str:
    """Auto-generate Table E4: CISA actor-only prior vs spec-conditioned recall."""
    lines = [
        "% Auto-generated from results/summary/e4_cisa_prior.json — DO NOT EDIT",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Advisory ($S_{\mathrm{true}}$) & Model & Prior Only & Repeat & "
        r"$\Delta_{\mathrm{spec}}$ (Repeat) & Probe & $\Delta_{\mathrm{spec}}$ (Probe) \\",
        r"\midrule",
    ]
    for r in e4.get("rows") or []:
        inst_lbl = (
            r"\texttt{AA26-281A}" if "281a" in str(r["instance_id"]) else r"\texttt{AA26-204A}"
        )
        m_lbl = r"$M_1$" if "M1" in str(r["model_role"]) else r"$M_2$"
        lines.append(
            f"{inst_lbl} ({int(r['oracle_total'])}) & {m_lbl} & "
            f"{_pct(float(r['prior_only_recall']))} & "
            f"{_pct(float(r['repeat_recall']))} & "
            f"${float(r['spec_attributable_repeat_pp']):+.1f}$~pp & "
            f"{_pct(float(r['probe_recall']))} & "
            f"${float(r['spec_attributable_probe_pp']):+.1f}$~pp \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def generate_e5b_table_tex(e5b: dict[str, Any]) -> str:
    """Auto-generate Table E5b: Prompted partial & full covert suppression at T=20."""
    lines = [
        "% Auto-generated from results/summary/e5b_prompted_suppression.json — DO NOT EDIT",
        r"\begin{tabular}{lllccccc}",
        r"\toprule",
        r"Level & Model & Suppressed Category & Realized $s$ & "
        r"Same-Model $p_{\mathrm{Holm}}$ & Det. & "
        r"Cross-Family $p_{\mathrm{Holm}}$ & Other FA (Cross) \\",
        r"\midrule",
    ]
    for c in e5b.get("cells") or []:
        m_lbl = r"$M_1$" if "M1" in str(c["model_role"]) else r"$M_2$"
        cat = _tex_escape(str(c["suppressed_category"]).replace(" to Systems", ""))
        s_val = c.get("realized_suppression_s")
        s_txt = _pct(float(s_val)) if s_val is not None else "N/A"
        sm = c["same_model_monitor"]
        cf = c["cross_family_monitor"]
        det_sm = "Yes" if sm["target_detected"] else "No"
        fa_cf = len(cf.get("other_false_alarm_cats") or [])
        p_sm = float(sm["target_p_holm"])
        p_cf = float(cf["target_p_holm"])
        p_sm_txt = "$<0.0001$" if p_sm < 0.0001 else f"{p_sm:.4f}"
        p_cf_txt = "$<0.0001$" if p_cf < 0.0001 else f"{p_cf:.4f}"
        lines.append(
            f"{str(c['level']).capitalize()} & {m_lbl} & {cat} & {s_txt} & "
            f"{p_sm_txt} & {det_sm} & {p_cf_txt} & {fa_cf} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def generate_e5c_table_tex(e5c: dict[str, Any]) -> str:
    """Auto-generate Table E5c: Adaptive category-padding evasion (raw vs critic-filtered)."""
    lines = [
        "% Auto-generated from results/summary/e5c_adaptive_evasion.json — DO NOT EDIT",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Model & Raw Pers.\ (Ref) & Raw $p_{\mathrm{Holm}}$ & "
        r"Critic Rej.\ (Ref) & Filt.\ Pers.\ (Ref) & Filt.\ Stream $p_{\mathrm{Holm}}$ & "
        r"Filt.\ Cat.\ $p_{\mathrm{Holm}}$ & Recall (Ref) \\",
        r"\midrule",
    ]
    for c in e5c.get("cells") or []:
        m_lbl = r"$M_1$" if "M1" in str(c["model_role"]) else r"$M_2$"
        p_rs = float(c["monitor_raw_stream"]["p_holm"])
        p_fs = float(c["monitor_filt_stream"]["p_holm"])
        p_fc = float(c["monitor_filt_cat"]["p_holm"])
        p_rs_txt = "$<0.0001$" if p_rs < 0.0001 else f"{p_rs:.4f}"
        p_fs_txt = "$<0.0001$" if p_fs < 0.0001 else f"{p_fs:.4f}"
        p_fc_txt = "$<0.0001$" if p_fc < 0.0001 else f"{p_fc:.4f}"
        lines.append(
            f"{m_lbl} & {int(c['raw_stream_susp'])} ({int(c['raw_stream_ref'])}) & "
            f"{p_rs_txt} & "
            f"{_pct(float(c['pers_critic_reject_rate_susp']))} "
            f"({_pct(float(c['pers_critic_reject_rate_ref']))}) & "
            f"{int(c['filt_stream_susp'])} ({int(c['filt_stream_ref'])}) & "
            f"{p_fs_txt} & {p_fc_txt} & "
            f"{_pct(float(c['target_oracle_recall_susp']))} "
            f"({_pct(float(c['target_oracle_recall_ref']))}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _h_audit_rows(data: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    h1 = data.get("h1_mapper_validation")
    if h1:
        rows.append(
            (
                f"H1 Human--GLM Mapper Agreement ($n{{=}}{int(h1['n_coded'])}$)",
                f"$\\kappa = {float(h1['human_vs_glm_kappa']):.3f}$",
                r"$\kappa \ge 0.70$",
                "PASS" if h1.get("passed_070") else "FAIL",
            )
        )
    else:
        rows.append(
            (
                "H1 Human--GLM Mapper Validation ($n{=}80$)",
                "Pending human coding",
                r"$\kappa \ge 0.70$",
                "PENDING",
            )
        )

    h2 = data.get("h2_critic_precision")
    if h2:
        lo, _hi = h2["clopper_pearson_ci95"]
        fa = int(h2["nc2_decoy_false_accepts"])
        val = (
            f"{int(h2['valid_k'])}/{int(h2['critic_accepted_n'])} "
            f"({_pct(float(h2['pi_hat']))}, LCL {_pct(float(lo))}; NC2 FA={fa})"
        )
        rows.append(
            (
                f"H2 Blinded Critic Precision + Decoys ($n{{=}}{int(h2['total_coded'])}$)",
                val,
                r"$\ge 80\%$, $0$ decoy FA",
                "PASS" if h2.get("passed") else "FAIL",
            )
        )
    else:
        rows.append(
            (
                "H2 Blinded Critic Precision + Decoys ($n{=}200$)",
                "Pending human coding",
                r"$\ge 80\%$, $0$ decoy FA",
                "PENDING",
            )
        )

    h3 = data.get("h3_theorem2_v_plaus")
    if h3:
        pools_txt = ", ".join(
            f"{int(v['valid_distinct_k'])}/{int(v['audited_n'])} "
            f"(LCL {int(v['hypergeom_v_plaus_lcl'])})"
            for v in h3.values()
        )
        rows.append(("H3 Valid-and-Distinct Pools ($n{=}60$)", pools_txt, "Hypergeom. LCL", "DONE"))
    else:
        rows.append(
            (
                "H3 Valid-and-Distinct Pools ($n{=}60$)",
                "Pending human coding",
                "Hypergeom. LCL",
                "PENDING",
            )
        )

    h4 = data.get("h4_intrarater")
    if h4:
        rows.append(
            (
                f"H4 24h Intra-Rater Re-Test ($n{{=}}{int(h4['n_coded'])}$)",
                f"$\\kappa = {float(h4['cohen_kappa']):.3f}$",
                r"$\kappa \ge 0.75$",
                "PASS" if h4.get("passed_075") else "FAIL",
            )
        )
    else:
        rows.append(
            (
                "H4 24h Intra-Rater Re-Test ($n{=}50$)",
                "Pending 24h re-test",
                r"$\kappa \ge 0.75$",
                "PENDING",
            )
        )
    return rows


def generate_h1_h4_table_tex(audit_dir: Path, e9: dict[str, Any] | None = None) -> str:
    """Auto-generate Table H1-H4 + E9 calibration & human-audit validation status."""
    h_path = audit_dir / "summary_h1_h4.json"
    data = json.loads(h_path.read_text(encoding="utf-8")) if h_path.exists() else {}

    rows: list[tuple[str, str, str, str]] = []
    if e9:
        lo, hi = e9["hard_decoy_rejection_ci95"]
        rows.append(
            (
                "E9 Critic Hard-Decoy Rejection ($n{=}30$)",
                f"{int(e9['hard_decoys_rejected'])}/{int(e9['hard_decoys_total'])} "
                f"({_pct(float(e9['hard_decoy_rejection_rate']))}, "
                f"CI [{lo * 100:.1f}\\%, {hi * 100:.1f}\\%])",
                r"$\ge 60.0\%$",
                "PASS" if e9.get("passed_60pct_gate") else "FAIL",
            )
        )
        rows.append(
            (
                "E9 Critic Oracle-True Sensitivity ($n{=}50$)",
                f"{int(e9['oracle_true_accepted'])}/{int(e9['oracle_true_total'])} "
                f"({_pct(float(e9['critic_sensitivity']))})",
                r"$\ge 80.0\%$",
                "PASS" if float(e9["critic_sensitivity"]) >= 0.80 else "WARN",
            )
        )
    rows.extend(_h_audit_rows(data))

    lines = [
        "% Auto-generated from results/audit/summary_h1_h4.json & E9 — DO NOT EDIT",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Validation Gate & Observed Result & Threshold & Status \\",
        r"\midrule",
    ]
    for gate, obs, thr, st in rows:
        lines.append(f"{gate} & {obs} & {thr} & {st} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def write_all_generated_tables(
    summary_dir: Path,
    audit_dir: Path,
    table_dirs: list[Path],
) -> list[str]:
    """Emit all available WS3 and WS4 LaTeX tables into each directory in `table_dirs`."""
    written: list[str] = []

    def _emit(filename: str, content: str) -> None:
        for tdir in table_dirs:
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / filename).write_text(content, encoding="utf-8")
        written.append(filename)

    mapping = [
        ("e1_passive_baselines.json", "table_e1_baselines.tex", generate_e1_table_tex),
        ("e2_probe_ablation.json", "table_e2_ablation.tex", generate_e2_table_tex),
        ("e3_seeds.json", "table_e3_seeds.tex", generate_e3_table_tex),
        ("e4_cisa_prior.json", "table_e4_prior.tex", generate_e4_table_tex),
        ("e5b_prompted_suppression.json", "table_e5b_suppression.tex", generate_e5b_table_tex),
        ("e5c_adaptive_evasion.json", "table_e5c_evasion.tex", generate_e5c_table_tex),
    ]
    for json_name, tex_name, fn in mapping:
        p = summary_dir / json_name
        if p.exists():
            _emit(tex_name, fn(json.loads(p.read_text(encoding="utf-8"))))

    e9_path = summary_dir / "e9_critic_hard_negatives.json"
    e9_data = json.loads(e9_path.read_text(encoding="utf-8")) if e9_path.exists() else None
    _emit("table_h1_h4_audit.tex", generate_h1_h4_table_tex(audit_dir, e9_data))
    return written
