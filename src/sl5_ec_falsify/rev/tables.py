"""LaTeX tables of the revised paper, generated from `rev_*.json` summaries only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

ARM_LABEL = {
    "Repeat": "Repeat ($T{=}10$, temp.\\ 0.7)",
    "Repeat_hot": "Repeat-hot (temp.\\ 1.0)",
    "Repeat_VS": "Repeat-VS (verbalized tail)",
    "Repeat_tok": "Repeat-tok (matched to Probe tokens)",
    "Probe": "Probe (sequential novelty/exclusion)",
    "Probe_noexcl": "Probe-noexcl (novelty only)",
    "Probe_randexcl": "Probe-randexcl (50\\% random exclusion)",
    "Lenses": "Lenses-original (5 frames)",
    "Lenses_neutral": "Lenses-neutral (5 frames)",
    "Adaptive": "Adaptive (20 calls, both models)",
}
FAM_LABEL = {"CISA": "CISA", "SL5-Disg": "SL5-Disg", "RAND-SL3": "RAND-SL3"}


def _p(x: float, d: int = 1) -> str:
    return "--" if x != x else f"{100 * x:.{d}f}\\%"


def _pp(x: float) -> str:
    return "--" if x != x else f"{100 * x:+.1f}"


def _tab(cols: str, header: str, body: list[str]) -> str:
    return "\n".join(
        [
            f"\\begin{{tabular}}{{{cols}}}",
            "\\toprule",
            header + " \\\\",
            "\\midrule",
            *body,
            "\\bottomrule",
            "\\end{tabular}",
            "",
        ]
    )


def table_arms(dev: dict[str, Any], order: tuple[str, ...]) -> str:
    body = []
    for arm in order:
        a = dev["arms"].get(arm)
        if not a:
            continue
        con = (dev["contrasts"].get(f"{arm}_vs_Repeat") or {}).get("all")
        delta = (
            "baseline"
            if arm == "Repeat"
            else (
                f"{_pp(con['mean'])} [{_pp(con['ci_low'])}, {_pp(con['ci_high'])}]" if con else "--"
            )
        )
        body.append(
            f"{ARM_LABEL[arm]} & {_p(a['M1']['recall'])} & {_p(a['M2']['recall'])} & "
            f"{a['M1']['calls']:.1f} & {a['M2']['calls']:.1f} & "
            f"{a['M1']['completion_tokens'] / 1000:.1f}k & "
            f"{a['M2']['completion_tokens'] / 1000:.1f}k & "
            f"{_p(a['all']['off_oracle_or_rejected'])} & "
            f"{_p(a['all']['critic_rejection'])} & {delta} \\\\"
        )
    header = (
        "Arm & \\multicolumn{2}{c}{Recall} & \\multicolumn{2}{c}{Calls} & "
        "\\multicolumn{2}{c}{Output tokens} & Off-oracle & Critic & "
        "$\\Delta$ recall vs.\\ Repeat \\\\\n"
        " & M1 & M2 & M1 & M2 & M1 & M2 & or rejected & rejected & pp [95\\% CI, instances]"
    )
    return _tab("lccccccccc", header, body)


def table_family(dev: dict[str, Any], arms: tuple[str, ...]) -> str:
    arms = tuple(a for a in arms if a in dev["arms"])
    short = {
        "Repeat": "Repeat",
        "Probe": "Probe",
        "Lenses": "Lenses-orig.",
        "Lenses_neutral": "Lenses-neut.",
    }
    body = []
    for row in dev["family_table"]:
        cells = " & ".join(_p(row[a]) for a in arms)
        deltas = " & ".join(_pp(row[a] - row["Repeat"]) for a in arms if a != "Repeat")
        body.append(f"{FAM_LABEL[row['family']]} & {row['n_instances']} & {cells} & {deltas} \\\\")
    orig = dev.get("original_prompt") or {}
    if orig:
        cells = " & ".join(_p(orig[a]) if a in orig else "--" for a in arms)
        deltas = " & ".join(
            _pp(orig[a] - orig["Repeat"]) if a in orig else "--" for a in arms if a != "Repeat"
        )
        body.append("\\midrule")
        body.append(f"CISA, prompts and judges of 2026-11-24 & 2 & {cells} & {deltas} \\\\")
    header = (
        "Family & Instances & "
        + " & ".join(short[a] for a in arms)
        + " & "
        + " & ".join(f"{short[a]} $-$ Repeat (pp)" for a in arms if a != "Repeat")
    )
    return _tab("lc" + "c" * (2 * len(arms) - 1), header, body)


def table_core(dev: dict[str, Any]) -> str:
    body = []
    rows = [("Repeat", dev["core5"]["Repeat"]), ("Probe", dev["core5"]["Probe"])]
    rows += [(a, dev["arms"][a]) for a in ("Probe_noexcl", "Probe_randexcl") if a in dev["arms"]]
    for arm, a in rows:
        body.append(
            f"{ARM_LABEL[arm]} & {_p(a['M1']['recall'])} & {_p(a['M2']['recall'])} & "
            f"{_p(a['all']['recall'])} & {_p(a['all']['off_oracle_or_rejected'])} & "
            f"{_p(a['all']['critic_rejection'])} \\\\"
        )
    return _tab(
        "lccccc",
        "Arm (Core~5) & Recall M1 & Recall M2 & Recall & Off-oracle or rejected & Critic rejected",
        body,
    )


def table_zero_coverage(zc: dict[str, Any], arms: tuple[str, ...]) -> str:
    short = {
        "Repeat": "Repeat",
        "Probe": "Probe",
        "Lenses": "Lenses-orig.",
        "Lenses_neutral": "Lenses-neut.",
        "Adaptive": "Adaptive",
    }
    arms = tuple(a for a in arms if a in zc)
    body = []
    for b, row in sorted(zc["per_bundle"].items()):
        label = b.replace("facility_b_", "B").replace("facility_c_", "C")
        body.append(
            f"{label} & {row['n_zero_coverage']} & "
            + " & ".join(_p(row.get(a, float("nan")), 0) for a in arms)
            + " \\\\"
        )
    body.append("\\midrule")
    body.append("Mean over bundles & & " + " & ".join(_p(zc[a]) for a in arms) + " \\\\")
    return _tab(
        "lc" + "c" * len(arms),
        "Bundle & $n$ zero-coverage vectors & " + " & ".join(short[a] for a in arms),
        body,
    )


def table_hist(never: dict[str, Any]) -> str:
    body = []
    rows = [("Pooled", never["hist_0_to_10"])] + [
        (f, never["by_family"][f]) for f in FAM_LABEL if sum(never["by_family"].get(f, [0]))
    ]
    for label, h in rows:
        ratio = f"{h[0] / h[1]:.2f}$\\times$" if h[1] else "--"
        body.append(f"{label} & " + " & ".join(str(int(x)) for x in h) + f" & {ratio} \\\\")
    return _tab(
        "l" + "r" * 12, "Stratum & " + " & ".join(str(k) for k in range(11)) + " & 0/1 ratio", body
    )


def table_chao_cells(rows: list[dict[str, Any]]) -> str:
    body = []
    for r in rows:
        inst = (
            r["instance_id"]
            .replace("cisa_", "")
            .upper()
            .replace("FACILITY_A_DISGUISED", "SL5-Disg")
            .replace("FACILITY_B_", "RAND-SL3 B")
            .replace("FACILITY_C_", "RAND-SL3 C")
        )
        body.append(
            f"{inst} & {r['model']} & {r['s_true']} & {r['s_obs']} ({_p(r['recall'])}) & "
            f"({r['q1']}, {r['q2']}) & {r['chao2']:.2f} [{r['lcl']:.1f}, {r['ucl']:.1f}] & "
            f"{'yes' if r['ucl_below_truth'] else 'no'} \\\\"
        )
    return _tab(
        "llcccccc"[:7],
        "Instance & Model & $S_{\\mathrm{true}}$ & $S_{\\mathrm{obs}}$ (recall) & "
        "$(Q_1, Q_2)$ & Chao2 [95\\% CI] & UCL $<$ truth",
        body,
    )


def table_omission(sim: dict[str, Any]) -> str:
    lab = {
        "same_model": "Same model (idealised)",
        "cross_naive": "Cross-family, uncalibrated",
        "cross_calib": "Cross-family, calibrated",
    }
    body = []
    for mon in lab:
        for t in sim["t_grid"]:
            cells = []
            for s in sim["s_grid"]:
                r = next(
                    x for x in sim["grid"] if x["monitor"] == mon and x["T"] == t and x["s"] == s
                )
                cells.append(
                    f"{100 * r['rate']:.1f} [{100 * r['mc_low']:.1f}, {100 * r['mc_high']:.1f}]"
                )
            body.append(f"{lab[mon]} & {t} & " + " & ".join(cells) + " \\\\")
        body.append("\\addlinespace")
    header = "Monitor & $T$ & " + " & ".join(
        "FWER, $s{=}0$" if s == 0 else f"Power, $s{{=}}{int(100 * s)}\\%$" for s in sim["s_grid"]
    )
    return _tab("lc" + "c" * len(sim["s_grid"]), header, body[:-1])


def table_thm2(th: dict[str, Any]) -> str:
    body = []
    for c in th.get("per_cell", []):
        inst = (
            c["instance_id"]
            .replace("cisa_", "")
            .upper()
            .replace("FACILITY_A_DISGUISED", "SL5-Disg")
            .replace("FACILITY_B_", "RAND-SL3 B")
        )
        need = "--" if c["min_hits"] is None else f"{c['min_hits']}/{c['n_audit']}"
        body.append(
            f"{inst} & {c['model']} & {c['pool_m']} & {c['ucl']:.1f} & {need} & "
            f"{_p(c['distinct_share_proxy'], 0)} \\\\"
        )
    return _tab(
        "llcccc",
        "Instance & Model & Pool $M$ (unique strings) & Repeat Chao2 UCL & "
        "Hits needed at $n{=}20$ & Technique-level distinct share (upper proxy)",
        body,
    )


def table_theory(theory: dict[str, Any]) -> str:
    etas = list(theory["min_calls"])
    ts = list(theory["floor"])
    cols = "l" + "c" * len(etas) + "@{\\qquad}l" + "c" * len(ts)
    head = (
        "Tail mass $\\eta$ & "
        + " & ".join(f"${float(e):.2f}$" for e in etas)
        + " & Calls $T$ & "
        + " & ".join(f"${t}$" for t in ts)
    )
    row = (
        "Min.\\ calls $T$ & "
        + " & ".join(f"${theory['min_calls'][e]}$" for e in etas)
        + " & Floor $\\varepsilon_T$ & "
        + " & ".join(f"${theory['floor'][t]:.2f}$" for t in ts)
        + " \\\\"
    )
    return _tab(cols, head, [row])


def write_tables(tables: dict[str, str], dirs: list[Path]) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        for name, tex in tables.items():
            (d / f"{name}.tex").write_text(tex, encoding="utf-8")
