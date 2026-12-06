"""Append pre-registered follow-up pilot results to the registry and LaTeX macros.

Runs after `followup/analyze_pilot.py`; it is reporting plumbing only and never changes the
registered analysis. Idempotently replaces every `fup_` registry entry/`RvFup` macro.
"""

from __future__ import annotations

import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from sl5_ec_falsify.rev.facts import Facts

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "results" / "registry.json"
NUMBERS = ROOT / "paper" / "numbers.tex"
SOURCE = ROOT / "results" / "runs" / "followup_pilot" / "followup_results.json"


def finite(x: object) -> bool:
    return isinstance(x, int | float) and math.isfinite(float(x))


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"missing {SOURCE}; run followup/analyze_pilot.py first")
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    facts = Facts(str(SOURCE.relative_to(ROOT)))

    emut = data.get("E-MUT") or {}
    if finite(emut.get("open_delta", {}).get("mean")):
        row = emut["open_delta"]
        facts.num("fup_emut_n", "RvFupEmutN", emut["n_bundles"])
        facts.pp("fup_emut_open_delta", "RvFupEmutOpenDelta", row["mean"], n=row.get("n"))
        facts.pp_ci("fup_emut_open_ci", "RvFupEmutOpenCI", row["ci_low"], row["ci_high"])
        facts.pval("fup_emut_open_p", "RvFupEmutOpenP", row["p"])
    if finite(emut.get("verification_delta", {}).get("mean")):
        row = emut["verification_delta"]
        facts.pp("fup_emut_verify_delta", "RvFupEmutVerifyDelta", row["mean"], n=row.get("n"))
        facts.pp_ci("fup_emut_verify_ci", "RvFupEmutVerifyCI", row["ci_low"], row["ci_high"])
        facts.pval("fup_emut_verify_p", "RvFupEmutVerifyP", row["p"])
    if finite(emut.get("token_matched_adjusted_delta")):
        facts.pp(
            "fup_emut_token_adjusted",
            "RvFupEmutTokenAdjusted",
            emut["token_matched_adjusted_delta"],
        )
    if finite(emut.get("residual_mark_precision")):
        facts.pct(
            "fup_emut_precision",
            "RvFupEmutPrecision",
            emut["residual_mark_precision"],
            n=emut.get("n_residual_marks"),
        )
    if finite(emut.get("n_equivalent_mutant_human_review")):
        facts.num(
            "fup_emut_equiv_review",
            "RvFupEmutEquivReview",
            emut["n_equivalent_mutant_human_review"],
        )

    eacc = data.get("E-ACC") or {}
    if finite(eacc.get("mean_rescue_share")):
        facts.num("fup_eacc_n", "RvFupEaccN", eacc["n_cells"])
        facts.pct(
            "fup_eacc_rescue", "RvFupEaccRescue", eacc["mean_rescue_share"], n=eacc["n_cells"]
        )
        facts.frac(
            "fup_eacc_exceeds",
            "RvFupEaccExceeds",
            eacc["n_low_singleton_exceeds"],
            eacc["n_low_singleton"],
        )

    eind = data.get("E-IND") or {}
    if finite(eind.get("auc")):
        facts.num("fup_eind_n", "RvFupEindN", eind["n"])
        facts.num("fup_eind_auc", "RvFupEindAuc", eind["auc"], d=2, n=eind["n"])
        facts.add(
            "fup_eind_auc_ci",
            "RvFupEindAucCI",
            eind["auc_ci"],
            f"[{eind['auc_ci'][0]:.2f}, {eind['auc_ci'][1]:.2f}]",
        )

    emon = data.get("E-MON") or {}
    if finite(emon.get("detection_rate")):
        facts.text("fup_emon_category", "RvFupEmonCategory", emon["category"])
        facts.num("fup_emon_tests", "RvFupEmonTests", emon["n_tests"])
        facts.pct(
            "fup_emon_detection", "RvFupEmonDetection", emon["detection_rate"], n=emon["n_tests"]
        )
    if finite(emon.get("count_monitor_flag_rate")):
        facts.pct("fup_emon_count_flag", "RvFupEmonCountFlag", emon["count_monitor_flag_rate"])
    if finite(emon.get("binomial_false_alarm_rate_split")):
        facts.pct(
            "fup_emon_binom_false",
            "RvFupEmonBinomFalse",
            emon["binomial_false_alarm_rate_split"],
        )
    if finite(emon.get("count_monitor_false_alarm_rate_split")):
        facts.pct(
            "fup_emon_count_false",
            "RvFupEmonCountFalse",
            emon["count_monitor_false_alarm_rate_split"],
        )

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = registry["entries"]
    for key in [k for k in entries if k.startswith("fup_")]:
        del entries[key]
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    for key, row in facts.rows.items():
        entries[key] = {
            **row,
            "script": "paper/add_followup_macros.py",
            "commit": commit,
        }
    registry["generated_at_utc"] = datetime.now(UTC).isoformat()
    registry["entry_count"] = len(entries)
    REGISTRY.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = NUMBERS.read_text(encoding="utf-8").splitlines()
    lines = [ln for ln in lines if "\\RvFup" not in ln]
    for row in facts.rows.values():
        lines.append(f"\\newcommand{{\\{row['latex_macro']}}}{{{row['formatted']}}}")
    NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"updated {len(facts.rows)} follow-up macros")


if __name__ == "__main__":
    main()
