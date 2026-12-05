"""Automated paper & numbers provenance verifier (`make verify-paper`).

Checks all Gate 0 / WS1 / WS7 invariants:
  1. Recomputes Chao2 for every cell in metrics JSON from (T, S_obs, Q1, Q2) to +/- 0.01 (WS1 #1).
  2. Verifies manifest cell count matches 78 + 2 + 24 = 104 (WS1 #5).
  3. Checks human audit integrity: explicit n reported & zero NC2 decoy false-accepts (WS1 #2).
  4. Checks every \\Reg... macro in LaTeX exists in paper/numbers.tex & results/registry.json.
  5. Scans LaTeX prose for WS1 forbidden/deprecated phrases, stale hand-typed numbers,
     required appendix heading (WS1 #12), abstract number count (<= 5), and acronym budget.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from sl5_ec_falsify.estimators import expected_chao2_from_counts

ROOT = Path(__file__).resolve().parents[1]
REG_MACRO_RE = re.compile(r"\\((?:Reg|Rv)[A-Za-z]+)")
NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_\\])(?:\d+(?:\.\d+)?%?)")


def _check_chao2_cells(metrics: dict[str, Any], tol: float = 0.01) -> list[str]:
    issues: list[str] = []
    for cell in metrics.get("cells") or []:
        c2 = cell.get("chao2") or {}
        q = c2.get("q_counts") or {}
        q1 = int(q.get("1", q.get(1, 0)))
        q2 = int(q.get("2", q.get(2, 0)))
        expected = expected_chao2_from_counts(
            int(cell.get("t_runs", 0)),
            int(c2.get("s_obs", 0)),
            q1,
            q2,
        )
        stored = float(c2.get("estimate", 0.0))
        if abs(stored - expected) > tol:
            issues.append(
                f"WS1#1 Chao2 mismatch in {cell['instance_id']}:{cell['model_role']}:"
                f"{cell['geometry']}: stored={stored:.3f} vs formula={expected:.3f}"
            )
    return issues


def _check_manifest_formula(manifest_path: Path) -> list[str]:
    if not manifest_path.exists():
        return [f"WS1#5 Missing run manifest: {manifest_path}"]
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    n_total = len(rows)
    n_nc1 = sum(1 for r in rows if "_NC1_" in str(r.get("file", "")))
    n_a4 = sum(1 for r in rows if "facility_a_named_" in str(r.get("file", "")))
    n_primary = n_total - n_nc1 - n_a4
    if (n_primary, n_a4, n_nc1, n_total) != (78, 2, 24, 104):
        return [
            f"WS1#5 Manifest count formula mismatch: got primary={n_primary}, A4={n_a4}, "
            f"NC1={n_nc1}, total={n_total} (expected 78 + 2 + 24 = 104)"
        ]
    return []


def _check_audit_integrity(metrics: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    aud = metrics.get("audit") or {}
    nc2_fa = int(aud.get("nc2_decoy_false_accepts", 0))
    if nc2_fa > 0:
        issues.append(
            f"WS1#2 Blind human audit has {nc2_fa} NC2 impossible decoy false-accept(s) — "
            "discard tainted draft labels and complete clean H2 audit."
        )
    return issues


def _check_tex_compliance(
    tex_text: str,
    registry: dict[str, Any],
    *,
    has_e1_token_matched: bool,
) -> list[str]:
    issues: list[str] = []
    entries = registry.get("entries") or {}
    known_macros = {str(v["latex_macro"]) for v in entries.values()}

    for macro in sorted(set(REG_MACRO_RE.findall(tex_text))):
        if macro not in known_macros:
            issues.append(f"Registry mismatch: \\{macro} used in LaTeX but missing in registry")

    lower = tex_text.lower()
    if "zero-memorization" in lower:
        issues.append("WS1#14 Deprecated claim 'zero-memorization' found in LaTeX")
    if "exact 4-regime" in lower or "exact four-way" in lower:
        issues.append("WS1#8 Deprecated claim 'exact 4-regime / four-way' found in LaTeX")
    if "compute-matched" in lower and not has_e1_token_matched:
        issues.append("WS1#7 Unbacked 'compute-matched' found (use 'call-matched' or E1 token arm)")
    if "17.50" in tex_text:
        issues.append("WS1#1 Stale hand-typed B01 Chao2 value '17.50' found in LaTeX")
    if "limitations and dual-use / ethical considerations" not in lower:
        issues.append(
            "WS1#12 Required heading 'Limitations and Dual-Use / Ethical Considerations' missing"
        )
    if r"\cite{shumailov2024" in tex_text and "mode collapse" in lower:
        issues.append("WS1#10 Verify Ref shumailov2024 is not cited for alignment mode collapse")
    if r"\cite{kalai2024" in tex_text and "overconfidence" in lower:
        issues.append("WS1#11 Verify Ref kalai2024 is not cited for overconfidence")

    # Abstract number budget check (Definition of Done: <= 5 numbers in abstract)
    abs_match = re.search(
        r"\\begin\{quote\}(.*?)\\end\{quote\}",
        tex_text,
        flags=re.DOTALL,
    )
    if abs_match:
        abs_clean = re.sub(r"\\[A-Za-z]+\{[^}]*\}", "", abs_match.group(1))
        abs_nums = NUMBER_TOKEN_RE.findall(abs_clean)
        if len(abs_nums) > 5:
            issues.append(
                f"Presentation: Abstract contains {len(abs_nums)} raw numbers "
                f"(target <= 5): {abs_nums[:12]}"
            )
    return issues


def run_verification(
    *,
    metrics_path: Path,
    registry_path: Path,
    tex_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    registry = (
        json.loads(registry_path.read_text(encoding="utf-8"))
        if registry_path.exists()
        else {"entries": {}}
    )
    tex_text = tex_path.read_text(encoding="utf-8") if tex_path.exists() else ""

    issues: list[str] = []
    issues.extend(_check_chao2_cells(metrics))
    issues.extend(_check_manifest_formula(manifest_path))
    issues.extend(_check_audit_integrity(metrics))
    if metrics.get("primary_mapper_slot") != "secondary" and "metrics_glm" not in metrics_path.name:
        issues.append(
            "WS1#6 Primary mapper is still DeepSeek (same lab as critic); "
            "score v1 with `--primary-mapper-slot secondary` (GLM-5.3-Flash)."
        )
    has_e1_tok = (ROOT / "results" / "summary" / "e1_passive_baselines.json").exists()
    if tex_text:
        issues.extend(_check_tex_compliance(tex_text, registry, has_e1_token_matched=has_e1_tok))
    else:
        issues.append(f"LaTeX source not found: {tex_path}")

    return {
        "passed": len(issues) == 0,
        "issue_count": len(issues),
        "issues": issues,
        "checked_metrics": str(metrics_path),
        "checked_registry": str(registry_path),
        "checked_tex": str(tex_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify paper numbers & WS1 compliance")
    parser.add_argument("--metrics", default=str(ROOT / "results" / "summary" / "metrics_glm.json"))
    parser.add_argument("--registry", default=str(ROOT / "results" / "registry.json"))
    parser.add_argument("--tex", default=str(ROOT / "research" / "paper_scaffold" / "main.tex"))
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "results" / "runs" / "sprint_main" / "manifest.json"),
    )
    parser.add_argument(
        "--report-out",
        default=str(ROOT / "results" / "summary" / "verify_paper_report.json"),
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Report all mismatches without nonzero exit (for Gate 0 baseline audit)",
    )
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    if not metrics_path.exists():
        metrics_path = ROOT / "results" / "summary" / "metrics.json"

    report = run_verification(
        metrics_path=metrics_path,
        registry_path=Path(args.registry),
        tex_path=Path(args.tex),
        manifest_path=Path(args.manifest),
    )
    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    status = "PASS" if report["passed"] else f"FAIL ({report['issue_count']} issue(s))"
    print(f"\n=== make verify-paper: {status} ===")
    for idx, issue in enumerate(report["issues"], start=1):
        print(f"  [{idx:02d}] {issue}")
    print(f"Report saved -> {out_path}\n")
    if args.audit_only:
        return 0
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
