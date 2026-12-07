"""Append the pre-registered confirmatory results (rev_confirm.json) to the registry and macros.

Reporting plumbing only: reads results/summary/rev_confirm.json written by the frozen
scripts/analyze_confirmatory.py and never changes the analysis. Idempotently replaces every
`cf_` registry entry and `RvCf` macro, like paper/add_head_union_macros.py.
"""

from __future__ import annotations

import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "results" / "registry.json"
NUMBERS = ROOT / "paper" / "numbers.tex"
SOURCE = ROOT / "results" / "summary" / "rev_confirm.json"


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def pp(x: float) -> str:
    return f"{100 * x:+.1f}~pp"


def ci_pp(lo: float, hi: float) -> str:
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]~pp"


def ci_pct(lo: float, hi: float) -> str:
    return f"[{100 * lo:.1f}\\%, {100 * hi:.1f}\\%]"


def pval(p: float) -> str:
    digits = max(3, -math.floor(math.log10(p)) + 1) if p > 0 else 3
    return f"{p:.{digits}f}"


def verdict(ok: bool) -> str:
    return "confirmed" if ok else "not confirmed"


def main() -> None:
    d = json.loads(SOURCE.read_text(encoding="utf-8"))
    prim = d["primary"]
    raw, holm, conf = prim["raw_p"], prim["holm_p"], prim["confirmed"]
    p1, p2, p3, p4, p5 = d["P1"], d["P2"], d["P3"], d["P4"], d["P5"]
    pr, pl = p2["Probe_vs_Repeat"], p2["Probe_vs_Lenses_neutral"]
    m1, m2 = p3["M1"], p3["M2"]
    sub = p5["budget_matched_subset"]
    vals: dict[str, tuple[float | None, str]] = {
        "Bundles": (d["n_bundles"], str(d["n_bundles"])),
        "ExcludedCells": (
            len(d["load_info"]["excluded_cells"]),
            str(len(d["load_info"]["excluded_cells"])),
        ),
        "UnmatchedPrefixes": (
            len(d["load_info"]["unmatched_prefixes"]),
            str(len(d["load_info"]["unmatched_prefixes"])),
        ),
        "PrimaryTests": (len(raw), str(len(raw))),
        "POneBundlesFrac": (
            p1["bundles_all_below"] / p1["n_bundles"],
            f"{p1['bundles_all_below']}/{p1['n_bundles']}",
        ),
        "POneCellsFrac": (
            p1["cells_below"] / p1["n_cells"],
            f"{p1['cells_below']}/{p1['n_cells']}",
        ),
        "POneCP": (None, ci_pct(p1["cp_low"], p1["cp_high"])),
        "POnePRaw": (raw["P1"], pval(raw["P1"])),
        "POnePHolm": (holm["P1"], pval(holm["P1"])),
        "POneVerdict": (None, verdict(conf["P1"])),
        "PTwoProbeVsRepeatDelta": (pr["mean"], pp(pr["mean"])),
        "PTwoProbeVsRepeatCI": (None, ci_pp(pr["ci_low"], pr["ci_high"])),
        "PTwoProbeVsRepeatP": (pr["p"], pval(pr["p"])),
        "PTwoProbeVsLensesNeutralDelta": (pl["mean"], pp(pl["mean"])),
        "PTwoProbeVsLensesNeutralCI": (None, ci_pp(pl["ci_low"], pl["ci_high"])),
        "PTwoProbeVsLensesNeutralP": (pl["p"], pval(pl["p"])),
        "PTwoPRaw": (raw["P2"], pval(raw["P2"])),
        "PTwoPHolm": (holm["P2"], pval(holm["P2"])),
        "PTwoVerdict": (None, verdict(conf["P2"])),
        "PThreeMOneDelta": (m1["mean"], pp(m1["mean"])),
        "PThreeMOneCI": (None, ci_pp(m1["ci_low"], m1["ci_high"])),
        "PThreeMOnePRaw": (raw["P3_M1"], pval(raw["P3_M1"])),
        "PThreeMOnePHolm": (holm["P3_M1"], pval(holm["P3_M1"])),
        "PThreeMOneVerdict": (
            None,
            "difference detected" if conf["P3_M1"] else "no difference detected",
        ),
        "PThreeMTwoDelta": (m2["mean"], pp(m2["mean"])),
        "PThreeMTwoCI": (None, ci_pp(m2["ci_low"], m2["ci_high"])),
        "PThreeMTwoPRaw": (raw["P3_M2"], pval(raw["P3_M2"])),
        "PThreeMTwoPHolm": (holm["P3_M2"], pval(holm["P3_M2"])),
        "PThreeMTwoVerdict": (
            None,
            "difference detected" if conf["P3_M2"] else "no difference detected",
        ),
        "PFourAsIs": (p4["as_is"]["ratio"], pct(p4["as_is"]["ratio"])),
        "PFourAsIsCI": (None, ci_pct(p4["as_is"]["ci_low"], p4["as_is"]["ci_high"])),
        "PFourExcl": (p4["excl_never_found"]["ratio"], pct(p4["excl_never_found"]["ratio"])),
        "PFourExclCI": (
            None,
            ci_pct(p4["excl_never_found"]["ci_low"], p4["excl_never_found"]["ci_high"]),
        ),
        "PFourNeverFoundN": (p4["n_never_found"], str(p4["n_never_found"])),
        "PFourVerdict": (None, "met" if p4["confirmed"] else "not met"),
        "PFivePooledCover": (p5["pooled_coverage"], pct(p5["pooled_coverage"])),
        "PFiveAloneCover": (p5["alone_coverage"], pct(p5["alone_coverage"])),
        "PFiveDelta": (p5["mean"], pp(p5["mean"])),
        "PFiveCI": (None, ci_pp(p5["ci_low"], p5["ci_high"])),
        "PFivePRaw": (raw["P5"], pval(raw["P5"])),
        "PFivePHolm": (holm["P5"], pval(holm["P5"])),
        "PFiveVerdict": (None, verdict(conf["P5"])),
        "PFiveSubsetPassiveFrac": (
            sub["passive_covered"] / sub["n_bundles"],
            f"{sub['passive_covered']}/{sub['n_bundles']}",
        ),
        "PFiveSubsetDiverseFrac": (
            sub["diverse_covered"] / sub["n_bundles"],
            f"{sub['diverse_covered']}/{sub['n_bundles']}",
        ),
    }

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    registry["entries"] = {k: v for k, v in registry["entries"].items() if not k.startswith("cf_")}
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    for name, (value, formatted) in vals.items():
        key = "cf_" + name
        registry["entries"][key] = {
            "key": key,
            "latex_macro": "RvCf" + name,
            "value": value,
            "formatted": formatted,
            "ci": None,
            "n": d["n_bundles"],
            "source_file": str(SOURCE.relative_to(ROOT)),
            "script": "paper/add_confirm_macros.py",
            "commit": commit,
        }
    registry["generated_at_utc"] = datetime.now(UTC).isoformat()
    registry["entry_count"] = len(registry["entries"])
    REGISTRY.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [ln for ln in NUMBERS.read_text(encoding="utf-8").splitlines() if "\\RvCf" not in ln]
    lines += [f"\\newcommand{{\\RvCf{n}}}{{{f}}}" for n, (_, f) in vals.items()]
    NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"updated {len(vals)} confirmatory macros")


if __name__ == "__main__":
    main()
