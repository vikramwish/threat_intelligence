"""Append the exploratory Repeat-invisible rescue results to the registry and LaTeX macros.

The analysis was computed on branch side/hackathon-revision-v2 (commit f5c2073) by
`rev.dev.repeat_invisible_rescue`. That code changes frozen paths, so it is not merged while the
confirmatory run is under the `confirmatory-freeze` tag; its summary and registry entries were
copied verbatim into results/summary/rescue_dev.json. This script checks the pooled rates against
that summary and installs the entries idempotently, like paper/add_head_union_macros.py.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "results" / "registry.json"
NUMBERS = ROOT / "paper" / "numbers.tex"
SOURCE = ROOT / "results" / "summary" / "rescue_dev.json"

POOLED = {
    "RvRescueRepeatFreshPct": "Repeat_fresh",
    "RvRescueProbePct": "Probe",
    "RvRescueLensesPct": "Lenses",
    "RvRescueLensesNeutralPct": "Lenses_neutral",
}


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    entries = data["registry_entries"]
    by_macro = {e["latex_macro"]: e for e in entries.values()}
    for macro, arm in POOLED.items():
        expected = data["summary"]["arms"][arm]["pooled_rate"]
        if abs(by_macro[macro]["value"] - expected) > 1e-12:
            raise SystemExit(f"{macro} does not match summary arm {arm}")

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    for key, entry in entries.items():
        registry["entries"][key] = {
            **entry,
            "source_file": str(SOURCE.relative_to(ROOT)),
            "script": "paper/add_rescue_macros.py",
            "commit": commit,
            "computed_at_commit": data["source_commit"],
        }
    registry["generated_at_utc"] = datetime.now(UTC).isoformat()
    registry["entry_count"] = len(registry["entries"])
    REGISTRY.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    macros = {e["latex_macro"] for e in entries.values()}
    lines = NUMBERS.read_text(encoding="utf-8").splitlines()
    lines = [ln for ln in lines if not any(f"\\{m}}}" in ln for m in macros)]
    for e in entries.values():
        lines.append(f"\\newcommand{{\\{e['latex_macro']}}}{{{e['formatted']}}}")
    NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"updated {len(entries)} rescue macros")


if __name__ == "__main__":
    main()
