"""Append exploratory head-retention/union results to the registry and LaTeX macros.

This is deliberately separate from the frozen development/confirmatory pipeline: it reads
only the committed exploratory summary and is idempotent.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "results" / "registry.json"
NUMBERS = ROOT / "paper" / "numbers.tex"
SOURCE = ROOT / "results" / "summary" / "head_union_dev.json"


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def chao_q1two_ucl_example() -> float:
    """UCL for T=10, S_obs=10, Q1=2, Q2=0 under the pipeline's Chao2 formula."""
    import math

    from scipy import stats

    s_obs, t_runs, q1 = 10, 10, 2
    corr = (t_runs - 1) / t_runs
    f0 = corr * q1 * (q1 - 1) / 2.0
    var_s = (
        f0
        + (corr**2) * q1 * ((2 * q1 - 1) ** 2) / 4.0
        - (corr**2) * (q1**4) / (4.0 * max(1.0, s_obs + f0))
    )
    z = float(stats.norm.ppf(0.975))
    c_val = math.exp(z * math.sqrt(math.log(1.0 + var_s / (f0 * f0))))
    return s_obs + f0 * c_val


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    union = data["union_delta_probe_minus_fresh"]
    rescue = data["token_rescue_m1"]
    entries = {
        "hu_probe_head_retention": (
            "RvHUProbeHeadRetention",
            data["head_retention_means"]["Probe"],
            pct(data["head_retention_means"]["Probe"]),
        ),
        "hu_lenses_head_retention": (
            "RvHULensesHeadRetention",
            data["head_retention_means"]["Lenses"],
            pct(data["head_retention_means"]["Lenses"]),
        ),
        "hu_lenses_neutral_head_retention": (
            "RvHULensesNeutralHeadRetention",
            data["head_retention_means"]["Lenses_neutral"],
            pct(data["head_retention_means"]["Lenses_neutral"]),
        ),
        "hu_union_repeat_probe": (
            "RvHUUnionRepeatProbe",
            data["union_repeat_probe_mean"],
            pct(data["union_repeat_probe_mean"]),
        ),
        "hu_union_repeat_fresh": (
            "RvHUUnionRepeatFresh",
            data["union_repeat_fresh_repeat_mean"],
            pct(data["union_repeat_fresh_repeat_mean"]),
        ),
        "hu_union_delta": (
            "RvHUUnionDelta",
            union["mean"],
            f"{100 * union['mean']:.1f}~pp",
        ),
        "hu_union_positive": (
            "RvHUUnionPositive",
            union["instances_positive"] / union["n_instances"],
            f"{union['instances_positive']}/{union['n_instances']}",
        ),
        "hu_extension_rescue": (
            "RvHUExtensionRescue",
            rescue["mean_extension_rescue_share"],
            pct(rescue["mean_extension_rescue_share"]),
        ),
        "hu_probe_rescue": (
            "RvHUProbeRescue",
            rescue["mean_probe_rescue_share"],
            pct(rescue["mean_probe_rescue_share"]),
        ),
        "hu_rescue_positive": (
            "RvHURescuePositive",
            rescue["instances_probe_above_extension"] / rescue["n_instances"],
            f"{rescue['instances_probe_above_extension']}/{rescue['n_instances']}",
        ),
        "chao_q1two_ucl_example": (
            "RegChaoTwoQTwoUCLExample",
            chao_q1two_ucl_example(),
            f"{chao_q1two_ucl_example():.1f}",
        ),
        "hu_rescue_p": (
            "RvHURescueP",
            rescue["probe_minus_extension_p"],
            f"{rescue['probe_minus_extension_p']:.3f}",
        ),
    }
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    now = datetime.now(UTC).isoformat()
    for key, (macro, value, formatted) in entries.items():
        registry["entries"][key] = {
            "key": key,
            "latex_macro": macro,
            "value": value,
            "formatted": formatted,
            "ci": None,
            "n": 5 if key.startswith("hu_union") or key.startswith("hu_rescue") else 10,
            "source_file": str(SOURCE.relative_to(ROOT)),
            "script": "paper/add_head_union_macros.py",
            "commit": commit,
        }
    registry["generated_at_utc"] = now
    registry["entry_count"] = len(registry["entries"])
    REGISTRY.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = NUMBERS.read_text(encoding="utf-8").splitlines()
    macro_names = {macro for macro, _, _ in entries.values()}
    lines = [ln for ln in lines if not any(f"\\{macro}" in ln for macro in macro_names)]
    for macro, _, formatted in entries.values():
        lines.append(f"\\newcommand{{\\{macro}}}{{{formatted}}}")
    NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"updated {len(entries)} exploratory macros")


if __name__ == "__main__":
    main()
