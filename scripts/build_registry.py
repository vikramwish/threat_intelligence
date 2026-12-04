"""CLI wrapper building `results/registry.json`, `paper/numbers.tex`, and Table 1."""

from __future__ import annotations

import argparse
from pathlib import Path

from sl5_ec_falsify.registry import ROOT, build_registry


def main() -> int:
    parser = argparse.ArgumentParser(description="Build canonical EC-Falsify numbers registry")
    parser.add_argument(
        "--metrics",
        default=str(ROOT / "results" / "summary" / "metrics_glm.json"),
        help="Path to primary metrics JSON (falls back to metrics.json if absent)",
    )
    parser.add_argument(
        "--summary-dir",
        default=str(ROOT / "results" / "summary"),
        help="Directory holding WS5 / E1-E9 summary JSON artifacts",
    )
    parser.add_argument(
        "--registry-out",
        default=str(ROOT / "results" / "registry.json"),
    )
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    if not metrics_path.exists():
        fallback = ROOT / "results" / "summary" / "metrics.json"
        if not fallback.exists():
            raise FileNotFoundError(f"Neither {metrics_path} nor {fallback} exists.")
        print(f"Note: {metrics_path} not found; using fallback {fallback}.")
        metrics_path = fallback

    reg = build_registry(
        metrics_path=metrics_path,
        summary_dir=Path(args.summary_dir),
        registry_out=Path(args.registry_out),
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
        f"Built registry with {reg['entry_count']} verified entries "
        f"(primary_mapper_slot={reg['primary_mapper_slot']}) -> {args.registry_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
