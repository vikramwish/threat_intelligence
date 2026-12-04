"""CLI runner for WS3 model-call experiments (E1, E2, E3, E4, E5b, E9).

Routes critic & dual-judge mapping calls to Perplexity Orchestrator (`perplexity_glm` as
primary mapper, `perplexity_deepseek` as critic + secondary mapper) by default when
`PERPLEXITY_API_KEY` is configured, keeping Adaption quota free for `M1_frontier` and
`M2_open_base` generation.

Examples:
  uv run python scripts/run_ws3_experiments.py --exp E9 --dry-run
  uv run python scripts/run_ws3_experiments.py --exp E4 --judge-backend perplexity
  uv run python scripts/run_ws3_experiments.py --exp E1,E2 --workers 6 --map-workers 4
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from sl5_ec_falsify.experiments import run_ws3_experiment

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Execute WS3 model-call experiments (E1, E2, E3, E4, E5b, E9)"
    )
    parser.add_argument(
        "--exp",
        required=True,
        help="Comma-separated list from {E1, E2, E3, E4, E5b, E9} or 'all'",
    )
    parser.add_argument(
        "--models",
        default="M1_frontier,M2_open_base",
        help="Comma-separated generator model spec keys (e.g. M1_frontier,M2_open_base)",
    )
    parser.add_argument(
        "--baseline-dir",
        default=str(ROOT / "results" / "runs" / "sprint_main"),
        help="Frozen baseline run directory for token matching (E1) and true-item sampling (E9)",
    )
    parser.add_argument(
        "--run-root",
        default=str(ROOT / "results" / "runs"),
        help="Parent directory where fresh `exp_<name>` subdirectories are created",
    )
    parser.add_argument(
        "--run-suffix",
        default="",
        help="Optional suffix appended to `exp_<name>` (never overwrites existing runs)",
    )
    parser.add_argument(
        "--judge-backend",
        choices=("auto", "perplexity", "adaption"),
        default=os.getenv("JUDGE_BACKEND", "auto"),
        help="Backend for critic & dual-judge mapping (auto uses Perplexity when key is set)",
    )
    parser.add_argument("--critic", default="", help="Optional override for critic spec key")
    parser.add_argument("--primary-mapper", default="", help="Optional primary mapper spec key")
    parser.add_argument("--secondary-judge", default="", help="Optional secondary mapper spec key")
    parser.add_argument("--calls", type=int, default=10, help="Calls per cell (E5b defaults to 20)")
    parser.add_argument("--workers", type=int, default=4, help="Generation worker threads")
    parser.add_argument("--map-workers", type=int, default=4, help="Mapping worker threads")
    parser.add_argument("--max-instances", type=int, default=0, help="Cap instances for smoke runs")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--fresh", action="store_true", help="Bypass disk cache")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow model fallbacks")
    parser.add_argument("--skip-map", action="store_true", help="Skip critic + oracle mapping")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved plan without calls")
    args = parser.parse_args()

    raw_exps = (
        ["E1", "E2", "E3", "E4", "E5b", "E9"]
        if args.exp.strip().lower() == "all"
        else [e.strip() for e in args.exp.split(",") if e.strip()]
    )
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    run_root = Path(args.run_root)
    baseline_dir = Path(args.baseline_dir)
    suffix = f"_{args.run_suffix.strip()}" if args.run_suffix.strip() else ""

    summaries = []
    for exp in raw_exps:
        run_dir = run_root / f"exp_{exp.lower()}{suffix}"
        print(f"\n=== WS3 EXPERIMENT {exp.upper()} -> {run_dir} ===", flush=True)
        res = run_ws3_experiment(
            exp,
            models=models,
            run_dir=run_dir,
            baseline_dir=baseline_dir,
            calls=args.calls,
            workers=args.workers,
            map_workers=args.map_workers,
            max_instances=args.max_instances,
            judge_backend=args.judge_backend,
            critic=args.critic,
            primary_mapper=args.primary_mapper,
            secondary_judge=args.secondary_judge,
            fresh=args.fresh,
            no_fallback=not args.allow_fallback,
            skip_map=args.skip_map,
            dry_run=args.dry_run,
            seed=args.seed,
        )
        summaries.append(res)
        print(json.dumps(res, indent=2), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
