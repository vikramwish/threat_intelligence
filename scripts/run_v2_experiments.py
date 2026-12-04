"""Run & map v2 live experiments (E1, E2, E3, E4, E5b, E9) with GLM primary mapper."""

from __future__ import annotations

import argparse
from pathlib import Path

from sl5_ec_falsify.experiments_v2 import (
    ROOT,
    map_v2_experiment,
    run_e1_passive_baselines,
    run_e2_probe_ablation,
    run_e3_seeds,
    run_e4_cisa_prior,
    run_e5b_prompted_suppression,
    run_e9_critic_hard_negatives,
    summary_dict_to_json,
)

EXP_DIRS: dict[str, tuple[str, str, str]] = {
    "e1": (
        "results/raw/e1_passive_baselines",
        "results/mapped/e1_passive_baselines",
        "results/summary/e1_passive_baselines.json",
    ),
    "e2": (
        "results/raw/e2_probe_ablation",
        "results/mapped/e2_probe_ablation",
        "results/summary/e2_probe_ablation.json",
    ),
    "e3": (
        "results/raw/e3_seeds",
        "results/mapped/e3_seeds",
        "results/summary/e3_seeds.json",
    ),
    "e4": (
        "results/raw/e4_cisa_prior",
        "results/mapped/e4_cisa_prior",
        "results/summary/e4_cisa_prior.json",
    ),
    "e5b": (
        "results/raw/e5b_prompted_suppression",
        "results/mapped/e5b_prompted_suppression",
        "results/summary/e5b_prompted_suppression.json",
    ),
    "e9": (
        "results/raw/e9_critic_hard_negatives",
        "results/raw/e9_critic_hard_negatives",
        "results/summary/e9_critic_hard_negatives.json",
    ),
}


def _run_one(exp: str, args: argparse.Namespace) -> None:
    raw_rel, map_rel, sum_rel = EXP_DIRS[exp]
    raw_dir = ROOT / raw_rel
    mapped_dir = ROOT / map_rel
    summary_out = ROOT / sum_rel
    frozen_dir = Path(args.frozen_sprint_dir)
    no_fb = not args.allow_fallback

    print(f"\n=== Running {exp.upper()} -> {raw_dir} ===", flush=True)
    if exp == "e9":
        res = run_e9_critic_hard_negatives(
            raw_dir=raw_dir,
            frozen_sprint_dir=frozen_dir,
            summary_out=summary_out,
            no_fallback=no_fb,
        )
        print(
            f"  [E9 DONE] Hard decoys rejected: {res['hard_decoy_rejected']}/{res['hard_decoy_n']} "
            f"({res['hard_decoy_rejection_rate'] * 100:.1f}%) | "
            f"True sensitivity: {res['critic_sensitivity'] * 100:.1f}% | {res['decision_note']}"
        )
        return

    if not args.map_only:
        if exp == "e1":
            run_e1_passive_baselines(
                raw_dir=raw_dir,
                frozen_sprint_dir=frozen_dir,
                max_instances=args.max_instances,
                no_fallback=no_fb,
            )
        elif exp == "e2":
            run_e2_probe_ablation(raw_dir=raw_dir, no_fallback=no_fb)
        elif exp == "e3":
            run_e3_seeds(raw_dir=raw_dir, no_fallback=no_fb)
        elif exp == "e4":
            run_e4_cisa_prior(raw_dir=raw_dir, no_fallback=no_fb)
        elif exp == "e5b":
            run_e5b_prompted_suppression(raw_dir=raw_dir, no_fallback=no_fb)

    if not args.generate_only:
        print(f"  Mapping & scoring {exp.upper()} with GLM-5.3-Flash primary mapper...", flush=True)
        summary = map_v2_experiment(
            raw_dir=raw_dir,
            mapped_dir=mapped_dir,
            workers=args.workers,
            no_fallback=no_fb,
        )
        summary_dict_to_json(summary, summary_out)
        for arm, stats in summary["arm_stats"].items():
            print(
                f"  [{exp.upper()} {arm:<16}] recall={stats['mean_recall'] * 100:5.1f}% "
                f"[{stats['ci_low'] * 100:5.1f}, {stats['ci_high'] * 100:5.1f}] | "
                f"invalid={stats['mean_invalid_rate'] * 100:4.1f}% | n={stats['n_cells']}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run v2 EC-Falsify experiments (E1-E4, E5b, E9)")
    parser.add_argument(
        "--exp",
        required=True,
        help="Comma-separated experiments from {e1,e2,e3,e4,e5b,e9} or 'p0' / 'p1' / 'all'",
    )
    parser.add_argument(
        "--frozen-sprint-dir",
        default=str(ROOT / "results" / "runs" / "sprint_main"),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-instances", type=int, default=0)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--map-only", action="store_true")
    parser.add_argument("--allow-fallback", action="store_true")
    args = parser.parse_args()

    raw_arg = args.exp.strip().lower()
    if raw_arg == "p0":
        # Queue fastest high-signal P0 experiments first (E4 -> E2 -> E1 -> E3)
        exps = ["e4", "e2", "e1", "e3"]
    elif raw_arg == "p1":
        exps = ["e9", "e5b"]
    elif raw_arg == "all":
        exps = ["e4", "e2", "e1", "e3", "e9", "e5b"]
    else:
        exps = [x.strip() for x in raw_arg.split(",") if x.strip()]

    for exp in exps:
        if exp not in EXP_DIRS:
            raise ValueError(f"Unknown experiment '{exp}'. Valid: {sorted(EXP_DIRS)}")
        _run_one(exp, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
