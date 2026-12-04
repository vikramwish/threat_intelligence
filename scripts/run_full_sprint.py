"""Resumable end-to-end sprint orchestrator (Stages 4-5 automated pipeline).

Executes all unattended steps in order with full disk-cache & cell-level resumability:
  1. Ensures `sprint-start-dec4` lightweight Git tag exists.
  2. Launches (or resumes) Adaption `AutoScientist` (`google/gemma-4-31B-it`) on the
     verified 0.0%-overlap pre-2025 SFT corpus (`results/autoscientist_prep/m3_run.json`).
  3. Runs `M1_frontier` + `M2_open_base` (`G1`, `G2`, `G3`) + `--controls` (`A4`, `NC1`,
     `NC2`) across all 13 held-out security instances (`results/runs/<run_id>`).
  4. Polls `AutoScientist` status and, if a hosted `M3` endpoint/stack ID is available,
     runs `M3_adapted` across all 13 instances into the same run directory.
  5. Runs the batched oracle-free critic + dual-judge mapper (`map`).
  6. Builds the blinded `n=200` human audit pack (`build-audit`, never overwriting labels).
  7. Runs `analyze` + `render-outputs` to emit 600-DPI PDF/PNG Figures 1-3, Markdown &
     `booktabs` LaTeX Tables 1-3, and `paper_macros.tex`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from sl5_ec_falsify import cli
from sl5_ec_falsify.client import discover_adaption_models

ROOT = Path(__file__).resolve().parents[1]


def _ensure_git_tag(tag_name: str) -> None:
    if not tag_name or not (ROOT / ".git").exists():
        return
    proc = subprocess.run(
        ["git", "tag", "-l", tag_name],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if tag_name in proc.stdout.splitlines():
        print(f"[1/7] Git tag `{tag_name}` already present.", flush=True)
        return
    subprocess.run(["git", "tag", tag_name], cwd=ROOT, check=False)
    print(f"[1/7] Created Git tag `{tag_name}`.", flush=True)


def _snapshot_adaption_models() -> set[str]:
    disc = discover_adaption_models()
    entries = disc.get("all_models") or disc.get("hosted_models") or []
    return {str(e["id"]) for e in entries if isinstance(e, dict) and e.get("id")}


def _launch_or_resume_m3(skip_m3: bool) -> dict[str, Any]:
    meta_path = ROOT / "results" / "autoscientist_prep" / "m3_run.json"
    if skip_m3:
        print("[2/7] Skipping AutoScientist launch (--skip-m3).", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    print("[2/7] Launching / resuming AutoScientist M3 (google/gemma-4-31B-it)...", flush=True)
    corpus_path = ROOT / "results" / "autoscientist_prep" / "pre2025_train.jsonl"
    ns = argparse.Namespace(
        confirm_sprint_window=True,
        dry_run=False,
        corpus=str(corpus_path),
        dataset_name="sl5-ec-falsify-pre2025-sft",
        base_model="google/gemma-4-31B-it",
        aug_domain_rows=8000,
        aug_general_rows=2000,
        idempotency_key="sl5-ec-falsify-m3-gemma4-31b-v1",
    )
    try:
        rc = cli.cmd_launch_autoscientist(ns)
        if rc == 0 and meta_path.exists():
            return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"  [M3 WARN] AutoScientist launch skipped/deferred: {exc}", flush=True)
    return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}


def _poll_autoscientist_status(exp_id: str, wait_minutes: int) -> dict[str, Any]:
    import adaption

    load_dotenv(ROOT / ".env")
    key = os.getenv("ADAPTION_API_KEY", "").strip()
    if not key or not exp_id:
        return {}
    client = adaption.Adaption(api_key=key)
    deadline = time.monotonic() + max(0, wait_minutes) * 60.0
    status_payload: dict[str, Any] = {"experiment_id": exp_id}
    while True:
        try:
            run = client.autoscientist.get(exp_id)
            st = str(getattr(run, "status", "unknown"))
            status_payload = {
                "experiment_id": exp_id,
                "status": st,
                "iterations_completed": getattr(run, "iterations_completed", 0),
                "max_iterations": getattr(run, "max_iterations", 0),
                "best_win_rate": getattr(run, "best_win_rate", None),
                "download_available": bool(getattr(run, "download_available", False)),
                "error": getattr(run, "error", None),
            }
            iters = f"{status_payload['iterations_completed']}/{status_payload['max_iterations']}"
            print(
                f"  [M3 POLL] id={exp_id} status={st} iters={iters} "
                f"best_win_rate={status_payload['best_win_rate']}",
                flush=True,
            )
            if st in {"succeeded", "failed", "cancelled"} or time.monotonic() >= deadline:
                break
        except Exception as exc:
            print(f"  [M3 POLL WARN] {exc}", flush=True)
            break
        time.sleep(30.0)
    out = ROOT / "results" / "autoscientist_prep" / "m3_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")
    return status_payload


def _resolve_m3_endpoint(
    m3_info: dict[str, Any],
    baseline_models: set[str],
    explicit_m3: str,
    wait_minutes: int,
) -> str:
    if explicit_m3.strip():
        return explicit_m3.strip()
    exp_id = str(m3_info.get("experiment_id", "")).strip()
    if exp_id:
        _poll_autoscientist_status(exp_id, wait_minutes=wait_minutes)
    new_models = sorted(_snapshot_adaption_models() - baseline_models)
    if new_models:
        print(f"  [M3 AUTO-DETECTED] Newly available endpoint: {new_models[0]}", flush=True)
        return new_models[0]
    return ""


def _primary_sprint_complete(run_dir: Path, fresh: bool, models: str, max_inst: int) -> bool:
    if fresh or max_inst > 0 or models != "M1_frontier,M2_open_base":
        return False
    manifest_path = run_dir / "manifest.json"
    nc2_path = run_dir / "nc2_report.json"
    if not (manifest_path.exists() and nc2_path.exists()):
        return False
    try:
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        return len(rows) >= 104 and all(Path(r["file"]).exists() for r in rows)
    except Exception:
        return False


def _audit_has_human_labels(sheet_path: Path) -> bool:
    if not sheet_path.exists():
        return False
    try:
        rows = json.loads(sheet_path.read_text(encoding="utf-8"))
        return any(bool(str(r.get("human_label", "")).strip()) for r in rows)
    except Exception:
        return False


def _resolve_judge_specs(
    judge_backend: str,
    critic: str,
    primary_mapper: str,
    secondary_judge: str,
) -> tuple[str, str, str]:
    load_dotenv(ROOT / ".env")
    backend = judge_backend.strip().lower()
    if backend == "auto":
        backend = "perplexity" if os.getenv("PERPLEXITY_API_KEY", "").strip() else "adaption"
    if backend == "perplexity":
        default_critic = "perplexity_deepseek"
        default_primary = "perplexity_glm"
        default_secondary = "perplexity_deepseek"
    elif backend == "adaption":
        default_critic = "critic_primary"
        default_primary = "judge_secondary"
        default_secondary = "critic_primary"
    else:
        raise ValueError(f"Unsupported judge_backend: {judge_backend}")
    return (
        critic.strip() or default_critic,
        primary_mapper.strip() or default_primary,
        secondary_judge.strip() or default_secondary,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full SL5-EC-Falsify sprint pipeline")
    parser.add_argument("--run-id", default="sprint_main")
    parser.add_argument("--models", default="M1_frontier,M2_open_base")
    parser.add_argument("--m3-model", default=os.getenv("M3_MODEL", ""))
    parser.add_argument(
        "--judge-backend",
        choices=("auto", "perplexity", "adaption"),
        default=os.getenv("JUDGE_BACKEND", "auto"),
        help="Backend for critic & dual-judge mapping (auto prefers Perplexity if key is set)",
    )
    parser.add_argument("--critic", default="", help="Override critic spec key")
    parser.add_argument("--primary-mapper", default="", help="Override primary mapper spec key")
    parser.add_argument("--secondary-judge", default="", help="Override secondary mapper spec key")
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-instances", type=int, default=0)
    parser.add_argument("--wait-m3-minutes", type=int, default=15)
    parser.add_argument("--skip-m3", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--tag", default="sprint-start-dec4")
    args = parser.parse_args()
    critic_key, primary_mapper_key, secondary_judge_key = _resolve_judge_specs(
        args.judge_backend, args.critic, args.primary_mapper, args.secondary_judge
    )

    run_dir = ROOT / "results" / "runs" / args.run_id
    audit_dir = ROOT / "results" / "audit"
    metrics_path = ROOT / "results" / "summary" / "metrics.json"
    paper_dir = ROOT / "results" / "paper"

    print(f"\n=== SL5-EC-FALSIFY FULL SPRINT ORCHESTRATOR (run_id={args.run_id}) ===", flush=True)
    _ensure_git_tag(args.tag)
    baseline_models = _snapshot_adaption_models()
    m3_info = _launch_or_resume_m3(skip_m3=args.skip_m3)

    if _primary_sprint_complete(run_dir, args.fresh, args.models, args.max_instances):
        print(
            f"\n[3/7] All 104 M1+M2+control cell files already verified in {run_dir} -> skipping.",
            flush=True,
        )
    else:
        print(
            f"\n[3/7] Running {args.models} (G1/G2/G3 + A4/NC1/NC2 controls) -> {run_dir}",
            flush=True,
        )
        cli.cmd_run_sprint(
            argparse.Namespace(
                confirm_sprint_window=True,
                split="heldout",
                fresh=args.fresh,
                models=args.models,
                m3_model=args.m3_model,
                calls=args.calls,
                max_instances=args.max_instances,
                run_id=args.run_id,
                controls=True,
                workers=args.workers,
                no_fallback=not args.allow_fallback,
            )
        )

    print("\n[4/7] Checking AutoScientist M3 endpoint availability...", flush=True)
    m3_endpoint = _resolve_m3_endpoint(
        m3_info, baseline_models, args.m3_model, wait_minutes=args.wait_m3_minutes
    )
    if m3_endpoint:
        print(f"  Running M3_adapted ({m3_endpoint}) across held-out instances...", flush=True)
        cli.cmd_run_sprint(
            argparse.Namespace(
                confirm_sprint_window=True,
                split="heldout",
                fresh=False,
                models="M3_adapted",
                m3_model=m3_endpoint,
                calls=args.calls,
                max_instances=args.max_instances,
                run_id=args.run_id,
                controls=True,
                workers=args.workers,
                no_fallback=not args.allow_fallback,
            )
        )
    else:
        print(
            "  [M3 INFO] No live hosted M3 endpoint detected yet; proceeding with M1+M2 "
            "(re-run with `M3_MODEL=<id> make run-now` once deployed to add M3 incrementally).",
            flush=True,
        )

    print(
        f"\n[5/7] Running oracle-free critic ({critic_key}) + dual-judge mapper "
        f"(primary={primary_mapper_key}, secondary={secondary_judge_key})...",
        flush=True,
    )
    cli.cmd_map(
        argparse.Namespace(
            run_dir=str(run_dir),
            critic=critic_key,
            primary_mapper=primary_mapper_key,
            secondary_judge=secondary_judge_key,
            batch_size=6,
            workers=args.workers,
            fresh=False,
            no_fallback=not args.allow_fallback,
        )
    )

    sheet_path = audit_dir / "blind_audit_sheet.json"
    key_path = audit_dir / "unblinding_key.json"
    if _audit_has_human_labels(sheet_path):
        print(f"\n[6/7] Preserving existing human labels in {sheet_path}.", flush=True)
    else:
        print(f"\n[6/7] Building blinded n=200 human audit pack -> {audit_dir}", flush=True)
        cli.cmd_build_audit(argparse.Namespace(run_dir=str(run_dir), out_dir=str(audit_dir)))

    retest_candidates = sorted(audit_dir.glob("*retest*.json"))
    retest_str = str(retest_candidates[0]) if retest_candidates else ""
    print(
        f"\n[7/7] Aggregating metrics & rendering publication outputs -> {paper_dir}",
        flush=True,
    )
    cli.cmd_analyze(
        argparse.Namespace(
            run_dir=str(run_dir),
            out=str(metrics_path),
            audit_sheet=str(sheet_path) if sheet_path.exists() else "",
            unblinding_key=str(key_path) if key_path.exists() else "",
            retest_sheet=retest_str,
            n_boot=1000,
        )
    )
    cli.cmd_render_outputs(argparse.Namespace(metrics=str(metrics_path), out_dir=str(paper_dir)))

    print("\n=== AUTOMATED SPRINT PIPELINE COMPLETE ===", flush=True)
    print(f"  Metrics JSON : {metrics_path}")
    print(f"  Paper Outputs: {paper_dir} (Figures 1-3 PDF/PNG + Tables 1-3 .md/.tex + macros)")
    print(f"  Human Audit  : Run `make audit-human` to code {sheet_path} interactively.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
