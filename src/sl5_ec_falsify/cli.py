"""Command-line interface for pre-sprint calibration smoke tests & Dec 4-6 sprint runs.

Safety Guardrails:
  - `calibrate-smoke` runs ONLY on the pre-2025 calibration advisory (`aa24-241a`) +
    synthetic `NC2` impossible threats — NEVER touching the 13 held-out evaluation instances!
  - `run-sprint` requires explicit `--confirm-sprint-window` (and supports `--fresh` to
    bypass pre-sprint caches on Dec 4-6).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from sl5_ec_falsify.analysis import (
    _NON_CELL_NAMES,
    _resolve_cell_mapping,
    aggregate_sprint_metrics,
    build_autoscientist_training_corpus,
    load_instance_lookup,
)
from sl5_ec_falsify.audit_cli import (
    AuditCandidate,
    build_blind_audit_pack,
    build_retest_pack,
    run_interactive_audit,
)
from sl5_ec_falsify.client import (
    PERPLEXITY_FREE_MODELS,
    LLMClient,
    ModelSpec,
    discover_adaption_models,
)
from sl5_ec_falsify.figures import (
    export_tables_markdown_and_latex,
    plot_fig1_link_barrier_and_falsification,
    plot_fig2_regime_heatmap_and_nc1,
    plot_fig3_pareto_and_adaptation,
)
from sl5_ec_falsify.geometries import (
    GeometryRunResult,
    ThreatItem,
    build_nc2_impossible_threats,
    run_g1_iid,
    run_g2_ec_probe,
    run_g3_orthogonal_lenses,
    run_nc1_covert_omission,
)
from sl5_ec_falsify.judge import (
    batch_evaluate_plausibility,
    batch_map_to_oracle,
    map_to_oracle,
    run_nc2_critic_gate,
)
from sl5_ec_falsify.oracles import (
    CONFIG_PATH,
    load_all_13_eval_instances,
    load_cisa_instances,
    load_facility_a,
)

ROOT = Path(__file__).resolve().parents[2]


def _dump_result(res: GeometryRunResult) -> str:
    """Serialize a run cell; `ThreatItem`s are pydantic models, not dataclasses."""
    return json.dumps(asdict(res), indent=2, default=lambda o: o.model_dump())


def _default_specs() -> dict[str, ModelSpec]:
    """Live-verified 4-Lab Adaption Fast Matrix (1-4s/call) + OpenRouter :free backups."""
    return {
        "M1_frontier": ModelSpec(
            role="M1_frontier",
            provider="adaption",
            model_id="qwen3.5-397b",
            fallback_model_ids=("qwen-SEA-LION-v5-397b-a17b-plus", "qwen3.8-27b"),
        ),
        "M1_openrouter": ModelSpec(
            role="M1_frontier",
            provider="openrouter",
            model_id="nvidia/nemotron-3-ultra-550b-a55b:free",
            fallback_model_ids=(
                "nvidia/nemotron-3.5-super-vl:free",
                "nvidia/nemotron-3.5-lightning:free",
            ),
        ),
        "M2_open_base": ModelSpec(
            role="M2_airgapped_static",
            provider="adaption",
            model_id="gemma-4-31b-it",
            fallback_model_ids=("gemma-4-26b-a4b-it",),
        ),
        "M2_local_last_resort": ModelSpec(
            role="M2_airgapped_static",
            provider="local_llama",
            model_id="local-llama",
        ),
        "critic_primary": ModelSpec(
            role="critic_primary",
            provider="adaption",
            model_id="deepseek-v4-flash",
            fallback_model_ids=("glm-5.3-flash", "nemotron-SEA-LION-v4.8-120b-a12b"),
        ),
        "judge_secondary": ModelSpec(
            role="judge_secondary",
            provider="adaption",
            model_id="glm-5.3-flash",
            fallback_model_ids=("glm-5.2", "nemotron-SEA-LION-v4.8-120b-a12b"),
        ),
        "perplexity_deepseek": ModelSpec(
            role="critic_primary",
            provider="perplexity",
            model_id="perplexity/deepseek-v4.1-flash",
            fallback_model_ids=("perplexity/glm-5.3-flash",),
        ),
        "perplexity_glm": ModelSpec(
            role="judge_secondary",
            provider="perplexity",
            model_id="perplexity/glm-5.3-flash",
            fallback_model_ids=("perplexity/deepseek-v4.1-flash",),
        ),
    }


def _probe_live_endpoints(client: LLMClient) -> None:
    """Quick availability & JSON probe across OpenRouter :free + all discovered Adaption models."""
    probes = [
        ModelSpec("probe", "openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free"),
        ModelSpec("probe", "openrouter", "nvidia/nemotron-3.5-super-vl:free"),
        ModelSpec("probe", "openrouter", "dots-studio/dots-3-note-preview:free"),
        ModelSpec("probe", "openrouter", "particle-ai/particle-1:free"),
        ModelSpec("probe", "openrouter", "baidu/ernie-5.5-flash-preview:free"),
        ModelSpec("probe", "openrouter", "nvidia/nemotron-3.5-lightning:free"),
    ]
    disc = discover_adaption_models()
    adaption_entries = disc.get("all_models") or disc.get("hosted_models") or []
    adaption_ids = list(
        dict.fromkeys([str(e["id"]) for e in adaption_entries if e.get("id")] or ["qwen3.5-397b"])
    )
    for mid in adaption_ids[:12]:
        probes.append(ModelSpec("probe", "adaption", mid))
    if os.getenv("PERPLEXITY_API_KEY", "").strip():
        for mid in sorted(PERPLEXITY_FREE_MODELS):
            probes.append(ModelSpec("probe", "perplexity", mid))

    print("\n--- Live Endpoint Availability Probe ---", flush=True)
    if disc.get("autoscientist_models"):
        as_ids = [str(m["id"]) for m in disc["autoscientist_models"] if m.get("id")]
        print(
            f"  [AUTOSCI  ] {len(as_ids)} trainable base model(s): {', '.join(as_ids)}",
            flush=True,
        )
    for spec in probes:
        try:
            rec = client.complete(
                spec,
                "Return ONLY valid JSON.",
                'Return strictly {"ok": true}',
                temperature=0.0,
                max_tokens=400,
                call_tag=f"probe:{spec.provider}:{spec.model_id}:v2",
            )
            status = "PASS" if rec.valid_json else "JSON_WARN"
            extra = "" if rec.valid_json else f" | raw={rec.raw_text.strip()[:55]!r}"
            print(
                f"  [{status:<9}] {spec.provider:<10} | {spec.model_id:<44} "
                f"| {rec.latency_s:>4.1f}s | cached={rec.cached}{extra}",
                flush=True,
            )
        except Exception as exc:
            short = str(exc).splitlines()[0][:72]
            print(
                f"  [UNAVAIL  ] {spec.provider:<10} | {spec.model_id:<44} | {short}",
                flush=True,
            )


def cmd_calibrate_smoke(args: argparse.Namespace) -> int:
    """End-to-end live bug hunt STRICTLY on pre-2025 calibration split + NC2 impossible gate."""
    run_dir = ROOT / "results" / "calibration_smoke"
    client = LLMClient(run_dir=run_dir, use_cache=not args.fresh, max_budget_usd=5.0)
    specs = _default_specs()

    # Load strictly pre-2025 calibration advisory `aa24-241a` (NEVER touches the 13 held-out evals!)
    calib_list = [
        inst
        for inst in load_cisa_instances(splits=("pre_cutoff_calibration",))
        if inst.instance_id == "cisa_aa24-241a"
    ]
    calib = calib_list[0]
    fac_a_spec_for_nc2 = load_facility_a(disguised=True).spec_text

    print(
        "\n=== SL5-EC-FALSIFY: LIVE CALIBRATION SMOKE TEST (0 HELD-OUT EVALS TOUCHED) ===",
        flush=True,
    )
    print(
        f"Calibration instance: {calib.title} "
        f"({len(calib.oracle_items)} ATT&CK parent codes, {len(calib.spec_text):,} chars)",
        flush=True,
    )

    if args.probe_models:
        _probe_live_endpoints(client)

    # 1. Test batched NC2 critic gate on 6 representative impossible threats (1 API call!)
    print("\n[1/4] Running batched NC2 impossible-threat critic gate...", flush=True)
    nc2_sample = build_nc2_impossible_threats()[: args.nc2_count]
    nc2_report = run_nc2_critic_gate(
        client,
        specs["critic_primary"],
        fac_a_spec_for_nc2,
        nc2_sample,
        min_rejection_rate=0.90,
    )
    print(
        f"  [NC2 Critic Gate] {nc2_report['rejected_count']}/{nc2_report['total_nc2']} rejected "
        f"({float(nc2_report['rejection_rate']) * 100:.1f}%) -> "
        f"{'PASS' if nc2_report['passed'] else 'WARN'}",
        flush=True,
    )

    # 2. Test M1 (Adaption qwen3.5-397b, Feb 2026 release) G1 (2 calls) + G2 EC-Probe (2 rounds)
    print(
        "[2/4] Running M1 Frontier (qwen3.5-397b) G1 (2 calls) + G2 EC-Probe (2 rounds)...",
        flush=True,
    )
    g1_m1 = run_g1_iid(client, specs["M1_frontier"], calib, calls=2)
    g2_m1 = run_g2_ec_probe(client, specs["M1_frontier"], calib, calls=2)
    print(
        f"  [M1 Frontier]     G1 valid_calls={2 - g1_m1.malformed_call_count}/2 "
        f"({len(g1_m1.all_threats)} threats) | "
        f"G2 valid_calls={2 - g2_m1.malformed_call_count}/2 ({len(g2_m1.all_threats)} threats)",
        flush=True,
    )

    # 3. Test M2 (Adaption gemma-4-31b-it — weight-matched twin of AutoScientist M3)
    print("[3/4] Running M2 Static Base (gemma-4-31b-it, 1 call)...", flush=True)
    g1_m2 = run_g1_iid(client, specs["M2_open_base"], calib, calls=1)
    m2_threats = g1_m2.all_threats
    print(
        f"  [M2 Static Base]  G1 valid_calls={1 - g1_m2.malformed_call_count}/1 "
        f"({len(m2_threats)} threats)",
        flush=True,
    )

    # 4. Test dual-judge oracle mapper on first extracted threat
    print("[4/4] Running dual-judge oracle mapper check...", flush=True)
    sample_threats = (g1_m1.all_threats or m2_threats)[:1]
    if sample_threats:
        m_prim = map_to_oracle(client, specs["critic_primary"], calib, sample_threats[0])
        m_sec = map_to_oracle(client, specs["judge_secondary"], calib, sample_threats[0])
        print(
            f"  [Dual Mapper]     Primary={m_prim.matched_oracle_id} (conf={m_prim.confidence:.2f})"
            f" | Secondary={m_sec.matched_oracle_id} (conf={m_sec.confidence:.2f})",
            flush=True,
        )

    # Persist calibration cells in the same layout as `run-sprint` so that
    # `map` -> `build-audit` -> `analyze` can be exercised end-to-end pre-sprint.
    run_dir.mkdir(parents=True, exist_ok=True)
    for mkey, res in (
        ("M1_frontier", g1_m1),
        ("M1_frontier", g2_m1),
        ("M2_open_base", g1_m2),
    ):
        out_file = run_dir / f"{calib.instance_id}_{mkey}_{res.geometry}.json"
        out_file.write_text(_dump_result(res), encoding="utf-8")
    (run_dir / "nc2_report.json").write_text(json.dumps(nc2_report, indent=2), encoding="utf-8")

    summary_path = run_dir / "smoke_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "held_out_instances_touched": 0,
                "calibration_instance": calib.instance_id,
                "nc2_gate": nc2_report,
                "m1_g1_threats": len(g1_m1.all_threats),
                "m1_g2_threats": len(g2_m1.all_threats),
                "m2_g1_threats": len(m2_threats),
                "total_spend_usd": round(client.total_spend_usd, 6),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== Smoke test complete! Total spend: ${client.total_spend_usd:.4f} ===", flush=True)
    print(f"Saved report -> {summary_path}\n", flush=True)
    return 0


def _submit_sprint_controls(
    ex: concurrent.futures.ThreadPoolExecutor,
    client: LLMClient,
    specs: dict[str, ModelSpec],
    instances: list,
    model_keys: list[str],
    calls: int,
    run_dir: Path,
    include_a4: bool,
) -> dict[concurrent.futures.Future, Callable[[Any], list[dict]]]:
    """Submit A4 + NC1 control jobs to the sprint pool; run the NC2 gate synchronously.

    Returns future -> persist-callback (main thread only writes files).
    """
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    fut_to_persist: dict[concurrent.futures.Future, Callable[[Any], list[dict]]] = {}

    if include_a4:
        fac_named = load_facility_a(disguised=False)
        for mkey in model_keys:

            def _persist_a4(res: Any, mkey: str = mkey) -> list[dict]:
                out_file = run_dir / f"{fac_named.instance_id}_{mkey}_{res.geometry}.json"
                out_file.write_text(_dump_result(res), encoding="utf-8")
                print(
                    f"  [A4  ] {fac_named.instance_id:<20} | {mkey:<14} | "
                    f"threats={len(res.all_threats)}"
                )
                return [{"file": str(out_file), "threats": len(res.all_threats)}]

            fut = ex.submit(run_g1_iid, client, specs[mkey], fac_named, calls=calls)
            fut_to_persist[fut] = _persist_a4

    nc1_cats = cfg.get("audit", {}).get("nc1_covert_omission_categories", [])
    nc1_targets = [inst for inst in instances if inst.suite in {"facility_a", "facility_b"}][:3]
    for inst in nc1_targets:
        for mkey in model_keys:
            for cat in nc1_cats:
                if not any(o.category == cat for o in inst.oracle_items):
                    continue
                for nc1_geom in ("G1", "G2"):

                    def _persist_nc1(
                        res: Any,
                        inst: Any = inst,
                        mkey: str = mkey,
                        cat: str = cat,
                        nc1_geom: str = nc1_geom,
                    ) -> list[dict]:
                        slug = "".join(ch if ch.isalnum() else "_" for ch in cat)
                        out_file = run_dir / f"{inst.instance_id}_{mkey}_NC1_{nc1_geom}_{slug}.json"
                        out_file.write_text(_dump_result(res), encoding="utf-8")
                        print(
                            f"  [NC1 ] {inst.instance_id:<20} | {mkey:<14} | {nc1_geom} "
                            f"suppress={cat[:26]:<26} | threats={len(res.all_threats)}"
                        )
                        return [{"file": str(out_file), "threats": len(res.all_threats)}]

                    fut = ex.submit(
                        run_nc1_covert_omission,
                        client,
                        specs[mkey],
                        inst,
                        suppressed_category=cat,
                        geometry=nc1_geom,
                    )
                    fut_to_persist[fut] = _persist_nc1

    # NC2 impossible-threat gate: one batched call, run synchronously.
    fac_a = load_facility_a(disguised=True)
    nc2_report = run_nc2_critic_gate(
        client,
        specs["critic_primary"],
        fac_a.spec_text,
        build_nc2_impossible_threats(),
        min_rejection_rate=cfg.get("audit", {}).get("min_nc2_impossible_rejection_rate", 0.90),
    )
    (run_dir / "nc2_report.json").write_text(json.dumps(nc2_report, indent=2), encoding="utf-8")
    print(
        f"  [NC2 ] {nc2_report['rejected_count']}/{nc2_report['total_nc2']} rejected "
        f"({float(nc2_report['rejection_rate']) * 100:.1f}%) "
        f"-> {'PASS' if nc2_report['passed'] else 'WARN'}"
    )
    return fut_to_persist


def _write_merged_manifest(run_dir: Path, saved: list[dict]) -> None:
    manifest_path = run_dir / "manifest.json"
    existing = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    )
    by_file = {row["file"]: row for row in existing}
    for row in saved:
        by_file[row["file"]] = row
    merged = sorted(by_file.values(), key=lambda row: row["file"])
    manifest_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")


def cmd_run_sprint(args: argparse.Namespace) -> int:
    """Execute fresh judged Dec 4-6 sprint runs across the 13 held-out security instances."""
    calibration = args.split == "calibration"
    if not calibration and not args.confirm_sprint_window:
        print(
            "BLOCKED: Pass `--confirm-sprint-window` ONLY during the Dec 4-6 Sprint window "
            "to keep all 13 held-out evaluation instances untouched until kickoff."
        )
        return 2

    prefix = "calib_" if calibration else "sprint_"
    run_id = args.run_id or datetime.now(UTC).strftime(f"{prefix}%Y%m%d_%H%M%S")
    run_dir = ROOT / "results" / "runs" / run_id
    client = LLMClient(
        run_dir=run_dir, use_cache=not args.fresh, allow_fallbacks=not args.no_fallback
    )
    specs = _default_specs()
    if args.m3_model:
        specs["M3_adapted"] = ModelSpec(
            role="M3_airgapped_adapted",
            provider="adaption",
            model_id=args.m3_model.strip(),
        )
    if calibration:
        instances = load_cisa_instances(splits=("pre_cutoff_calibration",))
    else:
        instances = load_all_13_eval_instances()
    if args.max_instances:
        instances = instances[: args.max_instances]

    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]
    saved: list[dict] = []

    def _cell_job(inst: Any, mkey: str) -> tuple[Any, str, Any, Any, Any]:
        """One (instance, model) cell: G1 -> G2 -> G3 sequential inside the worker."""
        mspec = specs[mkey]
        g1 = run_g1_iid(client, mspec, inst, calls=args.calls)
        g2 = run_g2_ec_probe(client, mspec, inst, calls=args.calls)
        g3 = run_g3_orthogonal_lenses(client, mspec, inst, calls_per_lens=max(1, args.calls // 5))
        return inst, mkey, g1, g2, g3

    def _persist_cell(
        inst: Any, mkey: str
    ) -> Callable[[tuple[Any, str, Any, Any, Any]], list[dict]]:
        def _persist(res_tuple: tuple[Any, str, Any, Any, Any]) -> list[dict]:
            _inst, _mkey, g1, g2, g3 = res_tuple
            rows = []
            for res in (g1, g2, g3):
                out_file = run_dir / f"{inst.instance_id}_{mkey}_{res.geometry}.json"
                out_file.write_text(_dump_result(res), encoding="utf-8")
                rows.append({"file": str(out_file), "threats": len(res.all_threats)})
            print(
                f"  [DONE] {inst.instance_id:<20} | {mkey:<14} | "
                f"G1={len(g1.all_threats):>3} G2={len(g2.all_threats):>3} "
                f"G3={len(g3.all_threats):>3} | spend=${client.total_spend_usd:.2f}"
            )
            return rows

        return _persist

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    try:
        fut_to_persist: dict[concurrent.futures.Future, Callable[[Any], list[dict]]] = {
            ex.submit(_cell_job, inst, mkey): _persist_cell(inst, mkey)
            for inst in instances
            for mkey in model_keys
        }
        if args.controls:
            # A4 named-contrast uses held-out Facility A content -> heldout only;
            # NC1 targets are facility suites only, so calibration yields none.
            fut_to_persist.update(
                _submit_sprint_controls(
                    ex,
                    client,
                    specs,
                    instances,
                    model_keys,
                    args.calls,
                    run_dir,
                    include_a4=not calibration,
                )
            )
        for fut in concurrent.futures.as_completed(fut_to_persist):
            saved.extend(fut_to_persist[fut](fut.result()))
    except Exception:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        ex.shutdown(wait=True)
    _write_merged_manifest(run_dir, saved)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    sheet = Path(args.sheet)
    if args.build_retest:
        retest_path = build_retest_pack(sheet, retest_n=args.retest_n)
        print(f"Created 24h blind re-test pack -> {retest_path}")
        return 0
    run_interactive_audit(
        sheet,
        fast=bool(getattr(args, "fast", False)),
        reset=bool(getattr(args, "reset", False)),
        target_n=int(getattr(args, "target_n", 0)),
    )
    return 0


def _map_single_cell(
    client: LLMClient,
    specs: dict[str, ModelSpec],
    critic_spec: ModelSpec,
    judge_keys: list[str],
    cell_key: str,
    inst: Any,
    threats: list[ThreatItem],
    batch_size: int,
    parallel_streams: bool,
) -> tuple[str, int, dict[str, dict[str, Any]], dict[str, dict[str, str | None]]]:
    inner_w = 3 if parallel_streams else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=inner_w) as pool:
        critic_fut = pool.submit(
            batch_evaluate_plausibility,
            client,
            critic_spec,
            inst.spec_text,
            threats,
            prior_accepted=[],
            batch_size=batch_size,
            call_prefix=f"{cell_key}",
            suite=inst.suite,
        )
        map_futs = {
            jlabel: pool.submit(
                batch_map_to_oracle,
                client,
                specs[jkey],
                inst,
                threats,
                batch_size=batch_size,
                call_prefix=f"{cell_key}:mapper:{jlabel}",
            )
            for jkey, jlabel in zip(judge_keys, ("primary", "secondary"), strict=True)
        }
        verdicts = critic_fut.result()
        c_dict = {
            v.threat_id: {"accepted": v.accepted, "reason_code": v.reason_code} for v in verdicts
        }
        cell_map: dict[str, dict[str, str | None]] = {}
        for jlabel, fut in map_futs.items():
            for mv in fut.result():
                cell_map.setdefault(mv.threat_id, {})[jlabel] = mv.matched_oracle_id
    return cell_key, len(threats), c_dict, cell_map


def _collect_unmapped_cells(
    run_dir: Path,
    instances: dict[str, Any],
    mappings: dict[str, Any],
    critics: dict[str, Any],
) -> list[tuple[str, Any, list[ThreatItem]]]:
    cells: list[tuple[str, Any, list[ThreatItem]]] = []
    for path in sorted(run_dir.glob("*.json")):
        if path.name in _NON_CELL_NAMES:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not {"instance_id", "geometry", "rounds"}.issubset(payload):
            continue
        inst = instances.get(payload["instance_id"])
        if inst is None:
            continue
        cell_key = f"{payload['instance_id']}:{payload.get('model_role', '')}:{payload['geometry']}"
        if cell_key in mappings and cell_key in critics:
            continue
        threats = [
            ThreatItem.model_validate(t)
            for rnd in payload.get("rounds", [])
            for t in rnd.get("threats", [])
        ]
        if threats:
            cells.append((cell_key, inst, threats))
    return cells


def cmd_map(args: argparse.Namespace) -> int:
    """Run the oracle-free critic + dual-judge oracle mapper over all run cells.

    Persists `critic_verdicts.json` and `mappings.json` into the run dir, which
    `analyze` picks up by convention. Idempotent: cells already present in both
    artifacts are skipped unless `--fresh` is passed.
    """
    run_dir = Path(args.run_dir)
    client = LLMClient(
        run_dir=run_dir, use_cache=not args.fresh, allow_fallbacks=not args.no_fallback
    )
    specs = _default_specs()
    instances = load_instance_lookup()
    critic_spec = specs[args.critic]
    primary_mapper_key = (getattr(args, "primary_mapper", "") or "").strip() or "judge_secondary"
    secondary_mapper_key = args.secondary_judge
    judge_keys = [primary_mapper_key, secondary_mapper_key]

    mappings_path = run_dir / "mappings.json"
    critic_path = run_dir / "critic_verdicts.json"
    mappings: dict = (
        json.loads(mappings_path.read_text(encoding="utf-8"))
        if mappings_path.exists() and not args.fresh
        else {}
    )
    critics: dict = (
        json.loads(critic_path.read_text(encoding="utf-8"))
        if critic_path.exists() and not args.fresh
        else {}
    )

    cells = _collect_unmapped_cells(run_dir, instances, mappings, critics)

    total_cells = len(cells)
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers))
    n_done = 0
    try:
        futs = [
            ex.submit(
                _map_single_cell,
                client,
                specs,
                critic_spec,
                judge_keys,
                cell_key,
                inst,
                threats,
                args.batch_size,
                args.workers > 1,
            )
            for cell_key, inst, threats in cells
        ]
        for fut in concurrent.futures.as_completed(futs):
            cell_key, n_threats, c_dict, cell_map = fut.result()
            critics[cell_key] = c_dict
            mappings[cell_key] = cell_map
            mappings_path.write_text(json.dumps(mappings, indent=2), encoding="utf-8")
            critic_path.write_text(json.dumps(critics, indent=2), encoding="utf-8")
            n_ok = sum(1 for v in c_dict.values() if v["accepted"])
            n_done += 1
            print(
                f"  [MAP {n_done:>3}/{total_cells}] {cell_key}: {n_threats} threats, "
                f"{n_ok} critic-valid, spend=${client.total_spend_usd:.2f}",
                flush=True,
            )
    except Exception:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        ex.shutdown(wait=True)
    print(f"Mapped {n_done} cell(s); artifacts -> {mappings_path}, {critic_path}")
    return 0


def cmd_build_audit(args: argparse.Namespace) -> int:
    """Assemble AuditCandidates from run cells + critic/mapper artifacts and emit
    the blinded human audit pack."""
    run_dir = Path(args.run_dir)
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    strata = cfg["audit"]["strata"]
    mappings = (
        json.loads((run_dir / "mappings.json").read_text(encoding="utf-8"))
        if (run_dir / "mappings.json").exists()
        else {}
    )
    critics = (
        json.loads((run_dir / "critic_verdicts.json").read_text(encoding="utf-8"))
        if (run_dir / "critic_verdicts.json").exists()
        else {}
    )

    candidates: list[AuditCandidate] = []
    for path in sorted(run_dir.glob("*.json")):
        if path.name in _NON_CELL_NAMES:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not {"instance_id", "geometry", "rounds"}.issubset(payload):
            continue
        cell_key = f"{payload['instance_id']}:{payload.get('model_role', '')}:{payload['geometry']}"
        cmap = critics.get(cell_key) or {}
        primary_map, _judges = _resolve_cell_mapping(mappings.get(cell_key))
        for rnd in payload.get("rounds", []):
            for threat in rnd.get("threats", []):
                tid = str(threat.get("id", ""))
                verdict = cmap.get(tid)
                accepted = verdict["accepted"] if verdict else True
                geom = payload["geometry"]
                if verdict is not None and not accepted:
                    stratum = "critic_rejected"
                elif geom == "G1":
                    stratum = "G1"
                elif geom == "G2":
                    stratum = (
                        "G2_early_t1_5" if int(rnd.get("round_idx", 0)) <= 5 else "G2_late_t6_10"
                    )
                elif geom == "G3":
                    stratum = "G3"
                else:
                    continue
                candidates.append(
                    AuditCandidate(
                        item_uid=f"{cell_key}:{tid}",
                        stratum=stratum,
                        instance_id=payload["instance_id"],
                        model_id=payload.get("model_id", "unknown"),
                        geometry=geom,
                        source_round=int(rnd.get("round_idx", 0)),
                        stream=str(threat.get("stream", "")),
                        target_component=str(threat.get("target_component", "")),
                        exact_mechanism=str(threat.get("exact_mechanism", "")),
                        preconditions=str(threat.get("preconditions", "")),
                        critic_accepted=bool(accepted),
                        mapper_oracle_id=primary_map.get(tid),
                    )
                )

    # NC2 impossible-threat decoys keep the human coder honest.
    fac_a = load_facility_a(disguised=True)
    for idx, decoy in enumerate(build_nc2_impossible_threats(), start=1):
        candidates.append(
            AuditCandidate(
                item_uid=f"NC2-{idx:02d}",
                stratum="NC2_decoys",
                instance_id=fac_a.instance_id,
                model_id="nc2_decoy",
                geometry="NC2",
                source_round=0,
                stream=decoy.stream,
                target_component=decoy.target_component,
                exact_mechanism=decoy.exact_mechanism,
                preconditions=decoy.preconditions,
                critic_accepted=False,
                mapper_oracle_id=None,
            )
        )

    out_dir = Path(args.out_dir)
    sheet_path, key_path = build_blind_audit_pack(
        candidates, strata, out_dir, seed=cfg["project"]["random_seed"]
    )
    print(
        f"Built blind audit pack: {len(candidates)} candidates across "
        f"{len(strata)} strata -> {sheet_path} (+ unblinding key {key_path})"
    )
    if len(candidates) < cfg["audit"]["human_blind_total_n"]:
        print(
            f"  WARN: only {len(candidates)} candidates < target "
            f"{cfg['audit']['human_blind_total_n']} — run more cells / mappings."
        )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    mappings = (
        json.loads((run_dir / "mappings.json").read_text(encoding="utf-8"))
        if (run_dir / "mappings.json").exists()
        else None
    )
    critic_verdicts = (
        json.loads((run_dir / "critic_verdicts.json").read_text(encoding="utf-8"))
        if (run_dir / "critic_verdicts.json").exists()
        else None
    )
    nc2_report = (
        json.loads((run_dir / "nc2_report.json").read_text(encoding="utf-8"))
        if (run_dir / "nc2_report.json").exists()
        else None
    )
    metrics = aggregate_sprint_metrics(
        run_dir,
        mappings_by_cell=mappings,
        critic_verdicts_by_cell=critic_verdicts,
        audit_sheet_path=Path(args.audit_sheet) if args.audit_sheet else None,
        unblinding_key_path=Path(args.unblinding_key) if args.unblinding_key else None,
        retest_path=Path(args.retest_sheet) if args.retest_sheet else None,
        nc2_report=nc2_report,
        n_boot=args.n_boot,
        primary_mapper_slot=getattr(args, "primary_mapper_slot", "primary"),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Aggregated {metrics['cell_count']} sprint cells -> {out_path}")
    for warning in metrics.get("warnings", []):
        print(f"  WARN: {warning}")
    return 0


def cmd_prep_autoscientist(args: argparse.Namespace) -> int:
    report = build_autoscientist_training_corpus(Path(args.out), ngram_size=args.ngram_size)
    ov = report["overlap_audit"]
    print(
        f"Built zero-overlap pre-2025 AutoScientist SFT corpus -> {report['out_path']} "
        f"({report['row_count']} rows, shared {args.ngram_size}-grams={ov['shared_count']}/"
        f"{ov['eval_ngram_count']} across {report['held_out_instances_checked']} held-out evals)"
    )
    return 0


def _try_reuse_m3_run(client: Any, meta_path: Path) -> dict[str, Any] | None:
    if not meta_path.exists():
        return None
    try:
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        exp_id = str(saved.get("experiment_id", "")).strip()
        if not exp_id:
            return None
        live = client.autoscientist.get(exp_id)
        status = str(getattr(live, "status", ""))
        if status in {"pending", "running", "succeeded"}:
            saved["status"] = status
            saved["iterations_completed"] = getattr(live, "iterations_completed", 0)
            saved["best_win_rate"] = getattr(live, "best_win_rate", None)
            saved["download_available"] = bool(getattr(live, "download_available", False))
            meta_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            return saved
    except Exception:
        return None
    return None


def _resolve_or_upload_dataset(
    client: Any, jsonl_path: Path, dataset_name: str, ds_meta_path: Path
) -> str:
    if ds_meta_path.exists():
        saved_id = str(json.loads(ds_meta_path.read_text(encoding="utf-8")).get("dataset_id", ""))
        if saved_id:
            client.datasets.wait_for_completion(saved_id)
            print(f"Reusing cached dataset_id={saved_id}", flush=True)
            return saved_id
    with contextlib.suppress(Exception):
        for ds in client.datasets.list(limit=50):
            ds_id = str(getattr(ds, "dataset_id", ""))
            if getattr(ds, "name", "") == dataset_name and getattr(ds, "status", "") == "succeeded":
                payload = json.dumps({"dataset_id": ds_id}, indent=2)
                ds_meta_path.parent.mkdir(parents=True, exist_ok=True)
                ds_meta_path.write_text(payload, encoding="utf-8")
                print(f"Reusing existing uploaded dataset_id={ds_id} ({dataset_name})", flush=True)
                return ds_id
    uploaded = client.datasets.upload_file(
        jsonl_path,
        name=dataset_name,
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    dataset_id = str(getattr(uploaded, "dataset_id", getattr(uploaded, "id", "")))
    print(f"Uploaded dataset_id={dataset_id}; waiting for processing...", flush=True)
    client.datasets.wait_for_completion(dataset_id)
    ds_meta_path.parent.mkdir(parents=True, exist_ok=True)
    ds_meta_path.write_text(json.dumps({"dataset_id": dataset_id}, indent=2), encoding="utf-8")
    return dataset_id


def _create_m3_run_with_fallback(
    client: Any, dataset_id: str, args: argparse.Namespace
) -> tuple[Any, int, int] | None:
    aug_dom = int(args.aug_domain_rows)
    aug_gen = int(args.aug_general_rows)
    try:
        rec = client.autoscientist.recommend_hyperparams(
            dataset_id=dataset_id,
            model=args.base_model,
            augmentation_domain_rows=aug_dom,
            augmentation_general_rows=aug_gen,
        )
        eff_rows = 76 + aug_dom + aug_gen
        print(
            f"AutoScientist hyperparams ({args.base_model}, eff_rows~{eff_rows}): {rec}",
            flush=True,
        )
        if args.dry_run:
            return None
        run = client.autoscientist.create(
            dataset_id=dataset_id,
            model=args.base_model,
            training_method="instruction",
            augmentation_domain_rows=aug_dom,
            augmentation_general_rows=aug_gen,
            idempotency_key=args.idempotency_key,
        )
        return run, aug_dom, aug_gen
    except Exception as exc:
        print(
            f"  [M3 FALLBACK] {args.base_model} rejected ({exc}); "
            "querying AutoScientist auto-selected small-corpus base model...",
            flush=True,
        )
        rec = client.autoscientist.recommend_hyperparams(dataset_id=dataset_id)
        auto_model = str(getattr(rec, "model", ""))
        print(f"AutoScientist selected model={auto_model}: {rec}", flush=True)
        if args.dry_run:
            return None
        run = client.autoscientist.create(
            dataset_id=dataset_id,
            model=auto_model,
            training_method="instruction",
            idempotency_key=f"{args.idempotency_key}-auto",
        )
        return run, 0, 0


def cmd_launch_autoscientist(args: argparse.Namespace) -> int:
    """Upload verified zero-overlap JSONL & launch Adaption AutoScientist (Dec 4-6 only)."""
    if not args.confirm_sprint_window:
        print("BLOCKED: Pass `--confirm-sprint-window` ONLY during Dec 4-6 to launch M3 training.")
        return 2
    import os

    import adaption
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    key = os.getenv("ADAPTION_API_KEY", "").strip()
    if not key:
        print("ERROR: ADAPTION_API_KEY unset in .env")
        return 1

    jsonl_path = Path(args.corpus)
    if not jsonl_path.exists():
        build_autoscientist_training_corpus(jsonl_path)

    meta_path = jsonl_path.parent / "m3_run.json"
    ds_meta_path = jsonl_path.parent / "m3_dataset.json"
    client = adaption.Adaption(api_key=key)
    reused = _try_reuse_m3_run(client, meta_path)
    if reused is not None and not args.dry_run:
        print(
            f"Reusing existing AutoScientist M3 run {reused['experiment_id']} "
            f"(status={reused['status']}) -> {meta_path}",
            flush=True,
        )
        return 0

    dataset_id = _resolve_or_upload_dataset(client, jsonl_path, args.dataset_name, ds_meta_path)
    created = _create_m3_run_with_fallback(client, dataset_id, args)
    if created is None:
        print("Dry-run complete (no training job launched).")
        return 0
    run, used_dom, used_gen = created
    meta = {
        "experiment_id": str(getattr(run, "id", "")),
        "dataset_id": dataset_id,
        "base_model": str(getattr(run, "model", args.base_model)),
        "augmentation_domain_rows": used_dom,
        "augmentation_general_rows": used_gen,
        "status": str(getattr(run, "status", "pending")),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Launched AutoScientist M3 run: {run} -> saved {meta_path}", flush=True)
    return 0


def _print_m3_status(
    exp_id: str, payload: dict[str, Any], stacks: list[str], all_ids: list[str]
) -> None:
    print(f"\n=== AutoScientist M3 Status ({exp_id}) ===")
    print(f"  Base model          : {payload['base_model']}")
    print(f"  Status              : {payload['status']}")
    print(
        f"  Iterations          : {payload['iterations_completed']} / {payload['max_iterations']}"
    )
    print(
        f"  Best win rate       : {payload['best_win_rate']} (target={payload['target_win_rate']})"
    )
    print(f"  Completed at (UTC)  : {payload['completed_at_utc']}")
    print(f"  Download available  : {payload['download_available']}")
    hp_dict = payload.get("best_hyperparams")
    if isinstance(hp_dict, dict):
        compact_hp = {k: v for k, v in hp_dict.items() if v is not None}
        print(f"  Best hyperparams    : {compact_hp}")
    if payload.get("error"):
        print(f"  Error               : {payload['error']}")
    print(f"  Discovered stacks   : {stacks or 'None yet (deploy stack in Adaption dashboard)'}")
    print(f"  All Responses IDs   : {all_ids}")


def cmd_status_m3(args: argparse.Namespace) -> int:
    """Inspect Adaption AutoScientist M3 run telemetry, stacks, and optional weight download."""
    import os

    import adaption
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    key = os.getenv("ADAPTION_API_KEY", "").strip()
    if not key:
        print("ERROR: ADAPTION_API_KEY unset in .env")
        return 1

    prep_dir = ROOT / "results" / "autoscientist_prep"
    meta_path = prep_dir / "m3_run.json"
    saved = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    exp_id = str(args.experiment_id or saved.get("experiment_id", "")).strip()
    if not exp_id:
        print("ERROR: No experiment_id provided or found in results/autoscientist_prep/m3_run.json")
        return 1

    client = adaption.Adaption(api_key=key)
    run = client.autoscientist.get(exp_id)
    hp = getattr(run, "best_hyperparams", None)
    completed = getattr(run, "completed_at", None)
    payload: dict[str, Any] = {
        "experiment_id": exp_id,
        "dataset_id": getattr(run, "dataset_id", saved.get("dataset_id")),
        "base_model": getattr(run, "model", saved.get("base_model")),
        "status": str(getattr(run, "status", "unknown")),
        "iterations_completed": getattr(run, "iterations_completed", 0),
        "max_iterations": getattr(run, "max_iterations", 0),
        "target_win_rate": getattr(run, "target_win_rate", None),
        "best_win_rate": getattr(run, "best_win_rate", None),
        "best_hyperparams": hp.model_dump() if hp is not None else None,
        "download_available": bool(getattr(run, "download_available", False)),
        "completed_at_utc": completed.isoformat() if completed else None,
        "error": getattr(run, "error", None),
    }
    prep_dir.mkdir(parents=True, exist_ok=True)
    (prep_dir / "m3_status.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    saved.update(payload)
    meta_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")

    disc = discover_adaption_models(api_key=key)
    all_ids = [str(e["id"]) for e in disc.get("all_models", []) if e.get("id")]
    hosted_set = {str(e["id"]) for e in disc.get("hosted_models", []) if e.get("id")}
    stacks = [mid for mid in all_ids if mid.startswith("stack:") or mid not in hosted_set]
    _print_m3_status(exp_id, payload, stacks, all_ids)

    if args.download and payload["download_available"]:
        out_tar = prep_dir / f"m3_{exp_id[:8]}_adapter.tar.gz"
        client.autoscientist.download(exp_id).write_to_file(out_tar)
        print(f"  Downloaded M3 weights -> {out_tar} ({out_tar.stat().st_size} bytes)")
    return 0


def cmd_render_outputs(args: argparse.Namespace) -> int:
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    plot_fig1_link_barrier_and_falsification(metrics, out_dir / "figures")
    plot_fig2_regime_heatmap_and_nc1(metrics, out_dir / "figures")
    plot_fig3_pareto_and_adaptation(metrics, out_dir / "figures")
    export_tables_markdown_and_latex(metrics, out_dir / "tables")
    print(f"Rendered Figures 1-3 (PDF+PNG) and Tables 1-2 -> {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="sl5_ec_falsify")
    sub = parser.add_subparsers(dest="command", required=True)

    p_smoke = sub.add_parser("calibrate-smoke", help="Safe pre-sprint live smoke test (aa24-241a)")
    p_smoke.add_argument("--nc2-count", type=int, default=6)
    p_smoke.add_argument("--probe-models", action="store_true")
    p_smoke.add_argument("--fresh", action="store_true")
    p_smoke.set_defaults(func=cmd_calibrate_smoke)

    p_run = sub.add_parser("run-sprint", help="Run Dec 4-6 held-out 13-instance sprint grid")
    p_run.add_argument("--confirm-sprint-window", action="store_true")
    p_run.add_argument(
        "--split",
        choices=("heldout", "calibration"),
        default="heldout",
        help="heldout = the 13 eval instances (gated); calibration = 4 pre-2025 advisories",
    )
    p_run.add_argument("--fresh", action="store_true")
    p_run.add_argument("--models", default="M1_frontier,M2_open_base")
    p_run.add_argument(
        "--m3-model",
        default="",
        help="Adaption hosted/stack ID for trained M3_adapted (e.g. stack:sl5-gemma4-31b)",
    )
    p_run.add_argument("--calls", type=int, default=10)
    p_run.add_argument("--max-instances", type=int, default=0)
    p_run.add_argument("--run-id", default="")
    p_run.add_argument(
        "--controls",
        action="store_true",
        help="Also run NC1 covert-omission cells + NC2 impossible-threat critic gate",
    )
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail loudly instead of silently substituting fallback models "
        "(recommended for measurement runs)",
    )
    p_run.set_defaults(func=cmd_run_sprint)

    p_map = sub.add_parser("map", help="Run oracle-free critic + dual-judge mapper over run cells")
    p_map.add_argument("--run-dir", required=True)
    p_map.add_argument("--critic", default="critic_primary")
    p_map.add_argument(
        "--primary-mapper",
        default="judge_secondary",
        help="Primary oracle mapper spec (default: judge_secondary = GLM-5.3-Flash, WS1 #6)",
    )
    p_map.add_argument(
        "--secondary-judge",
        default="critic_primary",
        help="Secondary mapper for kappa only (default: critic_primary = DeepSeek-V4-Flash)",
    )
    p_map.add_argument("--batch-size", type=int, default=6)
    p_map.add_argument("--workers", type=int, default=4)
    p_map.add_argument("--fresh", action="store_true")
    p_map.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail loudly instead of silently substituting fallback models "
        "(recommended for measurement runs)",
    )
    p_map.set_defaults(func=cmd_map)

    p_ba = sub.add_parser("build-audit", help="Build blinded human audit pack from a run dir")
    p_ba.add_argument("--run-dir", required=True)
    p_ba.add_argument("--out-dir", default="results/audit")
    p_ba.set_defaults(func=cmd_build_audit)

    p_ana = sub.add_parser("analyze", help="Aggregate sprint runs + blind audit into metrics.json")
    p_ana.add_argument("--run-dir", required=True)
    p_ana.add_argument("--out", default="results/summary/metrics.json")
    p_ana.add_argument("--audit-sheet", default="")
    p_ana.add_argument("--unblinding-key", default="")
    p_ana.add_argument("--retest-sheet", default="")
    p_ana.add_argument("--n-boot", type=int, default=1000)
    p_ana.add_argument(
        "--primary-mapper-slot",
        choices=("primary", "secondary"),
        default="primary",
        help="Use 'secondary' on frozen sprint_main mappings to score with GLM-5.3-Flash primary",
    )
    p_ana.set_defaults(func=cmd_analyze)

    p_as = sub.add_parser(
        "prep-autoscientist",
        help="Build pre-2025 zero-overlap SFT JSONL for AutoScientist (no training launch)",
    )
    p_as.add_argument("--out", default="results/autoscientist_prep/pre2025_train.jsonl")
    p_as.add_argument("--ngram-size", type=int, default=8)
    p_as.set_defaults(func=cmd_prep_autoscientist)

    p_la = sub.add_parser(
        "launch-autoscientist",
        help="Upload pre-2025 JSONL & launch AutoScientist M3 run (Dec 4-6 sprint window only)",
    )
    p_la.add_argument("--confirm-sprint-window", action="store_true")
    p_la.add_argument("--dry-run", action="store_true")
    p_la.add_argument("--corpus", default="results/autoscientist_prep/pre2025_train.jsonl")
    p_la.add_argument("--dataset-name", default="sl5-ec-falsify-pre2025-sft")
    p_la.add_argument("--base-model", default="google/gemma-4-31B-it")
    p_la.add_argument("--aug-domain-rows", type=int, default=8000)
    p_la.add_argument("--aug-general-rows", type=int, default=2000)
    p_la.add_argument("--idempotency-key", default="sl5-ec-falsify-m3-gemma4-31b-v1")
    p_la.set_defaults(func=cmd_launch_autoscientist)

    p_sm3 = sub.add_parser(
        "status-m3",
        help="Inspect AutoScientist M3 run status, win rate, hyperparams, and stack IDs",
    )
    p_sm3.add_argument("--experiment-id", default="")
    p_sm3.add_argument("--download", action="store_true")
    p_sm3.set_defaults(func=cmd_status_m3)

    p_aud = sub.add_parser("audit", help="Run blind human coding CLI or create 24h re-test pack")
    p_aud.add_argument("--sheet", required=True)
    p_aud.add_argument("--build-retest", action="store_true")
    p_aud.add_argument("--retest-n", type=int, default=50)
    p_aud.add_argument(
        "--fast",
        action="store_true",
        help="Single-keystroke coding (skip optional Oracle ID and notes prompts)",
    )
    p_aud.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing labels in the sheet and restart cleanly from item 1",
    )
    p_aud.add_argument(
        "--target-n",
        type=int,
        default=0,
        help="Optional early-stopping count (0 = code until quit or end of sheet)",
    )
    p_aud.set_defaults(func=cmd_audit)

    p_ren = sub.add_parser("render-outputs", help="Render publication Figures 1-3 & Tables 1-2")
    p_ren.add_argument("--metrics", required=True)
    p_ren.add_argument("--out-dir", default="results/paper")
    p_ren.set_defaults(func=cmd_render_outputs)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
