"""Confirmatory run (Phase 5). Runs once, exactly as pre-registered.

Refuses to start unless the tag `confirmatory-freeze` exists and the frozen paths (code,
configs, fresh instances, pre-registration, analysis script) are byte-identical to the tag.
Generations and judge outputs go to `results/runs/confirm_main/`. The run can be resumed
after an interruption (cached calls are reused); once `COMPLETED` exists it refuses to run.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import subprocess
import threading
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sl5_ec_falsify.client import LLMClient
from sl5_ec_falsify.geometries import (
    SYSTEM_THREAT_ANALYST,
    GeometryRunResult,
    RoundOutput,
    _base_task_prompt,
    _parse_threat_list,
    run_g2_ec_probe,
    run_g3_orthogonal_lenses,
)
from sl5_ec_falsify.rev.adaptive import run_adaptive_session
from sl5_ec_falsify.rev.data import ROOT, RUNS
from sl5_ec_falsify.rev.fresh import FRESH_PATH, load_fresh, passive_subset
from sl5_ec_falsify.rev.pipeline import Judge, generator_specs, judge_specs, run_lenses_neutral

RUN_DIR = RUNS / "confirm_main"
FREEZE_TAG = "confirmatory-freeze"
FROZEN_PATHS = ("src", "scripts", "configs", "data/fresh", "docs/preregistration")
FILE_MODEL = {"M1": "M1_frontier", "M2": "M2_open_base"}
REPEAT_MIN, REPEAT_CAP, REPEAT_LONG = 10, 30, 30


def check_freeze() -> str:
    tag = subprocess.run(
        ["git", "rev-parse", f"{FREEZE_TAG}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if tag.returncode != 0:
        raise SystemExit(f"Tag {FREEZE_TAG} does not exist; the confirmatory run cannot start.")
    diff = subprocess.run(
        ["git", "diff", "--quiet", FREEZE_TAG, "--", *FROZEN_PATHS], cwd=ROOT, check=False
    )
    if diff.returncode != 0:
        raise SystemExit("Frozen paths differ from the freeze tag; refusing to run.")
    return tag.stdout.strip()


def dump_cell(res: Any) -> str:
    return json.dumps(asdict(res), indent=2, default=lambda o: o.model_dump())


def cell_tokens(path: Path) -> int:
    cell = json.loads(path.read_text(encoding="utf-8"))
    return sum(int(r.get("completion_tokens", 0) or 0) for r in cell["rounds"])


def run_repeat_stream(
    client: LLMClient, spec: Any, inst: Any, target_tokens: int, fixed_calls: int | None
) -> GeometryRunResult:
    """Repeat calls until at least ten calls and `target_tokens` completion tokens (cap 30),
    or exactly `fixed_calls` calls for the budget-matched passive subset."""
    rounds: list[RoundOutput] = []
    total = 0
    idx = 0
    while True:
        idx += 1
        rec = client.complete(
            spec,
            SYSTEM_THREAT_ANALYST,
            _base_task_prompt(inst),
            temperature=0.7,
            max_tokens=8192,
            call_tag=f"{inst.instance_id}:G1:run{idx:02d}",
            metadata={"instance": inst.instance_id, "geometry": "G1", "round": idx},
        )
        threats, ok = _parse_threat_list(rec.parsed_json, idx, "generic")
        rounds.append(
            RoundOutput(
                round_idx=idx,
                lens="generic",
                valid_json=rec.valid_json and ok,
                threats=threats,
                prompt_tokens=rec.prompt_tokens,
                completion_tokens=rec.completion_tokens,
                cost_usd=rec.cost_usd,
                raw_text=rec.raw_text,
            )
        )
        total += rec.completion_tokens
        if fixed_calls is not None:
            if idx >= fixed_calls:
                break
        elif idx >= REPEAT_CAP or (idx >= REPEAT_MIN and total >= target_tokens):
            break
    return GeometryRunResult(
        instance_id=inst.instance_id,
        model_role=spec.role,
        model_id=spec.model_id,
        geometry="G1",
        rounds=rounds,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument(
        "--adaptive",
        choices=("yes", "no"),
        required=True,
        help="whether the FW2 arm was adopted in the pre-registration",
    )
    args = ap.parse_args()
    commit = check_freeze()
    if (RUN_DIR / "COMPLETED").exists():
        raise SystemExit("The confirmatory run is complete; it cannot be run again.")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    instances = load_fresh()
    (RUN_DIR / "RUN_INFO.json").write_text(
        json.dumps(
            {
                "freeze_commit": commit,
                "started_utc": datetime.now(UTC).isoformat(),
                "instances_sha256": hashlib.sha256(FRESH_PATH.read_bytes()).hexdigest(),
                "n_instances": len(instances),
                "adaptive": args.adaptive,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    client = LLMClient(run_dir=RUN_DIR, allow_fallbacks=False)
    critic, mapper = judge_specs()
    judge = Judge(client, critic, mapper)
    specs = generator_specs()
    long_ids = set(passive_subset(list(instances)))
    m_path, c_path = RUN_DIR / "mappings.json", RUN_DIR / "critic_verdicts.json"
    mappings = json.loads(m_path.read_text("utf-8")) if m_path.exists() else {}
    critics = json.loads(c_path.read_text("utf-8")) if c_path.exists() else {}
    lock = threading.Lock()

    def save(stem: str, verdicts: dict, maps: dict) -> None:
        with lock:
            critics[stem], mappings[stem] = verdicts, maps
            c_path.write_text(json.dumps(critics), encoding="utf-8")
            m_path.write_text(json.dumps(mappings), encoding="utf-8")

    def judged(stem: str, path: Path, inst: Any) -> None:
        if stem in critics and stem in mappings:
            return
        cell = json.loads(path.read_text(encoding="utf-8"))
        save(stem, *judge.judge_cell(inst, cell, f"v3:confirm:{stem}"))

    def model_job(inst_id: str, m: str) -> str:
        inst, spec = instances[inst_id], specs[m]
        base = f"{inst_id}_{FILE_MODEL[m]}"
        arms = (
            ("G2", lambda: run_g2_ec_probe(client, spec, inst)),
            ("G3", lambda: run_g3_orthogonal_lenses(client, spec, inst)),
            ("Lenses_neutral", lambda: run_lenses_neutral(client, spec, inst, tag_prefix="CF")),
        )
        target = 0
        for geom, fn in arms:
            path = RUN_DIR / f"{base}_{geom}.json"
            if not path.exists():
                path.write_text(dump_cell(fn()), encoding="utf-8")
            target = max(target, cell_tokens(path))
            judged(path.stem, path, inst)
        path = RUN_DIR / f"{base}_G1.json"
        if not path.exists():
            res = run_repeat_stream(
                client, spec, inst, target, REPEAT_LONG if inst_id in long_ids else None
            )
            path.write_text(dump_cell(res), encoding="utf-8")
        judged(path.stem, path, inst)
        return base

    def adaptive_job(inst_id: str) -> str:
        inst = instances[inst_id]
        stem = f"{inst_id}_both_Adaptive"
        path = RUN_DIR / f"{stem}.json"
        if path.exists() and stem in mappings:
            return stem
        cell, verdicts = run_adaptive_session(client, judge, specs, inst, tag_prefix="CF")
        accepted = [
            t
            for r in cell["rounds"]
            for t in r["threats"]
            if verdicts.get(str(t["id"]), {}).get("accepted")
        ]
        mapped = judge.map_threats(inst, accepted, f"v3:confirm:{stem}")
        path.write_text(json.dumps(cell, indent=1), encoding="utf-8")
        save(
            stem,
            verdicts,
            {str(t["id"]): {"primary": o} for t, o in zip(accepted, mapped, strict=True)},
        )
        return stem

    def guarded(fn: Any, *a: Any) -> str:
        for attempt in range(8):
            try:
                return fn(*a)
            except Exception as exc:  # transient provider errors: wait, then resume from cache
                print(f"retry {attempt + 1} for {a}: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(60)
        raise RuntimeError(f"job failed after retries: {a}")

    jobs: list[tuple[Any, ...]] = [
        (model_job, i, m) for i in sorted(instances) for m in ("M1", "M2")
    ]
    if args.adaptive == "yes":
        jobs += [(adaptive_job, i) for i in sorted(instances)]
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(guarded, *job) for job in jobs]
        for n, fut in enumerate(cf.as_completed(futures), start=1):
            print(f"done {n}/{len(futures)}: {fut.result()}", flush=True)
    files = sorted(p for p in RUN_DIR.iterdir() if p.is_file() and p.name != "MANIFEST.sha256")
    (RUN_DIR / "MANIFEST.sha256").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files),
        encoding="utf-8",
    )
    (RUN_DIR / "COMPLETED").write_text(datetime.now(UTC).isoformat(), encoding="utf-8")
    print("confirmatory run complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
