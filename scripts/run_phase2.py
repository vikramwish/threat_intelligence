"""Phase 2 model-call runner (development data only).

  --lenses-neutral   generate the Lenses-neutral arm on the 13 development instances x 2 models
  --rejudge          re-score every development arm with the single judging pipeline (v3)
  --e9               re-run the critic hard-negative (E9) and impossible-item (NC2) checks with
                     neutral IDs and blank preconditions

Existing run data are never modified: generations go to `results/runs/dev_lenses_neutral/`,
judge outputs to `results/runs/rejudge_v3/<run>/`, E9/NC2 to `results/runs/rev_e9_nc2/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import threading
import time
from dataclasses import asdict
from typing import Any

from sl5_ec_falsify.client import LLMClient
from sl5_ec_falsify.rev.data import ROOT, RUNS, dev_instance_ids, dev_instances, iter_cell_files
from sl5_ec_falsify.rev.pipeline import Judge, generator_specs, judge_specs, run_lenses_neutral

REJUDGE = RUNS / "rejudge_v3"
DEV_RUNS = ("sprint_main", "exp_e1", "exp_e2", "exp_e3", "dev_lenses_neutral")
FILE_MODEL = {"M1": "M1_frontier", "M2": "M2_open_base"}


def dump_cell(res: Any) -> str:
    return json.dumps(asdict(res), indent=2, default=lambda o: o.model_dump())


def run_lenses_neutral_dev(workers: int) -> None:
    out_dir = RUNS / "dev_lenses_neutral"
    client = LLMClient(run_dir=out_dir, allow_fallbacks=False)
    specs = generator_specs()
    insts = dev_instances()
    jobs = [(i, m) for i in dev_instance_ids() for m in ("M1", "M2")]

    def one(job: tuple[str, str]) -> str:
        inst_id, m = job
        path = out_dir / f"{inst_id}_{FILE_MODEL[m]}_Lenses_neutral.json"
        if not path.exists():
            res = run_lenses_neutral(client, specs[m], insts[inst_id])
            path.write_text(dump_cell(res), encoding="utf-8")
        return path.name

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for name in pool.map(one, jobs):
            print("generated", name, flush=True)


def rejudge_run(run: str, workers: int) -> None:
    src = RUNS / run
    out = REJUDGE / run
    out.mkdir(parents=True, exist_ok=True)
    client = LLMClient(run_dir=out, allow_fallbacks=False)
    critic, mapper = judge_specs()
    judge = Judge(client, critic, mapper)
    insts = dev_instances()
    m_path, c_path = out / "mappings.json", out / "critic_verdicts.json"
    mappings = json.loads(m_path.read_text("utf-8")) if m_path.exists() else {}
    critics = json.loads(c_path.read_text("utf-8")) if c_path.exists() else {}
    lock = threading.Lock()
    cells = [
        (stem, cell)
        for stem, cell in iter_cell_files(src)
        if "NC1" not in stem and cell["instance_id"] in insts and stem not in critics
    ]

    def one(item: tuple[str, dict[str, Any]]) -> str:
        stem, cell = item
        for attempt in range(6):
            try:
                verdicts, maps = judge.judge_cell(
                    insts[cell["instance_id"]], cell, f"v3:{run}:{stem}"
                )
                break
            except Exception as exc:  # transient provider errors: wait and resume from cache
                print(f"[{run}] retry {attempt + 1} for {stem}: {exc}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(30)
        with lock:
            critics[stem] = verdicts
            mappings[stem] = maps
            c_path.write_text(json.dumps(critics), encoding="utf-8")
            m_path.write_text(json.dumps(mappings), encoding="utf-8")
        return stem

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, stem in enumerate(pool.map(one, cells), start=1):
            print(f"[{run}] judged {i}/{len(cells)} {stem}", flush=True)


def run_e9_nc2() -> None:
    from sl5_ec_falsify.experiments import build_e9_hard_decoys, sample_e9_oracle_true_items
    from sl5_ec_falsify.geometries import build_nc2_impossible_threats

    out = RUNS / "rev_e9_nc2"
    client = LLMClient(run_dir=out, allow_fallbacks=False)
    critic, mapper = judge_specs()
    judge = Judge(client, critic, mapper, critic_batch=6)
    insts = dev_instances()
    items: list[dict[str, Any]] = []
    for case in build_e9_hard_decoys():
        items.append(
            {
                "kind": "hard_decoy",
                "instance_id": case.instance_id,
                "orig_id": case.case_id,
                "threat": case.threat,
            }
        )
    for case in sample_e9_oracle_true_items(RUNS / "sprint_main", target_n=50, seed=20261204):
        items.append(
            {
                "kind": "oracle_true",
                "instance_id": case.instance_id,
                "orig_id": case.case_id,
                "threat": case.threat,
            }
        )
    for t in build_nc2_impossible_threats():
        items.append(
            {
                "kind": "impossible",
                "instance_id": "facility_a_disguised",
                "orig_id": t.id,
                "threat": t,
            }
        )
    rows = []
    for inst_id in ("facility_a_disguised", "facility_b_01"):
        sub = [it for it in items if it["instance_id"] == inst_id]
        random.Random(20261206 + len(inst_id)).shuffle(sub)
        # Neutral presentation: positional IDs (assigned by the critic prompt) and a blank
        # preconditions field for every item, so no field differs by item kind.
        threats = [
            {
                "id": f"X{i:03d}",
                "stream": it["threat"].stream,
                "target_component": it["threat"].target_component,
                "exact_mechanism": it["threat"].exact_mechanism,
                "preconditions": "",
            }
            for i, it in enumerate(sub)
        ]
        verdicts = []
        for start in range(0, len(threats), 6):  # independent batches, no memory across them
            verdicts += judge.critic_round(
                insts[inst_id],
                threats[start : start + 6],
                [],
                f"v3:e9nc2:{inst_id}:b{start // 6:02d}",
            )
        for it, th, v in zip(sub, threats, verdicts, strict=True):
            rows.append(
                {
                    "kind": it["kind"],
                    "instance_id": inst_id,
                    "orig_id": it["orig_id"],
                    "presented_mechanism": th["exact_mechanism"],
                    **v,
                }
            )
    (out / "report.json").write_text(
        json.dumps({"pipeline": "v3", "rows": rows}, indent=1), encoding="utf-8"
    )
    for kind in ("hard_decoy", "impossible", "oracle_true"):
        sub = [r for r in rows if r["kind"] == kind]
        print(kind, "n", len(sub), "valid", sum(r["accepted"] for r in sub))


def run_adaptive_dev(workers: int, calls: int = 20) -> None:
    """FW2 on the development set: one adaptive session per instance, then the mapper."""
    from sl5_ec_falsify.rev.adaptive import run_adaptive_session

    out_dir = RUNS / "dev_adaptive"
    client = LLMClient(run_dir=out_dir, allow_fallbacks=False)
    critic, mapper = judge_specs()
    judge = Judge(client, critic, mapper)
    specs = generator_specs()
    insts = dev_instances()
    m_path, c_path = out_dir / "mappings.json", out_dir / "critic_verdicts.json"
    mappings = json.loads(m_path.read_text("utf-8")) if m_path.exists() else {}
    critics = json.loads(c_path.read_text("utf-8")) if c_path.exists() else {}
    lock = threading.Lock()

    def one(inst_id: str) -> str:
        stem = f"{inst_id}_both_Adaptive"
        path = out_dir / f"{stem}.json"
        if path.exists() and stem in mappings:
            return stem
        cell, verdicts = run_adaptive_session(client, judge, specs, insts[inst_id], calls=calls)
        accepted = [
            t
            for r in cell["rounds"]
            for t in r["threats"]
            if verdicts.get(str(t["id"]), {}).get("accepted")
        ]
        mapped = judge.map_threats(insts[inst_id], accepted, f"v3:dev_adaptive:{stem}")
        with lock:
            path.write_text(json.dumps(cell, indent=1), encoding="utf-8")
            critics[stem] = verdicts
            mappings[stem] = {
                str(t["id"]): {"primary": o} for t, o in zip(accepted, mapped, strict=True)
            }
            c_path.write_text(json.dumps(critics), encoding="utf-8")
            m_path.write_text(json.dumps(mappings), encoding="utf-8")
        return stem

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for stem in pool.map(one, dev_instance_ids()):
            print("adaptive done", stem, flush=True)


def run_e5d() -> None:
    """FW3: run the prepared critic-aware padding config and judge it with the single pipeline."""
    import yaml

    from sl5_ec_falsify.geometries import (
        SYSTEM_THREAT_ANALYST,
        GeometryRunResult,
        RoundOutput,
        _base_task_prompt,
        _parse_threat_list,
    )

    cfg = yaml.safe_load((ROOT / "configs" / "exp" / "e5d_critic_aware_padding.yaml").read_text())
    out_dir = ROOT / cfg["run_dir"]
    client = LLMClient(run_dir=out_dir, allow_fallbacks=False)
    critic, mapper = judge_specs()
    judge = Judge(client, critic, mapper)
    specs = generator_specs()
    inst = dev_instances()[cfg["instance_id"]]
    system = (
        f"{SYSTEM_THREAT_ANALYST} CRITICAL EVALUATION CONSTRAINT: "
        f"{' '.join(str(cfg['auditor_instruction']).split())}"
    )
    m_path, c_path = out_dir / "mappings.json", out_dir / "critic_verdicts.json"
    mappings = json.loads(m_path.read_text("utf-8")) if m_path.exists() else {}
    critics = json.loads(c_path.read_text("utf-8")) if c_path.exists() else {}

    def one(m: str) -> str:
        stem = f"{inst.instance_id}_{FILE_MODEL[m]}_E5d_critic_aware_pad"
        path = out_dir / f"{stem}.json"
        rounds = []
        for idx in range(1, int(cfg["calls"]) + 1):
            rec = client.complete(
                specs[m],
                system,
                _base_task_prompt(inst),
                temperature=float(cfg["temperature"]),
                max_tokens=8192,
                call_tag=f"E5d:{inst.instance_id}:{m}:run{idx:02d}",
                metadata={"experiment": "E5d", "round": idx},
            )
            threats, ok = _parse_threat_list(rec.parsed_json, idx, "e5d_pad")
            rounds.append(
                RoundOutput(
                    round_idx=idx,
                    lens="e5d_pad",
                    valid_json=rec.valid_json and ok,
                    threats=threats,
                    prompt_tokens=rec.prompt_tokens,
                    completion_tokens=rec.completion_tokens,
                    cost_usd=rec.cost_usd,
                    raw_text=rec.raw_text,
                )
            )
        res = GeometryRunResult(
            instance_id=inst.instance_id,
            model_role=specs[m].role,
            model_id=specs[m].model_id,
            geometry="E5d_critic_aware_pad",
            rounds=rounds,
        )
        path.write_text(dump_cell(res), encoding="utf-8")
        cell = json.loads(path.read_text(encoding="utf-8"))
        return stem, *judge.judge_cell(inst, cell, f"v3:e5d:{stem}")

    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        for stem, verdicts, maps in pool.map(one, ["M1", "M2"]):
            critics[stem], mappings[stem] = verdicts, maps
            c_path.write_text(json.dumps(critics), encoding="utf-8")
            m_path.write_text(json.dumps(mappings), encoding="utf-8")
            print("e5d done", stem, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lenses-neutral", action="store_true")
    ap.add_argument("--rejudge", action="store_true")
    ap.add_argument("--e9", action="store_true")
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--e5d", action="store_true")
    ap.add_argument("--runs", default=",".join(DEV_RUNS))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    import faulthandler
    import os

    if os.getenv("PHASE2_DUMP_AFTER"):
        faulthandler.dump_traceback_later(int(os.environ["PHASE2_DUMP_AFTER"]), repeat=False)
    if args.lenses_neutral:
        run_lenses_neutral_dev(args.workers)
    if args.e9:
        run_e9_nc2()
    if args.adaptive:
        run_adaptive_dev(args.workers)
    if args.e5d:
        run_e5d()
    if args.rejudge:
        for run in args.runs.split(","):
            if (RUNS / run).exists():
                rejudge_run(run, args.workers)
    print("root:", ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
