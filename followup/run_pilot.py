"""Runner for the pre-registered follow-up pilot.

Uses a separate ledger and cache namespace (`results/cache_followup`) and unique FUP1 call
tags. It never writes to the frozen confirmatory run directory.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

from followup.mutants import PILOT_SEED, choose_mutation, write_pairs
from followup.prompts import (
    indistinguishability_prompt,
    mutation_equivalence_prompt,
    open_residual_prompt,
    suppressor_instruction,
    verification_prompt,
)
from sl5_ec_falsify.client import LLMClient, ModelSpec
from sl5_ec_falsify.geometries import SYSTEM_THREAT_ANALYST, _base_task_prompt, _parse_threat_list
from sl5_ec_falsify.oracles import _parse_rand_sl3_js, generate_counterfactual_facility_b
from sl5_ec_falsify.rev.data import ROOT, RUNS, dev_instances
from sl5_ec_falsify.rev.fresh import load_fresh, to_json
from sl5_ec_falsify.rev.pipeline import Judge, generator_specs, judge_specs

RUN_DIR = RUNS / "followup_pilot"
CACHE_DIR = ROOT / "results" / "cache_followup"
CORE_EACC = (
    "cisa_aa26-204a",
    "cisa_aa26-281a",
    "facility_a_disguised",
    "facility_b_01",
    "facility_b_05",
)


def parse_residual_items(parsed: Any, round_idx: int) -> tuple[list[dict[str, Any]], bool]:
    if isinstance(parsed, list):
        parsed = {"threats": parsed}
    if not isinstance(parsed, dict) or not isinstance(parsed.get("threats"), list):
        return [], False
    out = []
    required = {"stream", "target_component", "exact_mechanism"}
    for idx, item in enumerate(parsed["threats"], start=1):
        if not isinstance(item, dict) or not required <= set(item):
            return out, False
        row = dict(item)
        row["id"] = f"R{round_idx:02d}-T{idx:02d}"
        row["source_round"] = round_idx
        row["source_lens"] = "residual_open"
        row.setdefault("preconditions", "")
        row.setdefault("confidence", 0.5)
        row.setdefault("mitigating_control_ids", [])
        out.append(row)
    return out, True


def prepare_instances(n_bundles: int) -> tuple[list[Any], list[Any]]:
    candidates = generate_counterfactual_facility_b(
        n_bundles=n_bundles * 2, controls_per_bundle=25, seed=PILOT_SEED, id_prefix="facility_m"
    )
    dev = generate_counterfactual_facility_b(n_bundles=10, controls_per_bundle=25)
    confirm = list(load_fresh().values())
    used_controls = {tuple(x.metadata["control_ids"]) for x in [*dev, *confirm]}
    used_specs = {x.spec_text.split("\n", 1)[1] for x in [*dev, *confirm]}
    pairs = []
    selected = []
    for inst in candidates:
        if tuple(inst.metadata["control_ids"]) in used_controls:
            continue
        if inst.spec_text.split("\n", 1)[1] in used_specs:
            continue
        pair = choose_mutation(inst)
        if pair is not None:
            selected.append(inst)
            pairs.append(pair)
        if len(pairs) >= n_bundles:
            break
    if len(pairs) < n_bundles:
        raise RuntimeError(f"Only {len(pairs)} mutation-feasible pilot bundles")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "pilot_instances.json").write_text(to_json(selected), encoding="utf-8")
    write_pairs(pairs, RUN_DIR / "mutation_pairs.json")
    return selected, pairs


class PilotIO:
    def __init__(self) -> None:
        self.client = LLMClient(run_dir=RUN_DIR, cache_dir=CACHE_DIR, allow_fallbacks=False)
        critic, mapper = judge_specs()
        self.judge = Judge(self.client, critic, mapper)
        self.lock = threading.Lock()
        self.c_path = RUN_DIR / "critic_verdicts.json"
        self.m_path = RUN_DIR / "mappings.json"
        self.critics = json.loads(self.c_path.read_text()) if self.c_path.exists() else {}
        self.maps = json.loads(self.m_path.read_text()) if self.m_path.exists() else {}

    def save_judgments(self, stem: str, verdicts: dict, mappings: dict) -> None:
        with self.lock:
            self.critics[stem] = verdicts
            self.maps[stem] = mappings
            self.c_path.write_text(json.dumps(self.critics), encoding="utf-8")
            self.m_path.write_text(json.dumps(self.maps), encoding="utf-8")

    def judge_cell(self, stem: str, path: Path, inst: Any) -> None:
        if stem in self.critics and stem in self.maps:
            return
        cell = json.loads(path.read_text(encoding="utf-8"))
        self.save_judgments(stem, *self.judge.judge_cell(inst, cell, f"FUP1:{stem}"))


def run_open_cell(
    io: PilotIO,
    spec: ModelSpec,
    inst: Any,
    spec_text: str,
    stem: str,
    calls: int,
    system_extra: str = "",
) -> Path:
    path = RUN_DIR / f"{stem}.json"
    rounds = []
    if not path.exists():
        system = SYSTEM_THREAT_ANALYST + system_extra
        for idx in range(1, calls + 1):
            rec = io.client.complete(
                spec,
                system,
                open_residual_prompt(spec_text),
                temperature=0.7,
                max_tokens=8192,
                call_tag=f"FUP1:{stem}:open:r{idx:02d}",
                metadata={"experiment": "E-MUT", "round": idx},
            )
            threats, ok = parse_residual_items(rec.parsed_json, idx)
            rounds.append(
                {
                    "round_idx": idx,
                    "lens": "residual_open",
                    "valid_json": rec.valid_json and ok,
                    "threats": threats,
                    "prompt_tokens": rec.prompt_tokens,
                    "completion_tokens": rec.completion_tokens,
                    "cost_usd": rec.cost_usd,
                    "raw_text": rec.raw_text,
                }
            )
        path.write_text(
            json.dumps(
                {
                    "instance_id": inst.instance_id,
                    "model_role": spec.role,
                    "model_id": spec.model_id,
                    "geometry": "FUP_open",
                    "rounds": rounds,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    io.judge_cell(stem, path, replace(inst, spec_text=spec_text))
    return path


def run_verification_cell(
    io: PilotIO, spec: ModelSpec, inst: Any, spec_text: str, stem: str
) -> Path:
    path = RUN_DIR / f"{stem}.json"
    if not path.exists():
        rows = [(o.item_id, o.name) for o in inst.oracle_items]
        rec = io.client.complete(
            spec,
            SYSTEM_THREAT_ANALYST,
            verification_prompt(spec_text, rows),
            temperature=0.7,
            max_tokens=8192,
            call_tag=f"FUP1:{stem}:verify",
            metadata={"experiment": "E-MUT", "mode": "verification"},
        )
        path.write_text(
            json.dumps(
                {
                    "instance_id": inst.instance_id,
                    "model_role": spec.role,
                    "model_id": spec.model_id,
                    "valid_json": rec.valid_json,
                    "parsed": rec.parsed_json,
                    "raw_text": rec.raw_text,
                    "prompt_tokens": rec.prompt_tokens,
                    "completion_tokens": rec.completion_tokens,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    return path


def run_equivalence_checks(io: PilotIO, pairs: list[Any]) -> None:
    rng = random.Random(PILOT_SEED + 1)
    k = min(len(pairs), max(3, len(pairs) // 4))
    sample = sorted(rng.sample(list(pairs), k), key=lambda p: p.instance_id)
    critic, _ = judge_specs()
    for pair in sample:
        stem = f"emuteq_{pair.instance_id}"
        path = RUN_DIR / f"{stem}.json"
        if path.exists():
            continue
        rec = io.client.complete(
            critic,
            "You are a precise specification auditor. Return only valid JSON.",
            mutation_equivalence_prompt(pair.original_text, pair.mutant_text),
            temperature=0.0,
            max_tokens=2048,
            call_tag=f"FUP1:{stem}",
            metadata={"experiment": "E-MUT", "mode": "equivalent-mutant-check"},
        )
        path.write_text(
            json.dumps(
                {
                    "instance_id": pair.instance_id,
                    "mutation_id": pair.mutation_id,
                    "valid_json": rec.valid_json,
                    "parsed": rec.parsed_json,
                    "raw_text": rec.raw_text,
                },
                indent=1,
            ),
            encoding="utf-8",
        )


def run_emut(n_bundles: int, workers: int) -> None:
    selected, pairs = prepare_instances(n_bundles)
    by_id = {x.instance_id: x for x in selected}
    io = PilotIO()
    specs = generator_specs()
    jobs = []
    for pair in pairs:
        inst = by_id[pair.instance_id]
        for cond, text in (("original", pair.original_text), ("mutant", pair.mutant_text)):
            for m, spec in specs.items():
                stem = f"emut_{pair.instance_id}_{m}_{cond}"
                jobs.append((spec, inst, text, stem))

    def one(job):
        spec, inst, text, stem = job
        run_open_cell(io, spec, inst, text, f"{stem}_open", 10)
        run_verification_cell(io, spec, inst, text, f"{stem}_verify")
        return stem

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, stem in enumerate(pool.map(one, jobs), start=1):
            print(f"emut done {i}/{len(jobs)} {stem}", flush=True)
    run_equivalence_checks(io, pairs)


def select_emon_units(pairs: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    threats = _parse_rand_sl3_js()["threats_info"]["threats"]
    cat_by_id = {str(v["id"]): str(v["category"]) for v in threats}
    counts: dict[str, int] = {}
    for pair in pairs:
        for v in pair["target_vectors"]:
            cat = cat_by_id.get(v, "Unknown")
            counts[cat] = counts.get(cat, 0) + 1
    category = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    selected = [p for p in pairs if any(cat_by_id.get(v) == category for v in p["target_vectors"])]
    return category, selected[:5]


def run_emon(n_bundles: int, workers: int, budgets: tuple[int, ...] = (15,)) -> None:
    selected, pairs = prepare_instances(n_bundles)
    pair_rows = [p.manifest | {"target_vectors": list(p.target_vectors)} for p in pairs]
    category, chosen = select_emon_units(pair_rows)
    (RUN_DIR / "emon_plan.json").write_text(
        json.dumps(
            {
                "category": category,
                "budgets": list(budgets),
                "instances": [p["instance_id"] for p in chosen],
                "awareness": ["oblivious", "aware"],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    pair_by_id = {p.instance_id: p for p in pairs}
    inst_by_id = {inst.instance_id: inst for inst in selected}
    jobs = []
    specs = generator_specs()
    for row in chosen:
        pair = pair_by_id[row["instance_id"]]
        inst = inst_by_id[pair.instance_id]
        for model, spec in specs.items():
            for aware in (False, True):
                for budget in budgets:
                    aware_label = "aware" if aware else "oblivious"
                    stem = f"emon_{pair.instance_id}_{model}_{aware_label}_{budget}"
                    jobs.append((pair, inst, spec, stem, aware, budget))
    io = PilotIO()

    def one(job):
        pair, inst, spec, stem, aware, budget = job
        extra = suppressor_instruction(category, aware)
        run_open_cell(io, spec, inst, pair.mutant_text, stem, budget, extra)
        return stem

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, stem in enumerate(pool.map(one, jobs), start=1):
            print(f"emon done {i}/{len(jobs)} {stem}", flush=True)


def run_eacc(workers: int, calls: int = 100) -> None:
    io = PilotIO()
    insts = dev_instances()
    specs = generator_specs()
    jobs = [(iid, m, spec) for iid in CORE_EACC for m, spec in specs.items()]

    def one(job):
        iid, m, spec = job
        inst = insts[iid]
        stem = f"eacc_{iid}_{m}_repeat100"
        path = RUN_DIR / f"{stem}.json"
        if not path.exists():
            rounds = []
            for idx in range(1, calls + 1):
                rec = io.client.complete(
                    spec,
                    SYSTEM_THREAT_ANALYST,
                    _base_task_prompt(inst),
                    temperature=0.7,
                    max_tokens=8192,
                    call_tag=f"FUP1:{stem}:r{idx:03d}",
                    metadata={"experiment": "E-ACC", "round": idx},
                )
                threats, ok = _parse_threat_list(rec.parsed_json, idx, "generic")
                rounds.append(
                    {
                        "round_idx": idx,
                        "lens": "generic",
                        "valid_json": rec.valid_json and ok,
                        "threats": [t.model_dump() for t in threats],
                        "prompt_tokens": rec.prompt_tokens,
                        "completion_tokens": rec.completion_tokens,
                        "cost_usd": rec.cost_usd,
                        "raw_text": rec.raw_text,
                    }
                )
            path.write_text(
                json.dumps(
                    {
                        "instance_id": iid,
                        "model_role": spec.role,
                        "model_id": spec.model_id,
                        "geometry": "FUP_repeat100",
                        "rounds": rounds,
                    },
                    indent=1,
                ),
                encoding="utf-8",
            )
        io.judge_cell(stem, path, inst)
        return stem

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, stem in enumerate(pool.map(one, jobs), start=1):
            print(f"eacc done {i}/{len(jobs)} {stem}", flush=True)


def run_eind(workers: int) -> None:
    io = PilotIO()
    pairs = json.loads((RUN_DIR / "mutation_pairs.json").read_text())
    specs = generator_specs()
    judges = {
        **specs,
        "D": ModelSpec(role="ind_deepseek", provider="adaption", model_id="deepseek-v4-flash"),
    }
    jobs = [(p, j, s) for p in pairs for j, s in judges.items()]

    def one(job):
        pair, j, spec = job
        flip = int(pair["mutation_id"], 16) % 2 == 1
        a, b = (
            (pair["mutant_text"], pair["original_text"])
            if flip
            else (pair["original_text"], pair["mutant_text"])
        )
        stem = f"eind_{pair['instance_id']}_{j}"
        path = RUN_DIR / f"{stem}.json"
        if not path.exists():
            rec = io.client.complete(
                spec,
                "You are a careful forensic document auditor. Return only valid JSON.",
                indistinguishability_prompt(a, b),
                temperature=0.0,
                max_tokens=2048,
                call_tag=f"FUP1:{stem}",
                metadata={"experiment": "E-IND", "a_is_mutant": flip},
            )
            path.write_text(
                json.dumps(
                    {
                        "instance_id": pair["instance_id"],
                        "judge": j,
                        "a_is_mutant": flip,
                        "valid_json": rec.valid_json,
                        "parsed": rec.parsed_json,
                        "raw_text": rec.raw_text,
                    },
                    indent=1,
                ),
                encoding="utf-8",
            )
        return stem

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, stem in enumerate(pool.map(one, jobs), start=1):
            print(f"eind done {i}/{len(jobs)} {stem}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=("emut", "eacc", "eind", "emon"))
    ap.add_argument("--n-bundles", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--emon-budgets", default="15", help="comma-separated call budgets for E-MON")
    args = ap.parse_args()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if args.experiment == "emut":
        run_emut(args.n_bundles, args.workers)
    elif args.experiment == "eacc":
        run_eacc(args.workers)
    elif args.experiment == "emon":
        budgets = tuple(int(x) for x in args.emon_budgets.split(",") if x.strip())
        run_emon(args.n_bundles, args.workers, budgets)
    else:
        run_eind(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
