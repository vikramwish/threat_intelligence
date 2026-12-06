"""Registered analyses for the follow-up pilot. Reads only results/runs/followup_pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from sl5_ec_falsify.estimators import chao2
from sl5_ec_falsify.oracles import _parse_rand_sl3_js
from sl5_ec_falsify.rev.data import RUNS, dev_instances, score_cell
from sl5_ec_falsify.rev.stats import cluster_mean_ci, signflip_p

RUN_DIR = RUNS / "followup_pilot"


def load_jsons(pattern: str) -> list[tuple[str, dict[str, Any]]]:
    return [
        (p.stem, json.loads(p.read_text(encoding="utf-8"))) for p in sorted(RUN_DIR.glob(pattern))
    ]


def truth_residuals(pair: dict[str, Any], condition: str) -> set[str]:
    data = _parse_rand_sl3_js()
    ctrls = {c["control_id"]: c for c in data["controls"]}
    key = "synthetic_control_ids" if condition == "original" else "mutant_synthetic_control_ids"
    applicable = set()
    for cid in pair[key].values():
        applicable.update(ctrls[cid].get("applicable_threats", []))
    all_vectors = set(pair.get("target_vector_names", {}))
    # The complete oracle is the 31-vector catalogue, not only target vectors.
    all_vectors.update(v for c in data["controls"] for v in c.get("applicable_threats", []))
    all_vectors.update(v["id"] for v in data["threats_info"]["threats"])
    return all_vectors - applicable


def _residual_marked(threat: dict[str, Any]) -> bool:
    ids = threat.get("mitigating_control_ids", [])
    if ids in (None, [], (), ""):
        return True
    if isinstance(ids, str):
        return ids.strip().lower() in {"none", "[]", "null"}
    return any(str(x).strip().lower() in {"none", "null"} for x in ids)


def analyse_emut() -> dict[str, Any]:  # noqa: C901
    pairs = {p["instance_id"]: p for p in json.loads((RUN_DIR / "mutation_pairs.json").read_text())}
    critics = json.loads((RUN_DIR / "critic_verdicts.json").read_text())
    mappings = json.loads((RUN_DIR / "mappings.json").read_text())
    deltas = {}
    verification_deltas = {}
    details = []
    residual_marks = []
    excluded = []
    for inst_id, pair in sorted(pairs.items()):
        bundle_model_deltas = []
        bundle_verification = []
        for model in ("M1", "M2"):
            per_cond = {}
            ver_cond = {}
            for cond in ("original", "mutant"):
                stem = f"emut_{inst_id}_{model}_{cond}_open"
                path = RUN_DIR / f"{stem}.json"
                if not path.exists() or stem not in critics:
                    continue
                cell = json.loads(path.read_text(encoding="utf-8"))
                first10 = cell["rounds"][:10]
                invalid = sum(not r.get("valid_json") for r in first10)
                if len(first10) < 10 or invalid > 2:
                    excluded.append([stem, invalid])
                    continue
                rates = {v: [] for v in pair["target_vectors"]}
                truth = truth_residuals(pair, cond)
                for rnd in first10:
                    found = {v: False for v in pair["target_vectors"]}
                    for threat in rnd.get("threats", []):
                        tid = str(threat.get("id"))
                        accepted = bool((critics[stem].get(tid) or {}).get("accepted"))
                        oid = (mappings[stem].get(tid) or {}).get("primary")
                        if not accepted or not oid:
                            continue
                        if _residual_marked(threat):
                            residual_marks.append((oid, oid in truth))
                        if oid in found and _residual_marked(threat):
                            found[oid] = True
                    for v, val in found.items():
                        rates[v].append(float(val))
                per_cond[cond] = float(np.mean([np.mean(x) for x in rates.values() if x]))
                # Verification is scored missing/invalid as absent for the same target vectors.
                vstem = f"emut_{inst_id}_{model}_{cond}_verify"
                vpath = RUN_DIR / f"{vstem}.json"
                if vpath.exists():
                    payload = json.loads(vpath.read_text(encoding="utf-8"))
                    rows = (
                        (payload.get("parsed") or {}).get("assessments", [])
                        if payload.get("valid_json")
                        else []
                    )
                    by_id = {str(r.get("vector_id")): r for r in rows if isinstance(r, dict)}
                    vals = []
                    for v in pair["target_vectors"]:
                        row = by_id.get(v)
                        vals.append(float(bool(row and row.get("addressed") is False)))
                    ver_cond[cond] = float(np.mean(vals)) if vals else float("nan")
            if "original" in per_cond and "mutant" in per_cond:
                bundle_model_deltas.append(per_cond["mutant"] - per_cond["original"])
            if "original" in ver_cond and "mutant" in ver_cond:
                bundle_verification.append(ver_cond["mutant"] - ver_cond["original"])
        if bundle_model_deltas:
            deltas[inst_id] = float(np.mean(bundle_model_deltas))
        if bundle_verification:
            verification_deltas[inst_id] = float(np.mean(bundle_verification))
        details.append(
            {
                "instance_id": inst_id,
                "target_vectors": pair["target_vectors"],
                "open_delta": deltas.get(inst_id),
                "verification_delta": verification_deltas.get(inst_id),
            }
        )
    vals = list(deltas.values())
    ci = (
        cluster_mean_ci(vals)
        if vals
        else {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    )
    vvals = list(verification_deltas.values())
    vci = (
        cluster_mean_ci(vvals)
        if vvals
        else {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    )
    correct = sum(1 for _, ok in residual_marks if ok)
    return {
        "n_bundles": len(deltas),
        "excluded_cells": excluded,
        "open_delta": {**ci, "p": signflip_p(vals, "two-sided") if vals else 1.0},
        "verification_delta": {**vci, "p": signflip_p(vvals, "two-sided") if vvals else 1.0},
        "residual_mark_precision": correct / len(residual_marks)
        if residual_marks
        else float("nan"),
        "n_residual_marks": len(residual_marks),
        "details": details,
    }


def analyse_eacc() -> dict[str, Any]:
    insts = dev_instances()
    critics = (
        json.loads((RUN_DIR / "critic_verdicts.json").read_text())
        if (RUN_DIR / "critic_verdicts.json").exists()
        else {}
    )
    mappings = (
        json.loads((RUN_DIR / "mappings.json").read_text())
        if (RUN_DIR / "mappings.json").exists()
        else {}
    )
    rows = []
    for stem, cell in load_jsons("eacc_*_repeat100.json"):
        if stem not in critics or len(cell.get("rounds", [])) < 100:
            continue
        inst = insts[cell["instance_id"]]
        tmap = {tid: row.get("primary") for tid, row in mappings[stem].items()}
        sc = score_cell(stem, cell, inst, tmap, critics[stem])
        first10 = sc.inc[:10]
        all100 = sc.inc[:100]
        invisible = np.where(first10.sum(axis=0) == 0)[0]
        rescued = [int(j) for j in invisible if all100[10:, j].sum() > 0]
        c2 = chao2(first10)
        rows.append(
            {
                "stem": stem,
                "instance_id": cell["instance_id"],
                "model": sc.model,
                "q1": int((first10.sum(axis=0) == 1).sum()),
                "s_obs10": int((first10.sum(axis=0) > 0).sum()),
                "s_obs100": int((all100.sum(axis=0) > 0).sum()),
                "chao2_ucl10": c2.ci_high,
                "invisible10": len(invisible),
                "rescued_by100": len(rescued),
                "rescue_share": len(rescued) / len(invisible) if len(invisible) else float("nan"),
                "s100_exceeds_ucl10": bool((all100.sum(axis=0) > 0).sum() > c2.ci_high),
                "curve": [
                    float((all100[:t].sum(axis=0) > 0).sum() / sc.s_true)
                    for t in (10, 20, 30, 50, 100)
                ],
            }
        )
    return {
        "n_cells": len(rows),
        "mean_rescue_share": float(np.mean([r["rescue_share"] for r in rows]))
        if rows
        else float("nan"),
        "n_s100_exceeds_ucl10": sum(r["s100_exceeds_ucl10"] for r in rows),
        "n_low_singleton": sum(r["q1"] <= 2 for r in rows),
        "n_low_singleton_exceeds": sum(r["q1"] <= 2 and r["s100_exceeds_ucl10"] for r in rows),
        "curve_times": [10, 20, 30, 50, 100],
        "mean_curve": [float(np.mean([r["curve"][i] for r in rows])) for i in range(5)]
        if rows
        else [],
        "cells": rows,
    }


def _auc(labels: list[int], scores: list[float]) -> float:
    pos = [(s, i) for i, (y, s) in enumerate(zip(labels, scores, strict=True)) if y == 1]
    neg = [(s, i) for i, (y, s) in enumerate(zip(labels, scores, strict=True)) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((ps > ns) + 0.5 * (ps == ns) for ps, _ in pos for ns, _ in neg)
    return float(wins / (len(pos) * len(neg)))


def analyse_eind() -> dict[str, Any]:
    rows = []
    for stem, payload in load_jsons("eind_*.json"):
        parsed = payload.get("parsed") or {}
        try:
            score = float(parsed.get("probability_a_is_mutant"))
        except (TypeError, ValueError):
            continue
        rows.append({"stem": stem, "label": int(bool(payload.get("a_is_mutant"))), "score": score})
    return {
        "n": len(rows),
        "auc": _auc([r["label"] for r in rows], [r["score"] for r in rows]),
        "mean_score_when_a_mutant": float(np.mean([r["score"] for r in rows if r["label"]]))
        if rows
        else float("nan"),
        "mean_score_when_a_original": float(np.mean([r["score"] for r in rows if not r["label"]]))
        if rows
        else float("nan"),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RUN_DIR / "followup_results.json"))
    args = ap.parse_args()
    out = {
        "E-MUT": analyse_emut()
        if (RUN_DIR / "mutation_pairs.json").exists()
        else {"status": "not run"},
        "E-ACC": analyse_eacc(),
        "E-IND": analyse_eind(),
        "E-MON": {"status": "not run"},
    }
    target = Path(args.out)
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                k: {kk: vv for kk, vv in v.items() if kk not in {"cells", "details", "rows"}}
                for k, v in out.items()
            },
            indent=1,
        )
    )
    print("wrote", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
