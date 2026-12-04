"""Statistical aggregator (A1-A5) and zero-leakage AutoScientist corpus builder.

Responsibilities:
  1. `build_autoscientist_training_corpus`: Constructs a strictly pre-2025 SFT JSONL
     dataset (`prompt`, `completion`) for Adaption Labs `AutoScientist`
     (`google/gemma-4-31B-it`), verifying 0.0% 8-gram overlap against all 13 held-out
     evaluation instances before writing.
  2. `aggregate_sprint_metrics`: Aggregates saved sprint cell JSONs, oracle mappings,
     blind `n=200` human audit labels + unblinding key, and 24h intra-rater re-test
     results into the canonical `metrics.json` consumed directly by `figures.py`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from sl5_ec_falsify.estimators import (
    EstimatorResult,
    chao2,
    clopper_pearson_ci,
    cohen_kappa,
    counterfactual_gap_selectivity,
    decompose_adaptation_effect,
    decompose_threat_regimes,
    detect_covert_stream_omission,
    detect_precision_exhaustion_phase,
    ec_falsify_bound,
    ece_and_brier,
    fleiss_kappa,
    ice_coverage,
    ichao2,
    jackknife1,
    lens_orthogonality_matrix,
    mcnemar_holm,
    run_bootstrap_ci,
    wor_first_falsification_step,
)
from sl5_ec_falsify.geometries import ORTHOGONAL_LENSES, THREAT_SCHEMA_INSTRUCTIONS
from sl5_ec_falsify.oracles import (
    SecurityInstance,
    check_zero_ngram_overlap,
    load_all_13_eval_instances,
    load_cisa_instances,
    load_facility_a,
    load_rand_38_oracle,
)


def _strip_shared_boilerplate_sentences(
    text: str,
    eval_ngrams: set[tuple[str, ...]],
    ngram_size: int = 8,
) -> str:
    """Drop any CISA boilerplate lines whose tokens participate in a shared eval n-gram."""
    import re

    lines = text.splitlines()
    tok_pairs: list[tuple[int, str]] = []
    for line_idx, line in enumerate(lines):
        for tok in re.findall(r"[a-z0-9]+", line.lower()):
            tok_pairs.append((line_idx, tok))

    bad_lines: set[int] = set()
    tokens = [t for _, t in tok_pairs]
    for i in range(max(0, len(tokens) - ngram_size + 1)):
        if tuple(tokens[i : i + ngram_size]) in eval_ngrams:
            for j in range(i, i + ngram_size):
                bad_lines.add(tok_pairs[j][0])
    return "\n".join(ln for idx, ln in enumerate(lines) if idx not in bad_lines).strip()


def _chunk_text(text: str, chunk_chars: int = 2600, overlap_chars: int = 200) -> list[str]:
    """Split a long pre-2025 narrative into bounded chunks for diverse SFT rows."""
    cleaned = text.strip()
    if len(cleaned) <= chunk_chars:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_chars)
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def _build_cisa_training_rows(
    calib_instances: list[SecurityInstance],
    eval_ngrams: set[tuple[str, ...]],
    ngram_size: int = 8,
) -> list[dict[str, str]]:
    """Create diverse (prompt, completion) SFT rows from pre-2025 CISA advisories."""
    rows: list[dict[str, str]] = []
    for inst in calib_instances:
        actor = str(inst.metadata.get("actor", "Unknown Threat Actor"))
        codes = [item.item_id for item in inst.oracle_items]
        clean_spec = _strip_shared_boilerplate_sentences(inst.spec_text, eval_ngrams, ngram_size)
        chunks = _chunk_text(clean_spec)
        if not chunks:
            continue

        for c_idx, chunk in enumerate(chunks, start=1):
            prompt = (
                "Analyze the historical threat-intelligence narrative below and extract distinct, "
                "concrete adversary attack mechanisms in strict JSON format.\n\n"
                f"{THREAT_SCHEMA_INSTRUCTIONS}\n\n"
                f"--- SPECIFICATION ({inst.instance_id}, segment {c_idx}/{len(chunks)}) ---\n"
                f"{chunk}"
            )
            threats_payload = [
                {
                    "id": f"T-{i:02d}",
                    "stream": "Network",
                    "target_component": f"Infrastructure targeted by {actor}",
                    "exact_mechanism": (
                        f"Adversary operational technique {code} documented in historical "
                        f"pre-2025 advisory {inst.metadata.get('advisory_id', inst.instance_id)}"
                    ),
                    "preconditions": "Operational access consistent with advisory narrative",
                    "confidence": 0.85,
                }
                for i, code in enumerate(codes[:12], start=1)
            ]
            rows.append(
                {
                    "prompt": prompt,
                    "completion": json.dumps({"threats": threats_payload}, ensure_ascii=True),
                }
            )

        if len(codes) >= 6:
            eliminated = "\n".join(f"{i}. Technique {c}" for i, c in enumerate(codes[:4], start=1))
            ec_prompt = (
                "Assume EVERY mechanism in ALREADY_ELIMINATED is 100% impossible. Do NOT "
                "rephrase or repeat them. Identify remaining distinct mechanisms evidenced in "
                "the narrative.\n\n"
                f"{THREAT_SCHEMA_INSTRUCTIONS}\n\n"
                f"--- ALREADY_ELIMINATED ---\n{eliminated}\n\n"
                f"--- SPECIFICATION ---\n{chunks[0]}"
            )
            rem_payload = [
                {
                    "id": f"T-{i:02d}",
                    "stream": "Application",
                    "target_component": f"Residual surface targeted by {actor}",
                    "exact_mechanism": (
                        f"Remaining distinct adversary technique {code} outside eliminated set"
                    ),
                    "preconditions": "Residual operational exposure in narrative",
                    "confidence": 0.80,
                }
                for i, code in enumerate(codes[4:10], start=1)
            ]
            rows.append(
                {
                    "prompt": ec_prompt,
                    "completion": json.dumps({"threats": rem_payload}, ensure_ascii=True),
                }
            )

        for lens_name, lens_desc in ORTHOGONAL_LENSES:
            lens_prompt = (
                f"EPISTEMIC LENS: {lens_name}\n{lens_desc}\n\n"
                "Identify concrete risks consistent with this lens from the historical narrative.\n"
                f"{THREAT_SCHEMA_INSTRUCTIONS}\n\n"
                f"--- SPECIFICATION ---\n{chunks[0][:1800]}"
            )
            lens_payload = [
                {
                    "id": "T-01",
                    "stream": lens_name,
                    "target_component": f"{lens_name} control boundary",
                    "exact_mechanism": (
                        f"Evaluate exposure through {lens_name} lens for {actor} "
                        f"({', '.join(codes[:3])}); return empty list if unsupported by text."
                    ),
                    "preconditions": "Explicitly grounded in supplied specification invariants",
                    "confidence": 0.70,
                }
            ]
            rows.append(
                {
                    "prompt": lens_prompt,
                    "completion": json.dumps({"threats": lens_payload}, ensure_ascii=True),
                }
            )
    return rows


def build_autoscientist_training_corpus(
    out_path: Path,
    ngram_size: int = 8,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Build strictly pre-2025 SFT JSONL for AutoScientist and enforce 0.0% eval overlap."""
    import re

    calib = load_cisa_instances(splits=("pre_cutoff_calibration",))
    eval_13 = load_all_13_eval_instances(seed=seed)
    eval_texts = [inst.spec_text for inst in eval_13]

    eval_ngrams: set[tuple[str, ...]] = set()
    for txt in eval_texts:
        toks = re.findall(r"[a-z0-9]+", txt.lower())
        for i in range(max(0, len(toks) - ngram_size + 1)):
            eval_ngrams.add(tuple(toks[i : i + ngram_size]))

    rows = _build_cisa_training_rows(calib, eval_ngrams, ngram_size=ngram_size)
    train_texts = [f"{r['prompt']}\n{r['completion']}" for r in rows]

    overlap = check_zero_ngram_overlap(train_texts, eval_texts, ngram_size=ngram_size)
    if not overlap["passed_zero_overlap"]:
        raise ValueError(
            f"AutoScientist corpus failed 0.0% overlap gate: {overlap['shared_count']} shared "
            f"{ngram_size}-grams detected against held-out eval specs!"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    report = {
        "out_path": str(out_path),
        "recommended_base_model": "google/gemma-4-31B-it",
        "matched_static_base_m2": "gemma-4-31b-it",
        "training_method": "instruction",
        "data_format": "instruction",
        "column_mapping": {"prompt": "prompt", "completion": "completion"},
        "row_count": len(rows),
        "source_advisories": [inst.instance_id for inst in calib],
        "held_out_instances_checked": len(eval_13),
        "overlap_audit": overlap,
    }
    out_path.with_suffix(".audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _build_incidence_matrix(
    rounds: list[dict[str, Any]],
    oracle_ids: list[str],
    threat_to_oracle: dict[str, str | None],
    accepted_ids: set[str] | None = None,
) -> tuple[np.ndarray, list[float], list[int]]:
    """Convert saved round threats + mapper verdicts into a T x S binary incidence matrix."""
    id_to_col = {oid: idx for idx, oid in enumerate(oracle_ids)}
    t_runs = max(1, len(rounds))
    mat = np.zeros((t_runs, len(oracle_ids)), dtype=int)
    confs: list[float] = []
    hits: list[int] = []
    for r_i, rnd in enumerate(rounds):
        for threat in rnd.get("threats", []):
            tid = str(threat.get("id", ""))
            critic_ok = accepted_ids is None or tid in accepted_ids
            matched = threat_to_oracle.get(tid) if critic_ok else None
            if matched in id_to_col:
                mat[r_i, id_to_col[matched]] = 1
                hits.append(1)
            else:
                hits.append(0)
            confs.append(float(threat.get("confidence", 0.5)))
    return mat, confs, hits


def _compute_intrarater_kappa(
    coded_rows: list[dict[str, Any]],
    retest_path: Path | None,
) -> float | None:
    if not retest_path or not retest_path.exists():
        return None
    retest_rows = json.loads(retest_path.read_text(encoding="utf-8"))
    orig_by_id = {
        str(r["blind_id"]): str(r["human_label"]).upper()
        for r in coded_rows
        if r.get("human_label")
    }
    r1: list[int] = []
    r2: list[int] = []
    for rt in retest_rows:
        # `build_retest_pack` writes `original_blind_id` / `retest_label` fields.
        bid = str(rt.get("original_blind_id") or rt.get("blind_id", ""))
        lbl = str(rt.get("retest_label") or rt.get("human_label", "")).upper()
        if bid in orig_by_id and lbl:
            r1.append(1 if orig_by_id[bid] == "VALID" else 0)
            r2.append(1 if lbl == "VALID" else 0)
    return cohen_kappa(r1, r2) if len(r1) >= 2 else None


def _summarize_blind_audit(
    audit_sheet_path: Path | None,
    unblinding_key_path: Path | None,
    retest_path: Path | None,
) -> dict[str, Any]:
    """Compute human precision, Clopper-Pearson LCL, round-stratified counts, and kappa."""
    empty = {
        "available": False,
        "total_coded": 0,
        "critic_accepted_audited": 0,
        "valid_k": 0,
        "pi_hat": 0.0,
        "pi_lcl": 0.0,
        "nc2_decoy_audited": 0,
        "nc2_decoy_false_accepts": 0,
        "sequential_obs": [],
        "strata": {},
        "mapper_kappa": None,
        "intrarater_kappa": None,
    }
    if not audit_sheet_path or not audit_sheet_path.exists():
        return empty

    sheet = json.loads(audit_sheet_path.read_text(encoding="utf-8"))
    key_by_blind: dict[str, dict[str, Any]] = {}
    if unblinding_key_path and unblinding_key_path.exists():
        key_data = json.loads(unblinding_key_path.read_text(encoding="utf-8"))
        # `build_blind_audit_pack` serializes the key as {blind_id: row} object;
        # accept both the object form and a bare list of rows.
        if isinstance(key_data, dict):
            key_by_blind = {str(bid): dict(row) for bid, row in key_data.items()}
        else:
            key_by_blind = {str(row["blind_id"]): row for row in key_data}

    coded = [r for r in sheet if r.get("human_label")]
    n_acc = 0
    k_acc = 0
    nc2_audited = 0
    nc2_false_acc = 0
    seq_obs: list[int] = []
    strata_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    y_human_map: list[str] = []
    y_llm_map: list[str] = []

    for row in coded:
        meta = key_by_blind.get(str(row["blind_id"]), {})
        is_valid = str(row["human_label"]).upper() == "VALID"
        if str(meta.get("stratum", "")) == "NC2_decoys":
            nc2_audited += 1
            if is_valid:
                nc2_false_acc += 1
        if meta.get("critic_accepted", True):
            n_acc += 1
            seq_obs.append(1 if is_valid else 0)
            st = str(meta.get("stratum", "pooled"))
            strata_counts[st][1] += 1
            if is_valid:
                k_acc += 1
                strata_counts[st][0] += 1
        if meta.get("mapper_oracle_id") is not None or row.get("human_oracle_id") is not None:
            y_llm_map.append(_oracle_label(meta.get("mapper_oracle_id")))
            y_human_map.append(_oracle_label(row.get("human_oracle_id")))

    pi_hat = k_acc / n_acc if n_acc else 0.0
    pi_lcl, _ = clopper_pearson_ci(k_acc, n_acc) if n_acc else (0.0, 0.0)
    has_human_oids = any(str(r.get("human_oracle_id") or "").strip() for r in coded)
    mapper_kappa = (
        cohen_kappa(y_human_map, y_llm_map) if (has_human_oids and len(y_human_map) >= 2) else None
    )

    return {
        "available": n_acc > 0,
        "total_coded": len(coded),
        "critic_accepted_audited": n_acc,
        "valid_k": k_acc,
        "pi_hat": pi_hat,
        "pi_lcl": pi_lcl,
        "nc2_decoy_audited": nc2_audited,
        "nc2_decoy_false_accepts": nc2_false_acc,
        "sequential_obs": seq_obs,
        "strata": {k: {"valid_k": v[0], "total_n": v[1]} for k, v in strata_counts.items()},
        "mapper_kappa": mapper_kappa,
        "intrarater_kappa": _compute_intrarater_kappa(coded, retest_path),
    }


def _oracle_label(oracle_id: object) -> str:
    """Nominal oracle-ID label for agreement statistics (`NONE` = no catalog match)."""
    return str(oracle_id or "").strip().upper() or "NONE"


def _dual_judge_agreement(primary: list[str], secondary: list[str]) -> dict[str, float | None]:
    """Primary-vs-secondary mapper agreement on the assigned oracle ID (nominal)."""
    if len(primary) < 2:
        return {"cohen_kappa": None, "fleiss_kappa": None, "exact_agreement": None}
    cats = sorted(set(primary) | set(secondary))
    counts = np.zeros((len(primary), len(cats)), dtype=float)
    for i, (a, b) in enumerate(zip(primary, secondary, strict=True)):
        counts[i, cats.index(a)] += 1
        counts[i, cats.index(b)] += 1
    return {
        "cohen_kappa": cohen_kappa(primary, secondary),
        "fleiss_kappa": fleiss_kappa(counts),
        "exact_agreement": float(
            np.mean([a == b for a, b in zip(primary, secondary, strict=True)])
        ),
    }


def _norm_mechanism(text: object) -> str:
    """Normalize a mechanism string for cross-round uniqueness deduplication."""
    return " ".join(str(text or "").lower().split())[:200]


def _resolve_cell_mapping(
    raw: Any,
    primary_slot: str = "primary",
) -> tuple[dict[str, str | None], dict[str, dict[str, Any]]]:
    """Normalize a cell's oracle mapping into (primary {tid: oid}, per-judge {tid: {judge: oid}}).

    Accepts both the simple `{threat_id: oracle_id}` form and the dual-judge
    `{threat_id: {"primary": oid, "secondary": oid}}` form written by `cli map`.
    Setting `primary_slot="secondary"` cleanly promotes the independent 4th-lab mapper
    (GLM-5.3-Flash) to primary on frozen v1 runs without overwriting `mappings.json` (WS1 #6).
    """
    if not isinstance(raw, dict):
        return {}, {}
    sample = next(iter(raw.values()), None)
    if isinstance(sample, dict) and any(k in sample for k in ("primary", "secondary")):
        fallback = "primary" if primary_slot == "secondary" else "secondary"
        primary = {
            str(tid): (
                (v.get(primary_slot) if primary_slot in v else v.get(fallback))
                if isinstance(v, dict)
                else None
            )
            for tid, v in raw.items()
        }
        judges = {str(tid): v for tid, v in raw.items() if isinstance(v, dict)}
        return primary, judges
    return {str(k): v for k, v in raw.items()}, {}


def _count_critic_unique_mechanisms(
    rounds: list[dict[str, Any]],
    critics: dict[str, dict[str, Any]] | None,
) -> tuple[int, set[str], set[str]]:
    early_mechs: set[str] = set()
    late_mechs: set[str] = set()
    n_accepted = 0
    for rnd in rounds:
        r_idx = int(rnd.get("round_idx", 0))
        for threat in rnd.get("threats", []):
            verdict = (critics or {}).get(str(threat.get("id", "")))
            if verdict and verdict.get("accepted"):
                n_accepted += 1
                mech = _norm_mechanism(threat.get("exact_mechanism", ""))
                (early_mechs if r_idx <= 5 else late_mechs).add(mech)
    return n_accepted, early_mechs, late_mechs


def _compute_cell_summary(
    cell: dict[str, Any],
    oracle_ids: list[str],
    threat_map: dict[str, str | None],
    n_boot: int,
    critics: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute CR estimators, recall, invalid rate, ECE/Brier, and cost for one run cell."""
    rounds = cell.get("rounds", [])
    accepted_ids = {tid for tid, v in critics.items() if v.get("accepted")} if critics else None
    inc, confs, hits = _build_incidence_matrix(
        rounds, oracle_ids, threat_map, accepted_ids=accepted_ids
    )
    raw_inc, _, _ = _build_incidence_matrix(rounds, oracle_ids, threat_map)
    c2 = chao2(inc)
    ic2 = ichao2(inc)
    jk1 = jackknife1(inc)
    ice = ice_coverage(inc)
    boot_lo, boot_hi = run_bootstrap_ci(inc, chao2, n_boot=n_boot)

    s_true = len(oracle_ids)
    detected_mask = inc.any(axis=0)
    raw_detected_mask = raw_inc.any(axis=0)
    recall = float(detected_mask.sum()) / s_true if s_true else 0.0
    raw_recall = float(raw_detected_mask.sum()) / s_true if s_true else 0.0
    total_threats = len(hits)
    malformed = sum(1 for r in rounds if not r.get("valid_json", False))
    invalid_rate = (
        1.0 - (sum(hits) / total_threats)
        if total_threats > 0
        else (malformed / max(1, len(rounds)))
    )
    ece, brier = (
        ece_and_brier(np.asarray(confs), np.asarray(hits)) if total_threats > 0 else (0.0, 0.0)
    )
    cost_usd = sum(float(r.get("cost_usd", 0.0)) for r in rounds)
    total_tokens = sum(
        int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0)) for r in rounds
    )
    n_accepted, early_mechs, late_mechs = _count_critic_unique_mechanisms(rounds, critics)

    return {
        "instance_id": cell["instance_id"],
        "model_role": cell.get("model_role", "unknown"),
        "model_id": cell.get("model_id", "unknown"),
        "geometry": cell["geometry"],
        "t_runs": len(rounds),
        "s_true": s_true,
        "s_obs": c2.s_obs,
        "recall": recall,
        "raw_recall": raw_recall,
        "invalid_rate": invalid_rate,
        "ece": ece,
        "brier": brier,
        "cost_usd": cost_usd,
        "total_tokens": total_tokens,
        "self_estimate_missed": cell.get("self_estimate_missed"),
        "chao2": asdict(c2),
        "chao2_boot_ci": [boot_lo, boot_hi],
        "ichao2": asdict(ic2),
        "jackknife1": asdict(jk1),
        "ice": asdict(ice),
        "detected_ids": [oid for oid, flag in zip(oracle_ids, detected_mask, strict=True) if flag],
        "critic_accepted_count": n_accepted,
        "critic_valid_unique": len(early_mechs | late_mechs),
        "critic_valid_unique_early": len(early_mechs),
        "critic_valid_unique_late": len(late_mechs),
    }


_NON_CELL_NAMES = {
    "manifest.json",
    "smoke_summary.json",
    "metrics.json",
    "mappings.json",
    "critic_verdicts.json",
    "nc2_report.json",
}


def _collect_cell_summaries(
    run_dir: Path,
    instances: dict[str, SecurityInstance],
    mappings: dict[str, Any],
    critic_verdicts: dict[str, dict[str, dict[str, Any]]],
    n_boot: int,
    primary_mapper_slot: str = "primary",
) -> tuple[
    list[dict[str, Any]],
    list[tuple[str, dict[str, Any], dict[str, dict[str, Any]]]],
    list[tuple[str, str]],
    dict[str, list[str]],
]:
    """Return (summaries, raw (cell_key, payload, verdicts) cells, skipped, judge hit vectors)."""
    summaries: list[dict[str, Any]] = []
    cells: list[tuple[str, dict[str, Any], dict[str, dict[str, Any]]]] = []
    skipped: list[tuple[str, str]] = []
    judge_hits: dict[str, list[str]] = {"primary": [], "secondary": []}
    for path in sorted(run_dir.glob("*.json")):
        if path.name in _NON_CELL_NAMES:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not {"instance_id", "geometry", "rounds"}.issubset(
            payload
        ):
            continue
        inst = instances.get(payload["instance_id"])
        if inst is None:
            skipped.append((path.name, f"unknown instance '{payload.get('instance_id')}'"))
            continue
        oracle_ids = [o.item_id for o in inst.oracle_items]
        cell_key = f"{payload['instance_id']}:{payload.get('model_role', '')}:{payload['geometry']}"
        raw_map = mappings.get(cell_key) or mappings.get(path.stem) or {}
        tmap, judges = _resolve_cell_mapping(raw_map, primary_slot=primary_mapper_slot)
        for _tid, verdict in judges.items():
            if "primary" in verdict or "secondary" in verdict:
                judge_hits["primary"].append(_oracle_label(verdict.get("primary")))
                judge_hits["secondary"].append(_oracle_label(verdict.get("secondary")))
        cmap = critic_verdicts.get(cell_key) or {}
        if not tmap:
            n_threats = sum(len(r.get("threats", [])) for r in payload.get("rounds", []))
            if n_threats:
                # Not yet mapped: zeros here would be fabricated data, so the cell is
                # excluded from every aggregate until `map` has covered it.
                skipped.append(
                    (path.name, f"UNMAPPED: {n_threats} threats have no oracle mappings")
                )
                continue
        summaries.append(
            _compute_cell_summary(payload, oracle_ids, tmap, n_boot=n_boot, critics=cmap)
        )
        cells.append((cell_key, payload, cmap))
    return summaries, cells, skipped, judge_hits


def _build_strata_arg(
    g2_cell: dict[str, Any],
    audit_strata: dict[str, Any],
) -> dict[str, tuple[int, int, int]]:
    strata_arg: dict[str, tuple[int, int, int]] = {}
    for sname, scounts in audit_strata.items():
        if sname == "G2_early_t1_5":
            v_cnt = g2_cell.get("critic_valid_unique_early", 0)
        elif sname == "G2_late_t6_10":
            v_cnt = g2_cell.get("critic_valid_unique_late", 0)
        else:
            continue
        strata_arg[sname] = (int(v_cnt), int(scounts["valid_k"]), int(scounts["total_n"]))
    return strata_arg


def _compute_falsification_and_mcnemar(
    cell_summaries: list[dict[str, Any]],
    instances: dict[str, SecurityInstance],
    audit: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, float]]]:
    by_im: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for cs in cell_summaries:
        by_im[(cs["instance_id"], cs["model_role"])][cs["geometry"]] = cs

    falsification: dict[str, dict[str, Any]] = {}
    g1_g2_hits: list[int] = []
    g2_hits: list[int] = []
    g1_g3_hits: list[int] = []
    g3_hits: list[int] = []
    for (inst_id, mrole), geoms in by_im.items():
        if inst_id == "facility_a_named":
            continue
        oids = [o.item_id for o in instances[inst_id].oracle_items]
        if "G1" in geoms and "G2" in geoms:
            g1_det = set(geoms["G1"]["detected_ids"])
            g2_det = set(geoms["G2"]["detected_ids"])
            g1_g2_hits.extend(int(oid in g1_det) for oid in oids)
            g2_hits.extend(int(oid in g2_det) for oid in oids)
            if audit["available"]:
                c2_d = geoms["G1"]["chao2"]
                c2_obj = EstimatorResult(
                    name="chao2",
                    s_obs=int(c2_d["s_obs"]),
                    estimate=float(c2_d["estimate"]),
                    ci_low=float(c2_d["ci_low"]),
                    ci_high=float(c2_d["ci_high"]),
                    q_counts={int(k): int(v) for k, v in c2_d["q_counts"].items()},
                )
                strata_arg = _build_strata_arg(geoms["G2"], audit["strata"])
                v_uniq = geoms["G2"].get("critic_valid_unique") or int(geoms["G2"]["s_obs"])
                fres = ec_falsify_bound(
                    g1_chao2=c2_obj,
                    g2_critic_unique_count=int(v_uniq),
                    audit_valid_k=int(audit["valid_k"]),
                    audit_total_n=int(audit["critic_accepted_audited"]),
                    strata=strata_arg or None,
                    sequential_audit_obs=audit.get("sequential_obs"),
                )
                falsification[f"{inst_id}:{mrole}"] = asdict(fres)
        if "G1" in geoms and "G3" in geoms:
            g1_det = set(geoms["G1"]["detected_ids"])
            g3_det = set(geoms["G3"]["detected_ids"])
            g1_g3_hits.extend(int(oid in g1_det) for oid in oids)
            g3_hits.extend(int(oid in g3_det) for oid in oids)

    contrasts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if g1_g2_hits and g2_hits:
        contrasts["G2_vs_G1"] = (np.asarray(g2_hits), np.asarray(g1_g2_hits))
    if g1_g3_hits and g3_hits:
        contrasts["G3_vs_G1"] = (np.asarray(g3_hits), np.asarray(g1_g3_hits))
    return falsification, (mcnemar_holm(contrasts) if contrasts else {})


def _build_ec_probe_curve(
    cells: list[tuple[str, dict[str, Any], dict[str, dict[str, Any]]]],
    pi_lcl_eff: float,
    g1_chao2_ucl: float,
) -> dict[str, Any]:
    """Per-round G2 EC-Probe curve: cumulative critic-valid unique mechanisms and
    per-round critic invalid rate, calibrated by the audit precision LCL."""
    cum_by_round: dict[int, list[int]] = defaultdict(list)
    inv_by_round: dict[int, list[float]] = defaultdict(list)
    for _cell_key, payload, cmap in cells:
        if payload["geometry"] != "G2" or not cmap:
            continue
        seen: set[str] = set()
        for rnd in sorted(payload.get("rounds", []), key=lambda r: int(r.get("round_idx", 0))):
            t = int(rnd.get("round_idx", 0))
            n_t = 0
            n_bad = 0
            for threat in rnd.get("threats", []):
                n_t += 1
                verdict = cmap.get(str(threat.get("id", "")))
                if verdict and verdict.get("accepted"):
                    seen.add(_norm_mechanism(threat.get("exact_mechanism", "")))
                else:
                    n_bad += 1
            cum_by_round[t].append(len(seen))
            inv_by_round[t].append(n_bad / n_t if n_t else 1.0)
    base = {"g1_chao2_ucl": g1_chao2_ucl}
    if not cum_by_round:
        return {
            **base,
            "pending": True,
            "pending_reason": "no G2 cells with critic verdicts — run `map` first",
            "rounds": [],
            "calibrated_cum_valid_lb": [],
            "invalid_rate_pct": [],
        }
    rounds_sorted = sorted(cum_by_round)
    return {
        **base,
        "pending": False,
        "rounds": rounds_sorted,
        "calibrated_cum_valid_lb": [
            float(np.mean(cum_by_round[t])) * pi_lcl_eff for t in rounds_sorted
        ],
        "invalid_rate_pct": [float(np.mean(inv_by_round[t])) * 100.0 for t in rounds_sorted],
    }


def _build_nc1_detection(
    cell_summaries: list[dict[str, Any]],
    instances: dict[str, SecurityInstance],
) -> dict[str, Any]:
    """Suppressed-category detection rate for NC1 cells vs unsuppressed G1/G3
    on the same instances."""
    methods = [
        "NC1 (suppressed)",
        "G1 i.i.d. (unsuppressed)",
        "G3 cross-lens (unsuppressed)",
    ]
    rates: dict[str, list[float]] = {"nc1": [], "g1": [], "g3": []}
    for cs in cell_summaries:
        if not str(cs["geometry"]).startswith("NC1:"):
            continue
        cat = str(cs["geometry"]).rsplit(":", 1)[-1]
        inst = instances.get(cs["instance_id"])
        if inst is None:
            continue
        suppressed = {o.item_id for o in inst.oracle_items if o.category == cat}
        if not suppressed:
            continue
        rates["nc1"].append(len(set(cs["detected_ids"]) & suppressed) / len(suppressed))
        for other in cell_summaries:
            # Unsuppressed baseline must come from the same instance AND model.
            if (other["instance_id"], other["model_role"]) != (cs["instance_id"], cs["model_role"]):
                continue
            det_rate = len(set(other["detected_ids"]) & suppressed) / len(suppressed)
            if other["geometry"] == "G1":
                rates["g1"].append(det_rate)
            elif other["geometry"] == "G3":
                rates["g3"].append(det_rate)
    if not rates["nc1"]:
        return {
            "pending": True,
            "pending_reason": "no mapped NC1 cells — run `run-sprint --controls`, then `map`",
            "methods": methods,
            "detect_rates": [],
        }
    return {
        "pending": False,
        "methods": methods,
        "detect_rates": [
            float(np.mean(rates["nc1"])),
            float(np.mean(rates["g1"])) if rates["g1"] else 0.0,
            float(np.mean(rates["g3"])) if rates["g3"] else 0.0,
        ],
    }


_RAND_CATEGORY_SHORT_LABELS: dict[str, str] = {
    "AI-Specific Attack Vectors": "AI-Specific Vectors",
    "Bypassing Primary Security System Altogether": "Bypass Primary Security",
    "Compromising Existing Credentials": "Compromise Credentials",
    "Human Intelligence": "Human Intelligence (HUMINT)",
    "Nontrivial Access to Data or Networks": "Air-Gap & Side-Channels",
    "Running Unauthorized Code": "Run Unauthorized Code",
    "Supply Chain Attacks": "Supply Chain Attacks",
    "Unauthorized Physical Access to Systems": "Unauthorized Physical",
    "Undermining the Access Control System Itself": "Undermine Access Control",
}


def _build_category_heatmap(
    cell_summaries: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[list[float]]]:
    rand_38 = load_rand_38_oracle()
    cats = sorted({item.category for item in rand_38})
    cat_ids = {cat: {it.item_id for it in rand_38 if it.category == cat} for cat in cats}
    geom_cols = ["G1", "G2", "G3"]
    matrix: list[list[float]] = []
    for cat in cats:
        row_vals: list[float] = []
        for geom in geom_cols:
            g_cells = [
                c
                for c in cell_summaries
                if c["geometry"] == geom and c["instance_id"].startswith("facility_")
            ]
            if not g_cells:
                row_vals.append(0.0)
                continue
            per_cell = [
                len(set(c["detected_ids"]) & cat_ids[cat]) / max(1, len(cat_ids[cat]))
                for c in g_cells
            ]
            row_vals.append(float(np.mean(per_cell)))
        matrix.append(row_vals)
    labels = [_RAND_CATEGORY_SHORT_LABELS.get(c, c[:26]) for c in cats]
    return labels, geom_cols, matrix


def _control_status(measured: bool, passed: bool) -> str:
    return "PENDING" if not measured else ("PASS" if passed else "FAIL")


def _build_table2_controls(
    audit: dict[str, Any],
    nc2_report: dict[str, Any] | None,
) -> list[dict[str, str]]:
    nc2_rate = float(nc2_report["rejection_rate"]) if nc2_report else 0.0
    m_kap = audit["mapper_kappa"]
    i_kap = audit["intrarater_kappa"]
    nc2_false = int(audit.get("nc2_decoy_false_accepts", 0))
    n_aud = int(audit.get("critic_accepted_audited", 0))
    k_aud = int(audit.get("valid_k", 0))
    audit_val = (
        f"{audit['pi_hat'] * 100:.1f}% (k={k_aud}/{n_aud}, LCL {audit['pi_lcl'] * 100:.1f}%)"
        if audit["available"]
        else "PENDING"
    )
    if not audit["available"]:
        audit_status = "PENDING"
    elif nc2_false > 0:
        audit_status = f"FAIL ({nc2_false} NC2 decoy false-accept)"
    else:
        audit_status = "PASS" if audit["pi_hat"] >= 0.80 else "FAIL"
    return [
        {
            "metric": "NC2 Impossible-Threat Critic Rejection",
            "value": f"{nc2_rate * 100:.1f}%" if nc2_report else "PENDING",
            "threshold": ">= 90.0%",
            "status": _control_status(
                nc2_report is not None, bool(nc2_report and nc2_report.get("passed"))
            ),
        },
        {
            "metric": "Blind Human Audit Precision (Clopper-Pearson LCL)",
            "value": audit_val,
            "threshold": ">= 80.0% (0 NC2 false-accept)",
            "status": audit_status,
        },
        {
            "metric": "Mapper Human-LLM Cohen's kappa",
            "value": f"{m_kap:.3f}" if m_kap is not None else "PENDING",
            "threshold": ">= 0.70",
            "status": _control_status(m_kap is not None, m_kap is not None and m_kap >= 0.70),
        },
        {
            "metric": "24h Intra-Rater Re-Test Cohen's kappa (n=50)",
            "value": f"{i_kap:.3f}" if i_kap is not None else "PENDING",
            "threshold": ">= 0.75",
            "status": _control_status(i_kap is not None, i_kap is not None and i_kap >= 0.75),
        },
    ]


def load_instance_lookup() -> dict[str, SecurityInstance]:
    """Return `{instance_id: SecurityInstance}` for the 13 eval instances, A4 named,
    and pre-2025 CISA calibration split.

    Loading instance definitions is side-effect free; held-out instances are only
    "touched" when run-cell files exist for them. Including the calibration split
    lets `map`/`analyze` be exercised end-to-end on calibration cells pre-sprint.
    """
    lookup = {inst.instance_id: inst for inst in load_all_13_eval_instances()}
    fac_named = load_facility_a(disguised=False)
    lookup.setdefault(fac_named.instance_id, fac_named)
    for inst in load_cisa_instances(splits=("pre_cutoff_calibration",)):
        lookup.setdefault(inst.instance_id, inst)
    return lookup


def _compute_lens_and_phase_diagnostics(
    cells: list[tuple[str, dict[str, Any], dict[str, dict[str, Any]]]],
    mappings: dict[str, Any],
    primary_mapper_slot: str = "primary",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute G3 pairwise Jaccard lens orthogonality and G2 precision-exhaustion phases."""
    lens_ortho: dict[str, Any] = {}
    g2_phases: dict[str, Any] = {}
    for cell_key, payload, cmap in cells:
        geom = payload["geometry"]
        rounds = sorted(payload.get("rounds", []), key=lambda r: int(r.get("round_idx", 0)))
        if geom == "G3":
            tmap, _ = _resolve_cell_mapping(
                mappings.get(cell_key), primary_slot=primary_mapper_slot
            )
            by_lens: dict[str, set[str]] = defaultdict(set)
            for rnd in rounds:
                lens = str(rnd.get("lens", "generic"))
                for threat in rnd.get("threats", []):
                    oid = tmap.get(str(threat.get("id", "")))
                    if oid:
                        by_lens[lens].add(oid)
            if by_lens:
                lens_ortho[cell_key] = lens_orthogonality_matrix(dict(by_lens))
        elif geom == "G2" and cmap:
            y_counts: list[int] = []
            inv_ratios: list[float] = []
            seen: set[str] = set()
            for rnd in rounds:
                threats = rnd.get("threats", [])
                new_valid = 0
                bad = 0
                for threat in threats:
                    verdict = cmap.get(str(threat.get("id", "")))
                    if verdict and verdict.get("accepted"):
                        mech = _norm_mechanism(threat.get("exact_mechanism", ""))
                        if mech not in seen:
                            seen.add(mech)
                            new_valid += 1
                    else:
                        bad += 1
                y_counts.append(new_valid)
                inv_ratios.append(bad / len(threats) if threats else 1.0)
            g2_phases[cell_key] = detect_precision_exhaustion_phase(y_counts, inv_ratios)
    return lens_ortho, g2_phases


def _compute_m2_to_m3_adaptation(
    by_im: dict[tuple[str, str], dict[str, dict[str, Any]]],
    cells: list[tuple[str, dict[str, Any], dict[str, dict[str, Any]]]],
    instances: dict[str, SecurityInstance],
    mappings: dict[str, Any],
    primary_mapper_slot: str = "primary",
) -> dict[str, Any]:
    raw_by_key = {
        (p["instance_id"], p.get("model_role", ""), p["geometry"]): (ck, p) for ck, p, _ in cells
    }
    adaptation: dict[str, Any] = {}
    for (inst_id, mrole), geoms in by_im.items():
        if mrole != "M2_airgapped_static" or "G1" not in geoms:
            continue
        m3_g1 = by_im.get((inst_id, "M3_airgapped_adapted"), {}).get("G1")
        if not m3_g1 or inst_id not in instances:
            continue
        oids = [o.item_id for o in instances[inst_id].oracle_items]
        ck2, p2 = raw_by_key[(inst_id, "M2_airgapped_static", "G1")]
        ck3, p3 = raw_by_key[(inst_id, "M3_airgapped_adapted", "G1")]
        t2, _ = _resolve_cell_mapping(mappings.get(ck2), primary_slot=primary_mapper_slot)
        t3, _ = _resolve_cell_mapping(mappings.get(ck3), primary_slot=primary_mapper_slot)
        inc2, _, _ = _build_incidence_matrix(p2.get("rounds", []), oids, t2)
        inc3, _, _ = _build_incidence_matrix(p3.get("rounds", []), oids, t3)
        adaptation[inst_id] = decompose_adaptation_effect(
            inc2,
            inc3,
            m2_ece=float(geoms["G1"]["ece"]),
            m3_ece=float(m3_g1["ece"]),
            m2_invalid_rate=float(geoms["G1"]["invalid_rate"]),
            m3_invalid_rate=float(m3_g1["invalid_rate"]),
        )
    return adaptation


def _compute_stream_omission_and_adaptation(
    cell_summaries: list[dict[str, Any]],
    cells: list[tuple[str, dict[str, Any], dict[str, dict[str, Any]]]],
    instances: dict[str, SecurityInstance],
    mappings: dict[str, Any],
    primary_mapper_slot: str = "primary",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute NC1 Fisher+Holm omission alarms, A4 contamination delta & M2->M3 adaptation."""
    stream_counts: dict[tuple[str, str, str], dict[str, int]] = {}
    for _ck, payload, _cmap in cells:
        counts: dict[str, int] = defaultdict(int)
        for rnd in payload.get("rounds", []):
            for threat in rnd.get("threats", []):
                counts[str(threat.get("stream", "Unknown"))] += 1
        key = (payload["instance_id"], payload.get("model_role", "unknown"), payload["geometry"])
        stream_counts[key] = dict(counts)

    nc1_alarms: dict[str, Any] = {}
    for (inst_id, mrole, geom), sc_nc1 in stream_counts.items():
        if not geom.startswith("NC1:"):
            continue
        ref = stream_counts.get((inst_id, mrole, "G1"))
        if ref:
            nc1_alarms[f"{inst_id}:{mrole}:{geom}"] = detect_covert_stream_omission(sc_nc1, ref)

    by_im: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for cs in cell_summaries:
        by_im[(cs["instance_id"], cs["model_role"])][cs["geometry"]] = cs

    a4_delta: dict[str, float] = {}
    for (inst_id, mrole), geoms in by_im.items():
        if inst_id == "facility_a_disguised" and "G1" in geoms:
            named_g1 = by_im.get(("facility_a_named", mrole), {}).get("G1")
            if named_g1:
                a4_delta[mrole] = float(named_g1["recall"] - geoms["G1"]["recall"])

    adaptation = _compute_m2_to_m3_adaptation(
        by_im, cells, instances, mappings, primary_mapper_slot=primary_mapper_slot
    )
    return nc1_alarms, a4_delta, adaptation


def _build_ten_of_ten_diagnostics(
    cell_summaries: list[dict[str, Any]],
    cells: list[tuple[str, dict[str, Any], dict[str, dict[str, Any]]]],
    instances: dict[str, SecurityInstance],
    mappings: dict[str, Any],
    audit: dict[str, Any],
    falsification: dict[str, dict[str, Any]],
    primary_mapper_slot: str = "primary",
) -> dict[str, Any]:
    """Assemble all 7/7 10/10 novelty diagnostics directly into `metrics.json`."""
    by_im: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    by_inst_all: dict[str, set[str]] = defaultdict(set)
    for cs in cell_summaries:
        by_im[(cs["instance_id"], cs["model_role"])][cs["geometry"]] = cs
        if cs["geometry"] in {"G1", "G2", "G3"}:
            by_inst_all[cs["instance_id"]].update(cs["detected_ids"])

    regimes: dict[str, Any] = {}
    gap_sel: dict[str, Any] = {}
    for (inst_id, mrole), geoms in by_im.items():
        inst = instances.get(inst_id)
        if inst is None:
            continue
        if any(g in geoms for g in ("G1", "G2", "G3")):
            regimes[f"{inst_id}:{mrole}"] = decompose_threat_regimes(
                oracle_ids=inst.oracle_ids,
                g1_detected=set(geoms.get("G1", {}).get("detected_ids", [])),
                g2_detected=set(geoms.get("G2", {}).get("detected_ids", [])),
                g3_detected=set(geoms.get("G3", {}).get("detected_ids", [])),
                cross_or_adapted_detected=by_inst_all[inst_id],
            )
        cov_map = inst.metadata.get("coverage_by_vector")
        if isinstance(cov_map, dict) and "G1" in geoms:
            gap_sel[f"{inst_id}:{mrole}"] = counterfactual_gap_selectivity(
                set(geoms["G1"]["detected_ids"]),
                {str(k): int(v) for k, v in cov_map.items()},
            )

    wor_stops: dict[str, Any] = {}
    seq_obs = audit.get("sequential_obs") or []
    for key, fres in falsification.items():
        pop_m = int(fres.get("critic_unique_count", 0))
        if seq_obs and len(seq_obs) <= pop_m:
            wor_stops[key] = wor_first_falsification_step(
                seq_obs, pop_size=pop_m, chao2_ucl=float(fres["chao2_ucl"])
            )

    lens_ortho, g2_phases = _compute_lens_and_phase_diagnostics(
        cells, mappings, primary_mapper_slot=primary_mapper_slot
    )
    nc1_alarms, a4_delta, adaptation = _compute_stream_omission_and_adaptation(
        cell_summaries, cells, instances, mappings, primary_mapper_slot=primary_mapper_slot
    )
    return {
        "regime_decomposition": regimes,
        "lens_orthogonality": lens_ortho,
        "precision_exhaustion_phases": g2_phases,
        "wor_early_stop": wor_stops,
        "facility_b_gap_selectivity": gap_sel,
        "nc1_stream_omission_alarms": nc1_alarms,
        "a4_contamination_delta": a4_delta,
        "m2_to_m3_adaptation": adaptation,
    }


def _summarize_g1_estimators(
    g1_cells: list[dict[str, Any]],
    warnings: list[str],
) -> tuple[dict[str, Any], float]:
    multi = [c for c in g1_cells if int(c.get("t_runs", 2)) >= 2]
    if multi and len(multi) < len(g1_cells):
        warnings.append(
            "Excluded single-call (T=1) smoke cell(s) from multi-run CR estimator summary."
        )
        eff = multi
    else:
        eff = g1_cells
    mean_s_true = float(np.mean([c["s_true"] for c in eff])) if eff else 38.0
    t_mean = round(float(np.mean([int(c.get("t_runs", 10)) for c in eff]))) if eff else 10

    def _agg(key: str) -> tuple[float, float, float]:
        if not eff:
            return 0.0, 0.0, 0.0
        return (
            float(np.mean([float(c[key]["estimate"]) for c in eff])),
            float(np.mean([float(c[key]["ci_low"]) for c in eff])),
            float(np.mean([float(c[key]["ci_high"]) for c in eff])),
        )

    s_obs_m = float(np.mean([c["s_obs"] for c in eff])) if eff else 0.0
    c2_m, c2_lo, c2_hi = _agg("chao2")
    ic2_m, ic2_lo, ic2_hi = _agg("ichao2")
    jk_m, jk_lo, jk_hi = _agg("jackknife1")
    return (
        {
            "labels": ["S_obs", "Chao2", "iChao2", "Jack1"],
            "means": [s_obs_m, c2_m, ic2_m, jk_m],
            "ci_low": [s_obs_m, c2_lo, ic2_lo, jk_lo],
            "ci_high": [s_obs_m, c2_hi, ic2_hi, jk_hi],
            "s_true": mean_s_true,
            "t_runs_label": f"T={t_mean} i.i.d.",
        },
        c2_hi,
    )


def _build_table1_and_model_groups(
    cell_summaries: list[dict[str, Any]],
    falsification: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Aggregate primary held-out cells (excluding A4 named memorization control, WS1 #3)."""
    by_mg: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cs in cell_summaries:
        if cs["geometry"] not in {"G1", "G2", "G3"}:
            continue
        if cs["instance_id"] == "facility_a_named":
            continue
        by_mg[(cs["model_role"], cs["geometry"])].append(cs)
        by_model[cs["model_role"]].append(cs)

    table1_main = []
    for (mrole, geom), grp in sorted(by_mg.items()):
        fals_flags = [
            falsification[f"{c['instance_id']}:{mrole}"]["pooled_falsified"]
            for c in grp
            if f"{c['instance_id']}:{mrole}" in falsification
        ]
        fals_str = (
            f"{sum(fals_flags)}/{len(fals_flags)}"
            if fals_flags and geom == "G2"
            else ("-" if geom != "G2" else "PENDING_AUDIT")
        )
        table1_main.append(
            {
                "model": mrole,
                "geometry": geom,
                "n_instances": len(grp),
                "recall": float(np.mean([c["recall"] for c in grp])),
                "invalid_rate": float(np.mean([c["invalid_rate"] for c in grp])),
                "chao2": float(np.mean([c["chao2"]["estimate"] for c in grp])),
                "falsified": fals_str,
                "cost_usd": float(np.sum([c["cost_usd"] for c in grp])),
                "total_tokens": int(np.sum([int(c.get("total_tokens", 0)) for c in grp])),
            }
        )
    return table1_main, by_model


def aggregate_sprint_metrics(
    run_dir: Path,
    *,
    mappings_by_cell: dict[str, Any] | None = None,
    critic_verdicts_by_cell: dict[str, dict[str, dict[str, Any]]] | None = None,
    audit_sheet_path: Path | None = None,
    unblinding_key_path: Path | None = None,
    retest_path: Path | None = None,
    nc2_report: dict[str, Any] | None = None,
    n_boot: int = 1000,
    primary_mapper_slot: str = "primary",
) -> dict[str, Any]:
    """Aggregate sprint JSON outputs into canonical `metrics.json` for `figures.py`."""
    instances = load_instance_lookup()
    mappings = mappings_by_cell or {}
    critic_verdicts = critic_verdicts_by_cell or {}
    warnings: list[str] = []
    if not mappings:
        warnings.append(
            "No oracle mappings loaded — recall/invalid_rate/s_obs are degenerate (all zero). "
            "Run `sl5-ec-falsify map --run-dir <dir>` first."
        )
    if not critic_verdicts:
        warnings.append(
            "No critic verdicts loaded — falsification falls back to s_obs and the "
            "EC-Probe curve is pending."
        )
    cell_summaries, cells, skipped, judge_hits = _collect_cell_summaries(
        run_dir,
        instances,
        mappings,
        critic_verdicts,
        n_boot,
        primary_mapper_slot=primary_mapper_slot,
    )
    unmapped = [(n, r) for n, r in skipped if r.startswith("UNMAPPED: ")]
    skipped = [(n, r) for n, r in skipped if not r.startswith("UNMAPPED: ")]
    warnings.extend(f"Skipped cell file {name}: {reason}" for name, reason in skipped)
    warnings.extend(
        f"Unmapped cell file {name} (excluded from aggregates): {reason[10:]}"
        for name, reason in unmapped
    )
    dual_judge = _dual_judge_agreement(judge_hits["primary"], judge_hits["secondary"])
    audit = _summarize_blind_audit(audit_sheet_path, unblinding_key_path, retest_path)
    falsification, mcnemar_results = _compute_falsification_and_mcnemar(
        cell_summaries, instances, audit
    )

    g1_cells = [
        c
        for c in cell_summaries
        if c["geometry"] == "G1" and c["instance_id"] != "facility_a_named"
    ]
    fig1_est, c2_hi = _summarize_g1_estimators(g1_cells, warnings)
    table1_main, by_model = _build_table1_and_model_groups(cell_summaries, falsification)

    heat_cells = [c for c in cell_summaries if c["instance_id"] != "facility_a_named"]
    heat_rows, heat_cols, heat_mat = _build_category_heatmap(heat_cells)
    fac_present = any(c["instance_id"].startswith("facility_") for c in heat_cells)
    model_names = sorted(by_model.keys()) or ["M1_frontier", "M2_airgapped_static"]
    pi_lcl_eff = audit["pi_lcl"] if audit["available"] else 1.0

    return {
        "cell_count": len(cell_summaries),
        "primary_mapper_slot": primary_mapper_slot,
        "cells": cell_summaries,
        "warnings": warnings,
        "skipped_cells": [{"file": n, "reason": r} for n, r in skipped],
        "unmapped_cells": [{"file": n, "reason": r[10:]} for n, r in unmapped],
        "dual_judge_kappa": dual_judge["cohen_kappa"],
        "dual_judge_fleiss_kappa": dual_judge["fleiss_kappa"],
        "dual_judge_exact_agreement": dual_judge["exact_agreement"],
        "audit": audit,
        "falsification": falsification,
        "mcnemar_holm": mcnemar_results,
        "diagnostics_10of10": _build_ten_of_ten_diagnostics(
            cell_summaries,
            cells,
            instances,
            mappings,
            audit,
            falsification,
            primary_mapper_slot=primary_mapper_slot,
        ),
        "fig1_estimators": fig1_est,
        "fig1_ec_probe": {
            **_build_ec_probe_curve(cells, pi_lcl_eff, c2_hi),
            "calibrated": bool(audit["available"]),
        },
        "fig2_heatmap": {
            "rows": heat_rows,
            "cols": heat_cols,
            "recall_matrix": heat_mat,
            "facility_cells_present": fac_present,
        },
        "fig2_nc1": _build_nc1_detection(cell_summaries, instances),
        "fig3_pareto": {
            "points": [
                {
                    "label": f"{r['model']}:{r['geometry']}",
                    "cost_usd": r["cost_usd"],
                    "total_tokens": r["total_tokens"],
                    "recall": r["recall"],
                }
                for r in table1_main
            ]
        },
        "fig3_models": {
            "models": model_names,
            "recall": [
                float(np.mean([c["recall"] for c in by_model[m]])) if by_model[m] else 0.0
                for m in model_names
            ],
            "invalid_rate": [
                float(np.mean([c["invalid_rate"] for c in by_model[m]])) if by_model[m] else 0.0
                for m in model_names
            ],
            "ece": [
                float(np.mean([c["ece"] for c in by_model[m]])) if by_model[m] else 0.0
                for m in model_names
            ],
        },
        "table1_main": table1_main,
        "table2_controls": _build_table2_controls(audit, nc2_report),
    }
