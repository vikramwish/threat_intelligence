"""Reviewer-revision analyses computed strictly from frozen run artifacts.

These diagnostics are descriptive/inferential re-analyses of persisted outputs;
they never create labels, call APIs, or mutate frozen run JSON/cache artifacts.
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from sl5_ec_falsify.analysis import load_instance_lookup
from sl5_ec_falsify.estimators import clopper_pearson_ci, clustered_paired_bootstrap_ci
from sl5_ec_falsify.ws3_scoring import _index_glm_cells, _score_run_dir_cells
from sl5_ec_falsify.zero_call_analyses import _load_round_logs

CORE_METHODS = {"G1": "Repeat", "G2": "Probe", "G3": "Lenses"}


def source_group(instance_id: str) -> str:
    if instance_id.startswith("cisa_"):
        return "CISA"
    if instance_id == "facility_a_disguised":
        return "SL5-Disg"
    if instance_id.startswith("facility_b_"):
        return "RAND-SL3"
    return "Other"


def source_cluster(instance_id: str) -> str:
    if instance_id == "cisa_aa26-204a":
        return "CISA-AA26-204A"
    if instance_id == "cisa_aa26-281a":
        return "CISA-AA26-281A"
    if instance_id == "facility_a_disguised":
        return "SL5-Disg"
    if instance_id.startswith("facility_b_"):
        return "RAND-SL3"
    return instance_id


def _sign_flip_p(cluster_diffs: list[float]) -> float:
    vals = np.asarray(cluster_diffs, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 1.0
    obs = abs(float(vals.mean()))
    signs = product((-1.0, 1.0), repeat=len(vals))
    extreme = sum(1 for ss in signs if abs(float((np.asarray(ss) * vals).mean())) >= obs - 1e-15)
    return float(extreme / (2 ** len(vals)))


def _boot_ci(
    cluster_diffs: list[float], n_boot: int = 10000, seed: int = 20261205
) -> tuple[float, float]:
    vals = np.asarray(cluster_diffs, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return (math.nan, math.nan)
    if len(vals) == 1:
        v = float(vals[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def _clustered_contrast(cell_rows: list[dict[str, float | str]], diff_key: str) -> dict[str, Any]:
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for row in cell_rows:
        by_cluster[str(row["cluster"])].append(float(row[diff_key]))
    cluster_diffs = [float(np.mean(v)) for _, v in sorted(by_cluster.items())]
    return {
        "n_clusters": len(cluster_diffs),
        "clusters": sorted(by_cluster),
        "cluster_diffs": cluster_diffs,
        "mean": float(np.mean(cluster_diffs)),
        "p_perm_two_sided": _sign_flip_p(cluster_diffs),
        "min_possible_signflip_p": float(2 / (2 ** len(cluster_diffs))),
        "bootstrap_ci_reported": False,
        "inference_note": (
            "Equal-weight four-source point estimate; bootstrap CI intentionally omitted."
        ),
    }


def _cell_recall_rows(metrics_glm: dict[str, Any]) -> list[dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for c in metrics_glm.get("cells") or []:
        inst = str(c.get("instance_id"))
        geom = str(c.get("geometry"))
        if inst == "facility_a_named" or geom not in CORE_METHODS:
            continue
        key = (inst, str(c.get("model_role")))
        rows.setdefault(
            key,
            {
                "instance_id": inst,
                "model_role": key[1],
                "source": source_group(inst),
                "cluster": source_cluster(inst),
            },
        )[geom] = float(c.get("recall", 0.0))
    out = []
    for row in rows.values():
        if all(g in row for g in CORE_METHODS):
            row["probe_minus_repeat"] = row["G2"] - row["G1"]
            row["lenses_minus_repeat"] = row["G3"] - row["G1"]
            row["lenses_minus_probe"] = row["G3"] - row["G2"]
            out.append(row)
    return out


def compute_detection_frequency(run_dir: Path) -> dict[str, Any]:
    """Count in how many of 10 Repeat runs each ground-truth threat appears."""
    instances = load_instance_lookup()
    logs = _load_round_logs(run_dir, primary_mapper_slot="secondary")
    frequencies: list[int] = []
    per_cell: list[dict[str, Any]] = []
    for (inst_id, model_role, geom), rounds in sorted(logs.items()):
        if geom != "G1" or inst_id == "facility_a_named" or inst_id not in instances:
            continue
        oracle_ids = [o.item_id for o in instances[inst_id].oracle_items]
        counts = {oid: 0 for oid in oracle_ids}
        for rnd in rounds:
            for oid in set(rnd.get("detected_oids") or []):
                if oid in counts:
                    counts[oid] += 1
        frequencies.extend(counts.values())
        per_cell.append(
            {
                "instance_id": inst_id,
                "model_role": model_role,
                "n_rounds": len(rounds),
                "counts_by_oracle": counts,
                "frac_zero": sum(v == 0 for v in counts.values()) / max(1, len(counts)),
                "frac_ge8": sum(v >= 8 for v in counts.values()) / max(1, len(counts)),
            }
        )
    hist = [frequencies.count(k) for k in range(11)]
    total = max(1, len(frequencies))
    frac0 = hist[0] / total
    frac8 = sum(hist[8:]) / total
    mass_extremes = frac0 + frac8
    result = {
        "n_repeat_cells": len(per_cell),
        "n_ground_truth_threats": len(frequencies),
        "histogram_0_to_10": hist,
        "frac_zero": frac0,
        "frac_ge8": frac8,
        "mass_at_extremes": mass_extremes,
        "bimodal_descriptive": bool(mass_extremes >= 0.70 and frac0 > 0.20 and frac8 > 0.20),
        "median_frequency": float(np.median(frequencies)) if frequencies else None,
        "mean_frequency": float(np.mean(frequencies)) if frequencies else None,
        "per_cell": per_cell,
    }
    return result


MIN_INSTANCES_FOR_CI = 8
E1_ARMS = ("G1", "Repeat_hot", "Repeat_VS", "Repeat_tok", "G2", "G3")
SOURCE_ORDER = ("CISA", "SL5-Disg", "RAND-SL3")


def compute_per_instance_gains(metrics_glm: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-instance Probe/Lenses gains over Repeat (mean of the two single-run model cells)."""
    by_inst: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _cell_recall_rows(metrics_glm):
        by_inst[str(row["instance_id"])].append(row)
    return [
        {
            "instance_id": iid,
            "source": source_group(iid),
            "n_cells": len(rows),
            "probe_minus_repeat_pp": float(np.mean([r["probe_minus_repeat"] for r in rows])) * 100,
            "lenses_minus_repeat_pp": float(np.mean([r["lenses_minus_repeat"] for r in rows]))
            * 100,
        }
        for iid, rows in sorted(by_inst.items())
    ]


def compute_e1_efficiency(
    e1_dir: Path, metrics_glm: dict[str, Any], *, n_boot: int = 10000, seed: int = 20261204
) -> dict[str, Any]:
    """Per-arm recall/token means with instance-clustered bootstrap CIs, and Lenses - Repeat-tok.

    Reads frozen E1 cells and their persisted mappings only; makes no model calls.
    """
    e1_cells, _dj = _score_run_dir_cells(e1_dir, primary_mapper_slot="primary")
    sprint_dir = e1_dir.parent / "sprint_main"
    glm = _index_glm_cells(metrics_glm, sprint_dir=sprint_dir if sprint_dir.exists() else None)
    cells: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for (iid, mrole, geom), cell in glm.items():
        if geom in {"G1", "G2", "G3"}:
            cells[(iid, mrole)][geom] = cell
    for cell in e1_cells:
        cells[(cell["instance_id"], cell["model_role"])][cell["geometry"]] = cell
    instances = sorted({iid for (iid, _m) in cells})

    def _inst_vals(arm: str, field: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for iid in instances:
            vals = [
                float(c[arm].get(field, 0) or 0)
                for (i, _m), c in cells.items()
                if i == iid and arm in c
            ]
            if vals:
                out[iid] = float(np.mean(vals))
        return out

    rng = np.random.default_rng(seed)
    arms: dict[str, Any] = {}
    per_instance: dict[str, Any] = {}
    for arm in E1_ARMS:
        rec = _inst_vals(arm, "recall")
        tok = _inst_vals(arm, "completion_tokens")
        ids = sorted(rec)
        r_arr = np.asarray([rec[i] for i in ids], dtype=float)
        t_arr = np.asarray([tok[i] for i in ids], dtype=float)
        idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
        r_boot = r_arr[idx].mean(axis=1)
        t_boot = t_arr[idx].mean(axis=1)
        arms[arm] = {
            "n_instances": len(ids),
            "mean_recall": float(r_arr.mean()),
            "recall_ci_low": float(np.quantile(r_boot, 0.025)),
            "recall_ci_high": float(np.quantile(r_boot, 0.975)),
            "mean_completion_tokens": float(t_arr.mean()),
            "tokens_ci_low": float(np.quantile(t_boot, 0.025)),
            "tokens_ci_high": float(np.quantile(t_boot, 0.975)),
        }
        per_instance[arm] = {i: {"recall": rec[i], "completion_tokens": tok[i]} for i in ids}

    lens, rtok = per_instance["G3"], per_instance["Repeat_tok"]
    deltas = {i: lens[i]["recall"] - rtok[i]["recall"] for i in sorted(set(lens) & set(rtok))}
    by_source: dict[str, Any] = {}
    for src in SOURCE_ORDER:
        vals = [d for i, d in deltas.items() if source_group(i) == src]
        row: dict[str, Any] = {
            "n_instances": len(vals),
            "n_cells": sum(
                1 for (i, _m), c in cells.items() if source_group(i) == src and "Repeat_tok" in c
            ),
            "mean_pp": float(np.mean(vals)) * 100,
            "ci_reported": len(vals) >= MIN_INSTANCES_FOR_CI,
        }
        if row["ci_reported"]:
            boot = clustered_paired_bootstrap_ci(vals, n_boot=n_boot, seed=seed)
            row["ci_low_pp"] = float(boot["ci_low"]) * 100
            row["ci_high_pp"] = float(boot["ci_high"]) * 100
        by_source[src] = row
    overall = clustered_paired_bootstrap_ci(list(deltas.values()), n_boot=n_boot, seed=seed)
    return {
        "unit": "instance (mean of the two single-run model cells)",
        "ci_method": f"instance-clustered percentile bootstrap, {n_boot} resamples",
        "min_instances_for_ci": MIN_INSTANCES_FOR_CI,
        "arms": arms,
        "per_instance": per_instance,
        "lenses_minus_repeat_tok": {
            "per_instance_pp": {i: d * 100 for i, d in deltas.items()},
            "by_source": by_source,
            "all_instances": {
                "n_instances": len(deltas),
                "mean_pp": float(overall["mean"]) * 100,
                "ci_low_pp": float(overall["ci_low"]) * 100,
                "ci_high_pp": float(overall["ci_high"]) * 100,
            },
        },
    }


def compute_revision_diagnostics(
    *,
    run_dir: Path,
    metrics_glm: dict[str, Any],
    e1: dict[str, Any],
    e3: dict[str, Any] | None,
    e7: dict[str, Any],
) -> dict[str, Any]:
    det = compute_detection_frequency(run_dir)
    rows = _cell_recall_rows(metrics_glm)
    source_rows: list[dict[str, Any]] = []
    for src in ("CISA", "SL5-Disg", "RAND-SL3"):
        sub = [r for r in rows if r["source"] == src]
        insts = sorted({str(r["instance_id"]) for r in sub})
        source_rows.append(
            {
                "source": src,
                "n_instances": len(insts),
                "n_cells": len(sub),
                "repeat_recall": float(np.mean([r["G1"] for r in sub])),
                "probe_recall": float(np.mean([r["G2"] for r in sub])),
                "lenses_recall": float(np.mean([r["G3"] for r in sub])),
                "probe_minus_repeat_pp": float(np.mean([r["G2"] - r["G1"] for r in sub])) * 100.0,
                "lenses_minus_repeat_pp": float(np.mean([r["G3"] - r["G1"] for r in sub])) * 100.0,
            }
        )
    source_contrasts = {
        "probe_vs_repeat": _clustered_contrast(rows, "probe_minus_repeat"),
        "lenses_vs_repeat": _clustered_contrast(rows, "lenses_minus_repeat"),
        "lenses_vs_probe": _clustered_contrast(rows, "lenses_minus_probe"),
    }

    # Exact Clopper-Pearson intervals for the two Q1 strata emphasized in the paper.
    held = [c for c in (e7.get("per_cell") or []) if c.get("instance_id") != "facility_a_named"]
    le = [c for c in held if int(c.get("q1", 0)) <= 2]
    ge = [c for c in held if int(c.get("q1", 0)) >= 3]
    le_fail = sum(1 for c in le if not bool(c.get("ucl_ge_s_true")))
    ge_fail = sum(1 for c in ge if not bool(c.get("ucl_ge_s_true")))
    ci_le = clopper_pearson_ci(le_fail, len(le)) if le else (math.nan, math.nan)
    ci_ge = clopper_pearson_ci(ge_fail, len(ge)) if ge else (math.nan, math.nan)
    ratios = [
        float(c.get("ucl", c.get("ci_high", 0.0))) / float(c["s_true"])
        for c in ge
        if float(c.get("ucl", c.get("ci_high", 0.0)) or 0) > 0 and float(c.get("s_true", 0)) > 0
    ]

    def _src_name(iid: str) -> str:
        if iid.startswith("cisa_"):
            return "cisa"
        if iid == "facility_a_disguised":
            return "sl5_disg"
        return "rand_sl3"

    missed_share_cells: dict[str, float | None] = {}
    missed_by_source: dict[str, list[float]] = defaultdict(list)
    for c in held:
        denom = float(c["s_true"]) - float(c["s_obs"])
        share = None
        if denom > 0:
            share = (float(c["chao2"]) - float(c["s_obs"])) / denom
            missed_by_source[_src_name(str(c["instance_id"]))].append(float(share))
        key = f"{c['instance_id']}|{c['model_role']}"
        missed_share_cells[key] = round(float(share), 4) if share is not None else None
    missed_medians = {
        src: round(float(np.median(vals)), 4)
        for src, vals in sorted(missed_by_source.items())
        if vals
    }

    # E3 standard error across cells of each method's three-seed mean difference.
    e3_se: dict[str, Any] = {}
    if e3:
        grouped: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        for c in e3.get("cells") or []:
            if int(c.get("n_seeds", 0)) >= 3:
                grouped[(str(c["instance_id"]), str(c["model_role"]))][str(c["geometry"])] = float(
                    c["mean_recall"]
                )
        diffs = {"probe_minus_repeat": [], "lenses_minus_repeat": []}
        for vals in grouped.values():
            if {"G1", "G2", "G3"}.issubset(vals):
                diffs["probe_minus_repeat"].append(vals["G2"] - vals["G1"])
                diffs["lenses_minus_repeat"].append(vals["G3"] - vals["G1"])
        for key, vals in diffs.items():
            arr = np.asarray(vals, dtype=float)
            e3_se[key] = {
                "n_cells": len(arr),
                "mean": float(arr.mean()),
                "se_across_cells": float(arr.std(ddof=1) / math.sqrt(len(arr)))
                if len(arr) > 1
                else None,
            }

    return {
        "note": "Computed from frozen artifacts only; no new labels or model calls.",
        "derived_bounds": {
            "chao2_q1le2_max_extra_richness_t10": 0.9
            * max((2.0**2) / (2.0 * 1.0), (2.0 * 1.0) / 2.0),
            "zero_hits_in_10_upper95_per_call_probability": 1.0 - (0.05 ** (1.0 / 10.0)),
        },
        "repeat_detection_frequency": det,
        "source_recall_table": source_rows,
        "per_instance_gains": compute_per_instance_gains(metrics_glm),
        "e1_efficiency": compute_e1_efficiency(run_dir.parent / "exp_e1", metrics_glm),
        "source_clustered_contrasts": source_contrasts,
        "chao2_exact_intervals": {
            "q1_le2": {
                "fail": le_fail,
                "n": len(le),
                "cp95_low": ci_le[0],
                "cp95_high": ci_le[1],
            },
            "q1_ge3": {
                "fail": ge_fail,
                "n": len(ge),
                "cp95_low": ci_ge[0],
                "cp95_high": ci_ge[1],
            },
            "q1_ge3_median_ucl_over_s_true": float(np.median(ratios)) if ratios else None,
            "q1_ge3_ucl_over_s_true": ratios,
            "missed_share_per_cell": missed_share_cells,
            "missed_share_median_by_source": missed_medians,
        },
        "e1_token_contrasts": {
            "probe_vs_repeat_tok": (e1.get("contrasts") or {}).get("probe_vs_repeat_tok"),
            "lenses_vs_repeat_tok": (e1.get("contrasts") or {}).get("lenses_vs_best_passive"),
            "lenses_vs_probe": None,
        },
        "e3_mean_difference_se": e3_se,
    }


def write_source_table(rows: list[dict[str, Any]], out_paths: list[Path]) -> None:
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Source & Instances & Repeat & Probe & Lenses & Probe $-$ Repeat & Lenses $-$ Repeat \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['source']} & {r['n_instances']} & {100 * r['repeat_recall']:.1f}\\% & "
            f"{100 * r['probe_recall']:.1f}\\% & {100 * r['lenses_recall']:.1f}\\% & "
            f"${r['probe_minus_repeat_pp']:+.1f}$~pp & ${r['lenses_minus_repeat_pp']:+.1f}$~pp \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    text = "\n".join(lines)
    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
