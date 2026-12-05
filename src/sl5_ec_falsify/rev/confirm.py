"""Confirmatory analysis: every pre-registered number, from one function.

`analyse` takes scored cells keyed by (instance, model, arm). The arms are:
  Repeat                      first ten calls of the Repeat stream
  Probe, Lenses, Lenses_neutral
  Repeat_tok_<arm>            Repeat stream prefix matched per cell to <arm>'s completion tokens
  Repeat_long                 first thirty Repeat calls (pre-specified subset of bundles only)
  Adaptive                    FW2 policy, model "both" (only if the arm was adopted)
The unit of inference is the bundle. Primary tests are Holm-corrected at alpha = 0.05.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sps

from sl5_ec_falsify.estimators import chao2
from sl5_ec_falsify.oracles import SecurityInstance
from sl5_ec_falsify.rev import dev
from sl5_ec_falsify.rev.data import CellScore, Judgments, iter_cell_files, score_cell
from sl5_ec_falsify.rev.facts import Facts
from sl5_ec_falsify.rev.frontier import run_fw2, run_fw4
from sl5_ec_falsify.rev.stats import (
    cluster_mean_ci,
    cp_interval,
    holm,
    ratio_bootstrap_ci,
    signflip_p,
)

Key = tuple[str, str, str]
MODELS = ("M1", "M2")
ALPHA = 0.05
METHOD_ARMS = ("Repeat", "Probe", "Lenses", "Lenses_neutral")
MATCH_ARMS = ("Probe", "Lenses", "Lenses_neutral")
MAX_INVALID_ROUNDS = 2  # a cell with more invalid rounds among its first ten is excluded
P4_THRESHOLD_AS_IS = 0.45
P4_THRESHOLD_EXCL = 0.40
POOLED_SOURCES = ("Repeat", "Probe", "Lenses_neutral")
ARM_OF_GEOM = {
    "G1": "Repeat_stream",
    "G2": "Probe",
    "G3": "Lenses",
    "Lenses_neutral": "Lenses_neutral",
    "Adaptive": "Adaptive",
}


# ---------------------------------------------------------------------------
# Loading a confirmatory run directory
# ---------------------------------------------------------------------------
def _prefix(cell: dict[str, Any], k: int) -> dict[str, Any]:
    out = dict(cell)
    out["rounds"] = cell["rounds"][:k]
    return out


def matched_prefix_length(stream_tokens: list[int], target: int, min_calls: int = 10) -> int:
    """Smallest number of Repeat calls (at least `min_calls`) whose completion tokens reach
    `target`; the whole stream if it never does."""
    total = 0
    for k, tok in enumerate(stream_tokens, start=1):
        total += tok
        if k >= min_calls and total >= target:
            return k
    return len(stream_tokens)


def load_run(
    run_dir: Path, instances: dict[str, SecurityInstance]
) -> tuple[dict[Key, CellScore], dict[str, Any]]:
    """Score a confirmatory run directory and derive the Repeat prefixes."""
    judg = Judgments(run_dir, "primary")
    raw: dict[Key, tuple[str, dict[str, Any]]] = {}
    for stem, cell in iter_cell_files(run_dir):
        if cell["instance_id"] not in instances:
            continue
        arm = ARM_OF_GEOM.get(str(cell["geometry"]))
        if arm is None:
            continue
        model = (
            "both"
            if "+" in str(cell.get("model_role", ""))
            else ("M1" if str(cell["model_role"]).startswith("M1") else "M2")
        )
        raw[(cell["instance_id"], model, arm)] = (stem, cell)
    cells: dict[Key, CellScore] = {}
    info: dict[str, Any] = {"excluded_cells": [], "unmatched_prefixes": [], "prefix_calls": {}}

    def score(key: Key, arm_name: str, cell: dict[str, Any], stem: str) -> None:
        tmap, crit = judg.get(stem, raw[key][1])
        if crit is None:
            info["excluded_cells"].append([*key[:2], arm_name, "not judged"])
            return
        first_ten = cell["rounds"][:10]
        invalid = sum(1 for r in first_ten if not r.get("valid_json"))
        if invalid > MAX_INVALID_ROUNDS or len(first_ten) < 10:
            info["excluded_cells"].append([*key[:2], arm_name, f"{invalid} invalid rounds"])
            return
        sc = score_cell(stem, cell, instances[key[0]], tmap, crit)
        sc.arm = arm_name
        cells[(key[0], key[1], arm_name)] = sc

    for key, (stem, cell) in raw.items():
        inst, model, arm = key
        if arm != "Repeat_stream":
            score(key, arm, cell, stem)
            continue
        score(key, "Repeat", _prefix(cell, 10), stem)
        if len(cell["rounds"]) >= 30:
            score(key, "Repeat_long", _prefix(cell, 30), stem)
        toks = [int(r.get("completion_tokens", 0) or 0) for r in cell["rounds"]]
        for target_arm in MATCH_ARMS:
            other = raw.get((inst, model, target_arm))
            if other is None:
                continue
            target = sum(int(r.get("completion_tokens", 0) or 0) for r in other[1]["rounds"])
            k = matched_prefix_length(toks, target)
            if sum(toks[:k]) < target:
                info["unmatched_prefixes"].append([inst, model, target_arm])
            info["prefix_calls"][f"{inst}|{model}|{target_arm}"] = k
            score(key, f"Repeat_tok_{target_arm}", _prefix(cell, k), stem)
    return cells, info


# ---------------------------------------------------------------------------
# Pre-registered hypotheses
# ---------------------------------------------------------------------------
def _bundle_deltas(
    cells: dict[Key, CellScore], arm_a: str, arm_b: str, metric: Any, model: str | None = None
) -> dict[str, float]:
    out: dict[str, float] = {}
    for inst in sorted({k[0] for k in cells}):
        vals = [
            metric(cells[(inst, m, arm_a)]) - metric(cells[(inst, m, arm_b)])
            for m in ([model] if model else MODELS)
            if (inst, m, arm_a) in cells and (inst, m, arm_b) in cells
        ]
        vals = [v for v in vals if v == v]
        if vals:
            out[inst] = float(np.mean(vals))
    return out


def _contrast(deltas: dict[str, float], alternative: str) -> dict[str, Any]:
    vals = list(deltas.values())
    ci = cluster_mean_ci(vals)
    return {
        **ci,
        "p": signflip_p(vals, alternative),
        "alternative": alternative,
        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
    }


def p1_chao2(cells: dict[Key, CellScore]) -> dict[str, Any]:
    """P1: in Repeat cells with Q1 <= 2, the Chao2 upper limit is below the true count."""
    rows = dev.chao2_rows(cells)
    by_bundle: dict[str, list[bool]] = {}
    for r in rows:
        if r["q1"] <= 2:
            by_bundle.setdefault(r["instance_id"], []).append(bool(r["ucl_below_truth"]))
    n = len(by_bundle)
    k = sum(all(v) for v in by_bundle.values())
    p = float(sps.binomtest(k, n, 0.5, alternative="greater").pvalue) if n else 1.0
    lo, hi = cp_interval(k, n) if n else (float("nan"), float("nan"))
    cells_q = [r for r in rows if r["q1"] <= 2]
    return {
        "n_bundles": n,
        "bundles_all_below": k,
        "p": p,
        "cp_low": lo,
        "cp_high": hi,
        "n_cells": len(cells_q),
        "cells_below": sum(r["ucl_below_truth"] for r in cells_q),
        "rows": rows,
    }


def p2_zero_coverage(cells: dict[Key, CellScore], instances: dict[str, SecurityInstance]) -> dict:
    """P2: on designed zero-coverage vectors Probe recall exceeds Repeat and Lenses-neutral."""

    def metric_for(inst_id: str) -> Any:
        gap = set(instances[inst_id].target_gap_ids)
        return lambda c: len(c.detected & gap) / len(gap)

    out: dict[str, Any] = {}
    for other in ("Repeat", "Lenses_neutral"):
        deltas = {}
        for inst in sorted({k[0] for k in cells}):
            if not instances[inst].target_gap_ids:
                continue  # only bundles built with zero-coverage vectors enter P2
            m = metric_for(inst)
            vals = [
                m(cells[(inst, mod, "Probe")]) - m(cells[(inst, mod, other)])
                for mod in MODELS
                if (inst, mod, "Probe") in cells and (inst, mod, other) in cells
            ]
            if vals:
                deltas[inst] = float(np.mean(vals))
        out[f"Probe_vs_{other}"] = _contrast(deltas, "greater")
    out["p"] = max(out["Probe_vs_Repeat"]["p"], out["Probe_vs_Lenses_neutral"]["p"])
    return out


def p3_lenses_neutral(cells: dict[Key, CellScore]) -> dict[str, Any]:
    """P3: Lenses-neutral against token-matched Repeat, per model, two-sided."""
    return {
        m: _contrast(
            _bundle_deltas(
                cells, "Lenses_neutral", "Repeat_tok_Lenses_neutral", lambda c: c.recall, model=m
            ),
            "two-sided",
        )
        for m in MODELS
    }


def p4_never_detected(cells: dict[Key, CellScore]) -> dict[str, Any]:
    """P4: share of truth items never seen in ten Repeat runs, as is and excluding items that
    no method found in any cell."""
    found_any: set[str] = set()
    for (_, _, arm), c in cells.items():
        if arm in METHOD_ARMS:
            found_any |= c.detected
    per: dict[str, list[float]] = {}
    for (inst, _, arm), c in cells.items():
        if arm != "Repeat":
            continue
        freq = c.inc.sum(axis=0)
        row = per.setdefault(inst, [0.0, 0.0, 0.0, 0.0])
        for oid, f in zip(c.oracle_ids, freq, strict=True):
            row[0] += float(f == 0)
            row[1] += 1.0
            if oid in found_any:
                row[2] += float(f == 0)
                row[3] += 1.0
    rows = list(per.values())
    as_is = ratio_bootstrap_ci([r[0] for r in rows], [r[1] for r in rows])
    excl = ratio_bootstrap_ci([r[2] for r in rows], [r[3] for r in rows])
    return {
        "as_is": as_is,
        "excl_never_found": excl,
        "n_never_found": len({o for c in cells.values() for o in c.oracle_ids} - found_any),
        "confirmed": bool(
            as_is["ci_low"] > P4_THRESHOLD_AS_IS and excl["ci_low"] > P4_THRESHOLD_EXCL
        ),
    }


def _covers(inc: np.ndarray, s_true: int) -> float:
    r = chao2(inc)
    return float(r.ci_low <= s_true <= r.ci_high)


def p5_pooled_sources(cells: dict[Key, CellScore]) -> dict[str, Any]:
    """P5 (FW1): Chao2 on calls pooled over Repeat, Probe and Lenses-neutral of both models
    covers the true count in more bundles than Chao2 on Repeat alone."""
    deltas: dict[str, float] = {}
    pooled_cov, alone_cov = [], []
    for inst in sorted({k[0] for k in cells}):
        src = [cells[(inst, m, a)] for a in POOLED_SOURCES for m in MODELS if (inst, m, a) in cells]
        if len(src) != len(POOLED_SOURCES) * len(MODELS):
            continue
        s_true = src[0].s_true
        pooled = _covers(np.vstack([c.inc for c in src]), s_true)
        alone = float(np.mean([_covers(cells[(inst, m, "Repeat")].inc, s_true) for m in MODELS]))
        deltas[inst] = pooled - alone
        pooled_cov.append(pooled)
        alone_cov.append(alone)
    out = _contrast(deltas, "greater")
    out.update(
        pooled_coverage=float(np.mean(pooled_cov)) if pooled_cov else float("nan"),
        alone_coverage=float(np.mean(alone_cov)) if alone_cov else float("nan"),
        pooled_covered=int(sum(pooled_cov)),
        n_bundles=len(pooled_cov),
    )
    # Secondary, budget-matched: bundles that also have a thirty-call Repeat stream per model
    sub_p, sub_d = [], []
    for inst in deltas:
        if all((inst, m, "Repeat_long") in cells for m in MODELS):
            s_true = cells[(inst, "M1", "Repeat")].s_true
            sub_p.append(
                _covers(np.vstack([cells[(inst, m, "Repeat_long")].inc for m in MODELS]), s_true)
            )
            src = [cells[(inst, m, a)] for a in POOLED_SOURCES for m in MODELS]
            sub_d.append(_covers(np.vstack([c.inc for c in src]), s_true))
    out["budget_matched_subset"] = {
        "n_bundles": len(sub_p),
        "passive_covered": int(sum(sub_p)),
        "diverse_covered": int(sum(sub_d)),
    }
    return out


def p6_adaptive(cells: dict[Key, CellScore]) -> dict[str, Any] | None:
    """P6 (FW2): the adaptive policy's recall exceeds the two-model union of Repeat, of Probe
    and of Lenses-neutral at the same twenty calls."""
    adaptive = {i: c for (i, m, a), c in cells.items() if a == "Adaptive"}
    if not adaptive:
        return None
    out: dict[str, Any] = {}
    for arm in ("Repeat", "Probe", "Lenses_neutral"):
        deltas = {}
        for inst, c in adaptive.items():
            if all((inst, m, arm) in cells for m in MODELS):
                union = set().union(*[cells[(inst, m, arm)].detected for m in MODELS])
                deltas[inst] = c.recall - len(union) / c.s_true
        out[f"Adaptive_vs_{arm}"] = _contrast(deltas, "greater")
    out["p"] = max(v["p"] for v in out.values())
    return out


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------
def analyse(
    cells: dict[Key, CellScore],
    instances: dict[str, SecurityInstance],
    *,
    prefix: str = "Cf",
    source_file: str = "results/summary/rev_confirm.json",
    info: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Facts]:
    facts = Facts(source_file)
    p = prefix.lower()
    bundles = sorted({k[0] for k in cells})
    out: dict[str, Any] = {"n_bundles": len(bundles), "load_info": info or {}}
    facts.num(f"{p}_bundles", f"Rv{prefix}Bundles", len(bundles))
    facts.num(
        f"{p}_excluded_cells",
        f"Rv{prefix}ExcludedCells",
        len((info or {}).get("excluded_cells", [])),
    )
    facts.num(
        f"{p}_unmatched_prefixes",
        f"Rv{prefix}UnmatchedPrefixes",
        len((info or {}).get("unmatched_prefixes", [])),
    )

    p1 = p1_chao2(cells)
    p2 = p2_zero_coverage(cells, instances)
    p3 = p3_lenses_neutral(cells)
    p4 = p4_never_detected(cells)
    p5 = p5_pooled_sources(cells)
    p6 = p6_adaptive(cells)
    raw = {
        "P1": p1["p"],
        "P2": p2["p"],
        "P3_M1": p3["M1"]["p"],
        "P3_M2": p3["M2"]["p"],
        "P5": p5["p"],
    }
    if p6 is not None:
        raw["P6"] = p6["p"]
    adj = holm(raw)
    out["primary"] = {
        "raw_p": raw,
        "holm_p": adj,
        "alpha": ALPHA,
        "confirmed": {k: bool(v <= ALPHA) for k, v in adj.items()},
    }
    out.update(P1={k: v for k, v in p1.items() if k != "rows"}, P2=p2, P3=p3, P4=p4, P5=p5, P6=p6)
    out["chao2_cells"] = p1["rows"]
    for name, pv in adj.items():
        tag = name.replace("_M1", "MOne").replace("_M2", "MTwo").replace("P", "P")
        tag = {
            "P1": "POne",
            "P2": "PTwo",
            "P3MOne": "PThreeMOne",
            "P3MTwo": "PThreeMTwo",
            "P5": "PFive",
            "P6": "PSix",
        }[tag]
        facts.pval(f"{p}_{name}_p_raw".lower(), f"Rv{prefix}{tag}PRaw", raw[name])
        facts.pval(f"{p}_{name}_p_holm".lower(), f"Rv{prefix}{tag}PHolm", pv)
        verdict = "confirmed" if pv <= ALPHA else "not confirmed"
        if name.startswith("P3"):
            verdict = "difference detected" if pv <= ALPHA else "no difference detected"
        facts.text(f"{p}_{name}_verdict".lower(), f"Rv{prefix}{tag}Verdict", verdict)
    facts.num(f"{p}_primary_tests", f"Rv{prefix}PrimaryTests", len(adj))
    # P1
    facts.frac(
        f"{p}_p1_bundles", f"Rv{prefix}POneBundlesFrac", p1["bundles_all_below"], p1["n_bundles"]
    )
    facts.frac(f"{p}_p1_cells", f"Rv{prefix}POneCellsFrac", p1["cells_below"], p1["n_cells"])
    if p1["n_bundles"]:
        facts.pct_ci(f"{p}_p1_cp", f"Rv{prefix}POneCP", p1["cp_low"], p1["cp_high"])
    # P2
    for other, tag in (("Repeat", "Repeat"), ("Lenses_neutral", "LensesNeutral")):
        row = p2[f"Probe_vs_{other}"]
        facts.pp(
            f"{p}_p2_probe_vs_{other}_delta".lower(),
            f"Rv{prefix}PTwoProbeVs{tag}Delta",
            row["mean"],
            n=row["n"],
        )
        facts.pp_ci(
            f"{p}_p2_probe_vs_{other}_ci".lower(),
            f"Rv{prefix}PTwoProbeVs{tag}CI",
            row["ci_low"],
            row["ci_high"],
        )
        facts.pval(f"{p}_p2_probe_vs_{other}_p".lower(), f"Rv{prefix}PTwoProbeVs{tag}P", row["p"])
    # P3
    for m, tag in (("M1", "MOne"), ("M2", "MTwo")):
        row = p3[m]
        facts.pp(
            f"{p}_p3_{m}_delta".lower(), f"Rv{prefix}PThree{tag}Delta", row["mean"], n=row["n"]
        )
        facts.pp_ci(
            f"{p}_p3_{m}_ci".lower(), f"Rv{prefix}PThree{tag}CI", row["ci_low"], row["ci_high"]
        )
    # P4
    for key, tag in (("as_is", "AsIs"), ("excl_never_found", "Excl")):
        row = p4[key]
        facts.pct(f"{p}_p4_{key}".lower(), f"Rv{prefix}PFour{tag}", row["ratio"], n=row["n"])
        facts.pct_ci(
            f"{p}_p4_{key}_ci".lower(), f"Rv{prefix}PFour{tag}CI", row["ci_low"], row["ci_high"]
        )
    facts.text(
        f"{p}_p4_verdict",
        f"Rv{prefix}PFourVerdict",
        "confirmed" if p4["confirmed"] else "not confirmed",
    )
    facts.num(f"{p}_p4_never_found", f"Rv{prefix}PFourNeverFoundN", p4["n_never_found"])
    # P5
    facts.pct(
        f"{p}_p5_pooled_cover",
        f"Rv{prefix}PFivePooledCover",
        p5["pooled_coverage"],
        n=p5["n_bundles"],
    )
    facts.pct(
        f"{p}_p5_alone_cover", f"Rv{prefix}PFiveAloneCover", p5["alone_coverage"], n=p5["n_bundles"]
    )
    facts.pp(f"{p}_p5_delta", f"Rv{prefix}PFiveDelta", p5["mean"], n=p5["n"])
    facts.pp_ci(f"{p}_p5_ci", f"Rv{prefix}PFiveCI", p5["ci_low"], p5["ci_high"])
    sub = p5["budget_matched_subset"]
    facts.num(f"{p}_p5_subset_n", f"Rv{prefix}PFiveSubsetN", sub["n_bundles"])
    facts.frac(
        f"{p}_p5_subset_passive",
        f"Rv{prefix}PFiveSubsetPassiveFrac",
        sub["passive_covered"],
        sub["n_bundles"],
    )
    facts.frac(
        f"{p}_p5_subset_diverse",
        f"Rv{prefix}PFiveSubsetDiverseFrac",
        sub["diverse_covered"],
        sub["n_bundles"],
    )
    # P6
    if p6 is not None:
        for arm in ("Repeat", "Probe", "Lenses_neutral"):
            row = p6[f"Adaptive_vs_{arm}"]
            tag = dev.ARM_TAG[arm]
            facts.pp(
                f"{p}_p6_vs_{arm}_delta".lower(),
                f"Rv{prefix}PSixVs{tag}Delta",
                row["mean"],
                n=row["n"],
            )
            facts.pp_ci(
                f"{p}_p6_vs_{arm}_ci".lower(),
                f"Rv{prefix}PSixVs{tag}CI",
                row["ci_low"],
                row["ci_high"],
            )
            facts.pval(f"{p}_p6_vs_{arm}_p".lower(), f"Rv{prefix}PSixVs{tag}P", row["p"])

    # ---- Secondary and exploratory descriptives (same code as the development set) ----
    out["arms"] = {}
    for arm in (*METHOD_ARMS, *(f"Repeat_tok_{a}" for a in MATCH_ARMS)):
        if any(k[2] == arm for k in cells):
            summ = dev.arm_summary(cells, arm)
            out["arms"][arm] = summ
            dev.register_arm(facts, prefix, summ)
    out["contrasts"] = {}
    for a, b in (
        ("Probe", "Repeat"),
        ("Lenses", "Repeat"),
        ("Lenses_neutral", "Repeat"),
        ("Lenses_neutral", "Lenses"),
        ("Probe", "Repeat_tok_Probe"),
        ("Lenses", "Repeat_tok_Lenses"),
        ("Lenses_neutral", "Repeat_tok_Lenses_neutral"),
    ):
        if a in out["arms"] and b in out["arms"]:
            out["contrasts"][f"{a}_vs_{b}"] = dev.register_contrast(facts, prefix, cells, a, b)
    methods = tuple(a for a in METHOD_ARMS if a in out["arms"])
    out["never_detected"] = dev.never_detected(facts, cells, methods, prefix=prefix)
    out["zero_coverage"] = dev.zero_coverage(
        facts,
        cells,
        methods,
        (
            ("Probe", "Repeat"),
            ("Probe", "Lenses_neutral"),
            ("Lenses", "Repeat"),
            ("Lenses_neutral", "Repeat"),
        ),
        instances,
        prefix=prefix,
    )
    out["chao2_calibration"] = dev.chao2_calibration(facts, p1["rows"], prefix=prefix)
    out["q1_vs_recall"] = dev.q1_vs_recall(facts, p1["rows"], prefix=prefix)
    out["accumulation"] = dev.accumulation_by_family(facts, cells, prefix=prefix)
    out["lens_named_split"] = dev.lens_named_split(
        facts, cells, "Lenses", f"{prefix}Orig", instances
    )
    out["lens_neutral_named_split"] = dev.lens_named_split(
        facts, cells, "Lenses_neutral", f"{prefix}Neutral", instances
    )
    out["union_recall"] = run_fw4(
        facts, cells, {"diverse_all": METHOD_ARMS}, prefix=f"{prefix}Union"
    )
    adaptive = {i: c for (i, m, a), c in cells.items() if a == "Adaptive"}
    if adaptive:
        out["adaptive"] = run_fw2(facts, cells, adaptive, prefix=f"{prefix}Ad")
    out["facts"] = facts.rows
    return out, facts


def dump(out: dict[str, Any]) -> str:
    return json.dumps(out, indent=1, default=float)
