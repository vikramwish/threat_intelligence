"""Development-set analyses computed from raw cells (audit findings F02-F12, G1-G6)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sl5_ec_falsify.estimators import hypergeometric_lcl
from sl5_ec_falsify.rev.data import (
    LENS_NAMED_CATEGORIES,
    RUNS,
    CellScore,
    dev_instance_ids,
    dev_instances,
    family_of,
    score_run,
)
from sl5_ec_falsify.rev.facts import Facts
from sl5_ec_falsify.rev.stats import (
    chao2_summary,
    cluster_contrast,
    cp_interval,
    expected_accumulation,
    spearman,
)

MODELS = ("M1", "M2")
FAMILIES = ("CISA", "SL5-Disg", "RAND-SL3")
FAM_TAG = {"CISA": "CISA", "SL5-Disg": "SLFive", "RAND-SL3": "RAND"}
ARM_TAG = {
    "Repeat": "Repeat",
    "Probe": "Probe",
    "Lenses": "Lenses",
    "Lenses_neutral": "LensesNeutral",
    "Repeat_hot": "RepeatHot",
    "Repeat_VS": "RepeatVS",
    "Repeat_tok": "RepeatTok",
    "Probe_noexcl": "ProbeNoExcl",
    "Probe_randexcl": "ProbeRandExcl",
    "Adaptive": "Adaptive",
    "Repeat_tok_Probe": "RepeatTokProbe",
    "Repeat_tok_Lenses": "RepeatTokLenses",
    "Repeat_tok_Lenses_neutral": "RepeatTokLensesNeutral",
    "Repeat_long": "RepeatLong",
}
MODEL_TAG = {"M1": "MOne", "M2": "MTwo", None: ""}
Key = tuple[str, str, str]  # (instance, model, arm)


@dataclass(frozen=True)
class JudgeSource:
    """Where to find the cells of one run and the judge outputs used to score them."""

    run: str
    judge_dir: Path | None = None
    slot: str = "primary"


LEGACY_JUDGING = (
    JudgeSource("sprint_main", slot="secondary"),
    JudgeSource("exp_e1"),
    JudgeSource("exp_e2"),
    JudgeSource("exp_e3"),
)


def load_cells(sources: tuple[JudgeSource, ...]) -> dict[tuple[str, str, str, int], CellScore]:
    """Seed-aware cell table keyed by (instance, model, arm, seed) for development instances."""
    dev_ids = set(dev_instance_ids())
    out: dict[tuple[str, str, str, int], CellScore] = {}
    for src in sources:
        run_dir = RUNS / src.run
        if not run_dir.exists():
            continue
        for c in score_run(run_dir, src.judge_dir, slot=src.slot):
            if c.instance_id in dev_ids:
                out[(c.instance_id, c.model, c.arm, c.seed)] = c
    return out


def seed1(cells: dict[tuple[str, str, str, int], CellScore]) -> dict[Key, CellScore]:
    return {(i, m, a): c for (i, m, a, s), c in cells.items() if s == 1}


def paired_deltas(
    cells: dict[Key, CellScore],
    arm_a: str,
    arm_b: str,
    *,
    model: str | None = None,
    instances: list[str] | None = None,
    metric: Any = None,
) -> list[float]:
    """Per-instance mean (over models) of metric(arm_a) - metric(arm_b); unit = instance."""
    fn = metric or (lambda c: c.recall)
    out: list[float] = []
    for inst in instances or sorted({k[0] for k in cells}):
        vals = [
            fn(cells[(inst, m, arm_a)]) - fn(cells[(inst, m, arm_b)])
            for m in ([model] if model else MODELS)
            if (inst, m, arm_a) in cells and (inst, m, arm_b) in cells
        ]
        vals = [v for v in vals if v == v]
        if vals:
            out.append(float(np.mean(vals)))
    return out


def _mean(vals: list[float]) -> float:
    vals = [v for v in vals if v == v]
    return float(np.mean(vals)) if vals else float("nan")


def arm_summary(cells: dict[Key, CellScore], arm: str) -> dict[str, Any]:
    rows = [c for (_, _, a), c in cells.items() if a == arm]
    out: dict[str, Any] = {"arm": arm, "n_cells": len(rows)}
    for tag, sub in (("all", rows), *[(m, [c for c in rows if c.model == m]) for m in MODELS]):
        out[tag] = {
            "n_cells": len(sub),
            "recall": _mean([c.recall for c in sub]),
            "off_oracle_or_rejected": _mean([c.off_oracle_or_rejected_rate for c in sub]),
            "critic_rejection": _mean([c.critic_rejection_rate for c in sub]),
            "calls": _mean([c.calls for c in sub]),
            "completion_tokens": _mean([c.completion_tokens for c in sub]),
        }
    return out


def register_arm(facts: Facts, prefix: str, summ: dict[str, Any]) -> None:
    tag = ARM_TAG[summ["arm"]]
    for mkey, mtag in (("all", ""), ("M1", "MOne"), ("M2", "MTwo")):
        row = summ[mkey]
        if not row["n_cells"]:
            continue
        base_k, base_m = f"{prefix}_{summ['arm']}_{mkey}".lower(), f"Rv{prefix}{tag}"
        n = row["n_cells"]
        facts.pct(f"{base_k}_recall", f"{base_m}Recall{mtag}", row["recall"], n=n)
        facts.pct(
            f"{base_k}_offoracle", f"{base_m}OffOracle{mtag}", row["off_oracle_or_rejected"], n=n
        )
        facts.pct(f"{base_k}_criticrej", f"{base_m}CriticRej{mtag}", row["critic_rejection"], n=n)
        facts.num(f"{base_k}_calls", f"{base_m}Calls{mtag}", row["calls"], d=1, n=n)
        facts.add(
            f"{base_k}_tok",
            f"{base_m}TokK{mtag}",
            round(row["completion_tokens"]),
            f"{row['completion_tokens'] / 1000.0:.1f}k",
            n=n,
        )


def register_contrast(
    facts: Facts,
    prefix: str,
    cells: dict[Key, CellScore],
    arm_a: str,
    arm_b: str,
    *,
    per_model: bool = True,
    instances: list[str] | None = None,
    suffix: str = "",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model in (None, *MODELS) if per_model else (None,):
        deltas = paired_deltas(cells, arm_a, arm_b, model=model, instances=instances)
        if len(deltas) < 2:
            continue
        res = cluster_contrast(deltas)
        out[model or "all"] = res
        k = f"{prefix}_{arm_a}_vs_{arm_b}_{model or 'all'}{suffix}".lower()
        m = f"Rv{prefix}{ARM_TAG[arm_a]}Vs{ARM_TAG[arm_b]}{MODEL_TAG[model]}{suffix}"
        facts.pp(f"{k}_delta", f"{m}Delta", res["mean"], n=res["n"])
        facts.pp_ci(f"{k}_ci", f"{m}CI", res["ci_low"], res["ci_high"])
        facts.pval(f"{k}_p", f"{m}P", res["p"])
    return out


def family_table(cells: dict[Key, CellScore], arms: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = []
    for fam in FAMILIES:
        insts = sorted({k[0] for k in cells if family_of(k[0]) == fam})
        row: dict[str, Any] = {"family": fam, "n_instances": len(insts)}
        for arm in arms:
            row[arm] = _mean(
                [c.recall for (i, _, a), c in cells.items() if a == arm and i in insts]
            )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# F02: results under the prompts in force on 2026-11-24 (before the CISA rewrite)
# ---------------------------------------------------------------------------
def original_prompt_results(facts: Facts) -> dict[str, Any]:
    run = RUNS / "sprint_heldout_20261124"
    if not run.exists():
        return {}
    cells = {
        (c.instance_id, c.model, c.arm): c
        for c in score_run(run, slot="secondary")
        if family_of(c.instance_id) == "CISA"
    }
    valid = {}
    import json

    for stem_path in sorted(run.glob("cisa_*_G2.json")):
        payload = json.loads(stem_path.read_text(encoding="utf-8"))
        valid[stem_path.stem] = sum(1 for r in payload["rounds"] if r.get("valid_json"))
    out: dict[str, Any] = {"valid_probe_rounds": valid, "cells": {}}
    for arm in ("Repeat", "Probe", "Lenses"):
        out[arm] = _mean([c.recall for (_, _, a), c in cells.items() if a == arm])
        facts.pct(f"orig_cisa_{arm.lower()}_recall", f"RvOrigCISA{arm}Recall", out[arm], n=4)
    for k, c in cells.items():
        out["cells"]["|".join(k)] = {"s_obs": len(c.detected), "s_true": c.s_true}
    d_all = _mean(
        [
            cells[(i, m, "Probe")].recall - cells[(i, m, "Repeat")].recall
            for (i, m, a) in cells
            if a == "Probe"
        ]
    )
    d_m1 = _mean(
        [
            cells[(i, "M1", "Probe")].recall - cells[(i, "M1", "Repeat")].recall
            for (i, m, a) in cells
            if a == "Probe" and m == "M1"
        ]
    )
    out["probe_minus_repeat"] = d_all
    out["probe_minus_repeat_m1"] = d_m1
    facts.pp("orig_cisa_probe_minus_repeat", "RvOrigCISAProbeMinusRepeat", d_all, n=4)
    facts.pp("orig_cisa_probe_minus_repeat_m1", "RvOrigCISAProbeMinusRepeatMOne", d_m1, n=2)
    lb = cells[("cisa_aa26-204a", "M1", "Probe")]
    lbr = cells[("cisa_aa26-204a", "M1", "Repeat")]
    facts.frac("orig_laundry_m1_probe", "RvOrigLaundryMOneProbeFrac", len(lb.detected), lb.s_true)
    facts.frac(
        "orig_laundry_m1_repeat", "RvOrigLaundryMOneRepeatFrac", len(lbr.detected), lbr.s_true
    )
    m2_valid = [v for k, v in valid.items() if "M2" in k]
    facts.text(
        "orig_cisa_m2_probe_valid_rounds",
        "RvOrigCISAMTwoProbeValidRounds",
        " and ".join(str(v) for v in sorted(m2_valid)),
    )
    return out


# ---------------------------------------------------------------------------
# F05: Lenses gain split by whether the lens wording names the category
# ---------------------------------------------------------------------------
def lens_named_split(
    facts: Facts,
    cells: dict[Key, CellScore],
    lens_arm: str = "Lenses",
    tag: str = "",
    instances: dict[str, Any] | None = None,
) -> dict[str, Any]:
    insts = instances or dev_instances()
    out: dict[str, Any] = {}
    targets = sorted({k[0] for k in cells if family_of(k[0]) in ("SL5-Disg", "RAND-SL3")})
    for label, test in (
        ("named", lambda c: c in LENS_NAMED_CATEGORIES),
        ("other", lambda c: c not in LENS_NAMED_CATEGORIES),
    ):
        deltas = []
        for inst in targets:
            ids = {o.item_id for o in insts[inst].oracle_items if test(o.category)}
            if not ids:
                continue
            per_model = []
            for m in MODELS:
                if (inst, m, lens_arm) in cells and (inst, m, "Repeat") in cells:
                    a = len(cells[(inst, m, lens_arm)].detected & ids) / len(ids)
                    b = len(cells[(inst, m, "Repeat")].detected & ids) / len(ids)
                    per_model.append(a - b)
            if per_model:
                deltas.append(float(np.mean(per_model)))
        if len(deltas) < 2:
            continue
        res = cluster_contrast(deltas)
        out[label] = res
        cap = label.capitalize()
        facts.pp(
            f"lens{tag}_split_{label}_delta", f"RvLens{tag}Split{cap}Delta", res["mean"], n=res["n"]
        )
        facts.pp_ci(
            f"lens{tag}_split_{label}_ci", f"RvLens{tag}Split{cap}CI", res["ci_low"], res["ci_high"]
        )
    return out


# ---------------------------------------------------------------------------
# F08: Repeat accumulation curves by family
# ---------------------------------------------------------------------------
def accumulation_by_family(
    facts: Facts, cells: dict[Key, CellScore], prefix: str = ""
) -> dict[str, Any]:
    curves: dict[str, list[list[float]]] = defaultdict(list)
    by_inst: dict[str, dict[str, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
    for (inst, _, arm), c in cells.items():
        if arm == "Repeat" and c.calls == 10:
            curve = expected_accumulation(c.inc)
            curves[family_of(inst)].append(curve)
            by_inst[family_of(inst)][inst].append(curve)
    out: dict[str, Any] = {}
    for fam in FAMILIES:
        if not curves[fam]:
            continue
        mean = np.mean(np.asarray(curves[fam]), axis=0)
        out[fam] = {"n_cells": len(curves[fam]), "mean_recall_by_call": [float(x) for x in mean]}
        inst_curves = np.asarray([np.mean(v, axis=0) for v in by_inst[fam].values()])
        out[fam]["n_instances"] = int(inst_curves.shape[0])
        if inst_curves.shape[0] >= 2:  # cluster bootstrap over instances
            rng = np.random.default_rng(20261206)
            idx = rng.integers(0, inst_curves.shape[0], size=(4000, inst_curves.shape[0]))
            boots = inst_curves[idx].mean(axis=1)
            out[fam]["ci_low"] = [float(x) for x in np.quantile(boots, 0.025, axis=0)]
            out[fam]["ci_high"] = [float(x) for x in np.quantile(boots, 0.975, axis=0)]
        t = FAM_TAG[fam]
        facts.pct(
            f"{prefix}accum_{t}_t5".lower(),
            f"Rv{prefix}Accum{t}AtFive",
            mean[4],
            n=len(curves[fam]),
        )
        facts.pct(
            f"{prefix}accum_{t}_t10".lower(),
            f"Rv{prefix}Accum{t}AtTen",
            mean[9],
            n=len(curves[fam]),
        )
        facts.pp(
            f"{prefix}accum_{t}_last".lower(),
            f"Rv{prefix}Accum{t}LastCallGain",
            mean[9] - mean[8],
            d=2,
        )
        facts.pp(
            f"{prefix}accum_{t}_5to10".lower(),
            f"Rv{prefix}Accum{t}FiveToTenGain",
            mean[9] - mean[4],
        )
    return out


# ---------------------------------------------------------------------------
# G1: never-detected share, as is and excluding items no method found in any cell
# ---------------------------------------------------------------------------
def never_detected(
    facts: Facts, cells: dict[Key, CellScore], method_arms: tuple[str, ...], prefix: str = "Dev"
) -> dict[str, Any]:
    found_anywhere: dict[str, set[str]] = defaultdict(set)
    for (inst, _, arm), c in cells.items():
        if arm in method_arms:
            found_anywhere[family_of(inst)] |= c.detected
    hist = np.zeros(11, dtype=int)
    zero = pairs = zero_reach = pairs_reach = 0
    by_family: dict[str, list[int]] = {f: [0] * 11 for f in FAMILIES}
    for (inst, _, arm), c in cells.items():
        if arm != "Repeat" or c.calls != 10:
            continue
        fam = family_of(inst)
        for oid, f in zip(c.oracle_ids, c.inc.sum(axis=0), strict=True):
            hist[int(f)] += 1
            by_family[fam][int(f)] += 1
            pairs += 1
            zero += int(f == 0)
            if oid in found_anywhere[fam]:
                pairs_reach += 1
                zero_reach += int(f == 0)
    unreachable = {
        fam: sorted(
            {o for (i, _, a), c in cells.items() if family_of(i) == fam for o in c.oracle_ids}
            - found_anywhere[fam]
        )
        for fam in FAMILIES
    }
    out = {
        "hist_0_to_10": hist.tolist(),
        "by_family": by_family,
        "n_pairs": pairs,
        "share_zero": zero / pairs if pairs else float("nan"),
        "n_pairs_excl_never_found": pairs_reach,
        "share_zero_excl_never_found": zero_reach / pairs_reach if pairs_reach else float("nan"),
        "never_found_by_any_method": unreachable,
    }
    p = prefix.lower()
    facts.pct(f"{p}_never_share", f"Rv{prefix}NeverShare", out["share_zero"], n=pairs)
    facts.pct(
        f"{p}_never_share_excl",
        f"Rv{prefix}NeverShareExcl",
        out["share_zero_excl_never_found"],
        n=pairs_reach,
    )
    facts.pct(f"{p}_ge8_share", f"Rv{prefix}GeEightShare", hist[8:].sum() / pairs, n=pairs)
    if hist[1]:
        facts.num(
            f"{p}_zero_singleton_ratio", f"Rv{prefix}ZeroSingletonRatio", hist[0] / hist[1], d=2
        )
    for fam in FAMILIES:
        h = by_family[fam]
        if sum(h):
            t = FAM_TAG[fam]
            facts.pct(
                f"{p}_never_share_{t}".lower(), f"Rv{prefix}NeverShare{t}", h[0] / sum(h), n=sum(h)
            )
            facts.pct(
                f"{p}_ge8_share_{t}".lower(),
                f"Rv{prefix}GeEightShare{t}",
                sum(h[8:]) / sum(h),
                n=sum(h),
            )
            facts.num(
                f"{p}_never_found_n_{t}".lower(), f"Rv{prefix}NeverFoundN{t}", len(unreachable[fam])
            )
    return out


# ---------------------------------------------------------------------------
# Rescue of Repeat-invisible items: direct development evidence for tail exposure
# ---------------------------------------------------------------------------
def repeat_invisible_rescue(  # noqa: C901
    facts: Facts,
    seeded: dict[tuple[str, str, str, int], CellScore],
    seed1_cells: dict[Key, CellScore],
    instances: tuple[str, ...],
    arms: tuple[str, ...] = ("Probe", "Lenses", "Lenses_neutral"),
) -> dict[str, Any]:
    """How often an arm detects oracle items invisible in the first ten Repeat calls.

    The comparison set is deliberately conditional: for each instance/model cell, take the
    oracle items missed in Repeat seed 1 and ask whether another ten-call arm, or a fresh
    Repeat draw, ever detects them. Fresh Repeat uses the mean of seeds 2 and 3.
    """
    base: dict[tuple[str, str], dict[str, Any]] = {}
    for inst in instances:
        for model in MODELS:
            rep = seed1_cells.get((inst, model, "Repeat"))
            if rep is None or rep.calls != 10:
                continue
            invisible = set(rep.oracle_ids) - rep.detected
            if not invisible:
                continue
            row: dict[str, Any] = {
                "instance_id": inst,
                "family": family_of(inst),
                "model": model,
                "n_invisible": len(invisible),
            }
            for arm in arms:
                c = seed1_cells.get((inst, model, arm))
                if c is not None:
                    row[arm] = {
                        "n_rescued": len(invisible & c.detected),
                        "rate": len(invisible & c.detected) / len(invisible),
                    }
            fresh_rates = []
            fresh_counts = []
            for seed in (2, 3):
                c = seeded.get((inst, model, "Repeat", seed))
                if c is not None:
                    fresh_counts.append(len(invisible & c.detected))
                    fresh_rates.append(len(invisible & c.detected) / len(invisible))
            if fresh_rates:
                row["Repeat_fresh"] = {
                    "n_rescued": float(np.mean(fresh_counts)),
                    "rate": float(np.mean(fresh_rates)),
                    "by_seed": fresh_counts,
                }
            base[(inst, model)] = row

    rows = list(base.values())
    out: dict[str, Any] = {
        "instances": list(instances),
        "n_cells": len(rows),
        "n_invisible": sum(r["n_invisible"] for r in rows),
        "arms": {},
        "contrasts": {},
        "per_cell": rows,
    }
    if not rows:
        return out

    all_arms = ("Repeat_fresh", *arms)
    labels = {
        "Repeat_fresh": "RepeatFresh",
        "Probe": "Probe",
        "Lenses": "Lenses",
        "Lenses_neutral": "LensesNeutral",
    }
    for arm in all_arms:
        use = [r for r in rows if arm in r]
        if not use:
            continue
        num = sum(r[arm]["n_rescued"] for r in use)
        den = sum(r["n_invisible"] for r in use)
        pooled = num / den if den else float("nan")
        mean_cell = float(np.mean([r[arm]["rate"] for r in use]))
        fam_rows: dict[str, Any] = {}
        for fam in FAMILIES:
            sub = [r for r in use if r["family"] == fam]
            if not sub:
                continue
            fnum = sum(r[arm]["n_rescued"] for r in sub)
            fden = sum(r["n_invisible"] for r in sub)
            fam_rows[fam] = {
                "n_rescued": fnum,
                "n_invisible": fden,
                "rate": fnum / fden if fden else float("nan"),
            }
        model_rows: dict[str, Any] = {}
        for model in MODELS:
            sub = [r for r in use if r["model"] == model]
            if not sub:
                continue
            mnum = sum(r[arm]["n_rescued"] for r in sub)
            mden = sum(r["n_invisible"] for r in sub)
            model_rows[model] = {
                "n_rescued": mnum,
                "n_invisible": mden,
                "rate": mnum / mden if mden else float("nan"),
            }
        noncisa = [r for r in use if r["family"] != "CISA"]
        ncnum = sum(r[arm]["n_rescued"] for r in noncisa)
        ncden = sum(r["n_invisible"] for r in noncisa)
        noncisa_row = {
            "n_rescued": ncnum,
            "n_invisible": ncden,
            "rate": ncnum / ncden if ncden else float("nan"),
        }
        out["arms"][arm] = {
            "n_cells": len(use),
            "n_rescued": num,
            "n_invisible": den,
            "pooled_rate": pooled,
            "mean_cell_rate": mean_cell,
            "by_family": fam_rows,
            "by_model": model_rows,
            "noncisa": noncisa_row,
        }
        tag = labels[arm]
        facts.pct(f"rescue_{arm}_pooled".lower(), f"RvRescue{tag}Pct", pooled, n=den)
        facts.pct(
            f"rescue_{arm}_mean_cell".lower(),
            f"RvRescue{tag}MeanCellPct",
            mean_cell,
            n=len(use),
        )
        for model in MODELS:
            if model in model_rows:
                facts.pct(
                    f"rescue_{arm}_{model}".lower(),
                    f"RvRescue{tag}{MODEL_TAG[model]}Pct",
                    model_rows[model]["rate"],
                    n=model_rows[model]["n_invisible"],
                )
        if ncden:
            facts.pct(
                f"rescue_{arm}_noncisa".lower(),
                f"RvRescue{tag}NonCISAPct",
                noncisa_row["rate"],
                n=ncden,
            )
        if arm != "Repeat_fresh":
            facts.num(
                f"rescue_{arm}_n".lower(),
                f"RvRescue{tag}N",
                num,
                d=1 if isinstance(num, float) and not num.is_integer() else 0,
            )
    facts.num("rescue_invisible_n", "RvRescueInvisibleN", out["n_invisible"])
    facts.num("rescue_cells_n", "RvRescueCellsN", out["n_cells"])

    def _rate(row: dict[str, Any], arm: str) -> float | None:
        return row[arm]["rate"] if arm in row else None

    for arm in arms:
        deltas = []
        for inst in instances:
            vals = []
            for model in MODELS:
                row = base.get((inst, model))
                if row is None:
                    continue
                a, b = _rate(row, arm), _rate(row, "Repeat_fresh")
                if a is not None and b is not None:
                    vals.append(a - b)
            if vals:
                deltas.append(float(np.mean(vals)))
        if len(deltas) >= 2:
            res = cluster_contrast(deltas)
            out["contrasts"][f"{arm}_vs_Repeat_fresh"] = res
            tag = labels[arm]
            facts.pp(
                f"rescue_{arm}_vs_fresh_delta".lower(),
                f"RvRescue{tag}VsFreshDelta",
                res["mean"],
                n=res["n"],
            )
            facts.pp_ci(
                f"rescue_{arm}_vs_fresh_ci".lower(),
                f"RvRescue{tag}VsFreshCI",
                res["ci_low"],
                res["ci_high"],
            )
            facts.pval(f"rescue_{arm}_vs_fresh_p".lower(), f"RvRescue{tag}VsFreshP", res["p"])
    return out


# ---------------------------------------------------------------------------
# G3: recall on each RAND bundle's designed zero-coverage vectors
# ---------------------------------------------------------------------------
def zero_coverage(
    facts: Facts,
    cells: dict[Key, CellScore],
    arms: tuple[str, ...],
    contrasts: tuple[tuple[str, str], ...],
    instances: dict[str, Any] | None = None,
    prefix: str = "Dev",
) -> dict[str, Any]:
    insts = instances or dev_instances()
    bundles = sorted({k[0] for k in cells if family_of(k[0]) == "RAND-SL3"})
    per_bundle: dict[str, dict[str, Any]] = {}
    for b in bundles:
        gap = set(insts[b].target_gap_ids)
        if not gap:
            continue
        row: dict[str, Any] = {"n_zero_coverage": len(gap)}
        for arm in arms:
            vals = [
                len(cells[(b, m, arm)].detected & gap) / len(gap)
                for m in MODELS
                if (b, m, arm) in cells
            ]
            if vals:
                row[arm] = float(np.mean(vals))
        per_bundle[b] = row
    out: dict[str, Any] = {"per_bundle": per_bundle, "contrasts": {}}
    p = prefix.lower()
    ns = [r["n_zero_coverage"] for r in per_bundle.values()]
    if not ns:
        return out
    facts.num(f"{p}_zc_n_bundles", f"Rv{prefix}ZCBundles", len(ns))
    facts.num(f"{p}_zc_mean_n", f"Rv{prefix}ZCMeanN", float(np.mean(ns)), d=1)
    facts.text(f"{p}_zc_n_range", f"Rv{prefix}ZCNRange", f"{min(ns)}--{max(ns)}")
    for arm in arms:
        vals = [r[arm] for r in per_bundle.values() if arm in r]
        if vals:
            out[arm] = float(np.mean(vals))
            facts.pct(f"{p}_zc_{arm}".lower(), f"Rv{prefix}ZC{ARM_TAG[arm]}", out[arm], n=len(vals))
    for a, b in contrasts:
        deltas = [r[a] - r[b] for r in per_bundle.values() if a in r and b in r]
        if len(deltas) < 2:
            continue
        res = cluster_contrast(deltas)
        res["sd"] = float(np.std(deltas, ddof=1))
        out["contrasts"][f"{a}_vs_{b}"] = res
        k, m = f"{p}_zc_{a}_vs_{b}".lower(), f"Rv{prefix}ZC{ARM_TAG[a]}Vs{ARM_TAG[b]}"
        facts.pp(f"{k}_delta", f"{m}Delta", res["mean"], n=res["n"])
        facts.pp_ci(f"{k}_ci", f"{m}CI", res["ci_low"], res["ci_high"])
        facts.pval(f"{k}_p", f"{m}P", res["p"])
    return out


# ---------------------------------------------------------------------------
# Chao2 calibration on Repeat cells, G5 (Q1 vs recall) and F10 (Theorem 2 range)
# ---------------------------------------------------------------------------
def chao2_rows(cells: dict[Key, CellScore], arm: str = "Repeat") -> list[dict[str, Any]]:
    rows = []
    for (inst, model, a), c in sorted(cells.items()):
        if a != arm:
            continue
        s = chao2_summary(c.inc)
        s.update(
            instance_id=inst,
            model=model,
            family=family_of(inst),
            s_true=c.s_true,
            recall=c.recall,
            ucl_below_truth=bool(s["ucl"] < c.s_true),
            ci_covers=bool(s["lcl"] <= c.s_true <= s["ucl"]),
        )
        rows.append(s)
    return rows


def chao2_calibration(facts: Facts, rows: list[dict[str, Any]], prefix: str = "Dev") -> dict:
    p = prefix.lower()
    le = [r for r in rows if r["q1"] <= 2]
    ge = [r for r in rows if r["q1"] >= 3]
    out: dict[str, Any] = {"n_cells": len(rows)}
    facts.num(f"{p}_chao_cells", f"Rv{prefix}ChaoCells", len(rows))
    cover = sum(r["ci_covers"] for r in rows)
    facts.frac(f"{p}_chao_ci_cover", f"Rv{prefix}ChaoCICoverFrac", cover, len(rows))
    facts.pct(f"{p}_chao_ci_cover_pct", f"Rv{prefix}ChaoCICoverPct", cover / len(rows))
    reach = sum(not r["ucl_below_truth"] for r in rows)
    facts.pct(f"{p}_chao_ucl_reach_pct", f"Rv{prefix}ChaoUCLReachPct", reach / len(rows))
    for tag, name, sub in (("le2", "QLeTwo", le), ("ge3", "QGeThree", ge)):
        k = sum(r["ucl_below_truth"] for r in sub)
        lo, hi = cp_interval(k, len(sub))
        out[tag] = {"below": k, "n": len(sub), "cp_low": lo, "cp_high": hi}
        facts.frac(f"{p}_chao_{tag}_below", f"Rv{prefix}Chao{name}BelowFrac", k, len(sub))
        if sub:
            facts.pct(f"{p}_chao_{tag}_below_pct", f"Rv{prefix}Chao{name}BelowPct", k / len(sub))
            facts.pct_ci(f"{p}_chao_{tag}_below_cp", f"Rv{prefix}Chao{name}BelowCP", lo, hi)
    if ge:
        ratios = [r["ucl"] / r["s_true"] for r in ge]
        out["ge3_median_ucl_ratio"] = float(np.median(ratios))
        facts.add(
            f"{p}_chao_ge3_median_ucl_ratio",
            f"Rv{prefix}ChaoQGeThreeMedianUCLRatio",
            round(out["ge3_median_ucl_ratio"], 3),
            f"{out['ge3_median_ucl_ratio']:.2f}$\\times$",
        )
    return out


def q1_vs_recall(facts: Facts, rows: list[dict[str, Any]], prefix: str = "Dev") -> dict:
    p = prefix.lower()
    out: dict[str, Any] = {}
    for tag, name, sub in (
        ("rand", "RAND", [r for r in rows if r["family"] == "RAND-SL3"]),
        ("all", "All", rows),
    ):
        sp = spearman([r["q1"] for r in sub], [r["recall"] for r in sub])
        le = [r["recall"] for r in sub if r["q1"] <= 2]
        ge = [r["recall"] for r in sub if r["q1"] >= 3]
        out[tag] = {
            **sp,
            "recall_q1_le2": _mean(le),
            "n_le2": len(le),
            "recall_q1_ge3": _mean(ge),
            "n_ge3": len(ge),
        }
        if sp["rho"] == sp["rho"]:
            facts.num(f"{p}_q1_rho_{tag}", f"Rv{prefix}QOneRho{name}", sp["rho"], d=2, n=sp["n"])
            facts.pval(f"{p}_q1_rho_p_{tag}", f"Rv{prefix}QOneRhoP{name}", sp["p"])
        if le and ge:
            facts.pct(
                f"{p}_q1_le2_recall_{tag}", f"Rv{prefix}QOneLeTwoRecall{name}", _mean(le), n=len(le)
            )
            facts.pct(
                f"{p}_q1_ge3_recall_{tag}",
                f"Rv{prefix}QOneGeThreeRecall{name}",
                _mean(ge),
                n=len(ge),
            )
    return out


def theorem2_range(
    facts: Facts, cells: dict[Key, CellScore], rows: list[dict[str, Any]], n_audit: int = 20
) -> dict[str, Any]:
    """Prospective Theorem 2 thresholds for Q1 <= 2 cells across a distinctness range.

    The pool size M counts unique accepted mechanism strings. The technique-level distinct
    share is an upper bound proxy: (distinct oracle IDs + accepted items with no oracle ID) / M.
    """
    per_cell = []
    for r in rows:
        if r["q1"] > 2:
            continue
        probe = cells.get((r["instance_id"], r["model"], "Probe"))
        if probe is None:
            continue
        uniq: dict[str, str | None] = {}
        for mech, oid, *flags in probe.accepted_mechanisms:
            if not (flags and flags[0]):  # skip items the critic flagged as duplicates
                uniq.setdefault(mech, oid)
        pool = len(uniq)
        ids = {o for o in uniq.values() if o}
        unmapped = sum(1 for o in uniq.values() if not o)
        share = (len(ids) + unmapped) / pool if pool else float("nan")
        n = min(n_audit, pool)
        min_k = next(
            (k for k in range(n + 1) if hypergeometric_lcl(k, n, pool, alpha=0.05) > r["ucl"]),
            None,
        )
        per_cell.append(
            {
                "instance_id": r["instance_id"],
                "model": r["model"],
                "pool_m": pool,
                "ucl": r["ucl"],
                "n_audit": n,
                "min_hits": min_k,
                "distinct_share_proxy": share,
            }
        )
    out: dict[str, Any] = {"per_cell": per_cell}
    if not per_cell:
        return out
    shares = [c["distinct_share_proxy"] for c in per_cell]
    lo, hi = min(shares), max(shares)

    def clears(prec: float) -> int:
        return sum(
            1
            for c in per_cell
            if c["min_hits"] is not None
            and int(np.floor(prec * c["n_audit"] + 1e-9)) >= c["min_hits"]
        )

    out.update(
        share_low=lo,
        share_high=hi,
        clear_at_low=clears(lo),
        clear_at_high=clears(hi),
        clear_at_80=clears(0.80),
        n_cells=len(per_cell),
        clear_at_own=sum(
            1
            for c in per_cell
            if c["min_hits"] is not None
            and int(np.floor(c["distinct_share_proxy"] * c["n_audit"] + 1e-9)) >= c["min_hits"]
        ),
    )
    facts.num("thm2_cells", "RvThmTwoCells", len(per_cell))
    facts.pct("thm2_share_low", "RvThmTwoShareLow", lo, d=0)
    facts.pct("thm2_share_high", "RvThmTwoShareHigh", hi, d=0)
    facts.frac("thm2_clear_low", "RvThmTwoClearLowFrac", out["clear_at_low"], len(per_cell))
    facts.frac("thm2_clear_high", "RvThmTwoClearHighFrac", out["clear_at_high"], len(per_cell))
    facts.frac("thm2_clear_own", "RvThmTwoClearOwnFrac", out["clear_at_own"], len(per_cell))
    facts.frac("thm2_clear_eighty", "RvThmTwoClearEightyFrac", out["clear_at_80"], len(per_cell))
    lb = next(
        (c for c in per_cell if c["instance_id"] == "cisa_aa26-204a" and c["model"] == "M1"), None
    )
    if lb:
        facts.num("thm2_lb_pool", "RvThmTwoLBPool", lb["pool_m"])
        facts.frac("thm2_lb_min_hits", "RvThmTwoLBMinHitsFrac", lb["min_hits"], lb["n_audit"])
        facts.pct("thm2_lb_share", "RvThmTwoLBShare", lb["distinct_share_proxy"], d=0)
        facts.num("thm2_lb_ucl", "RvThmTwoLBUCL", lb["ucl"], d=2)
    return out
