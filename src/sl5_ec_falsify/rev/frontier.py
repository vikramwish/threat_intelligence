"""Frontier analyses on the development set: FW1 (multiple-systems estimation across
sources) and FW4 (union recall against the number of sources). Zero model calls."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from sl5_ec_falsify.estimators import chao2
from sl5_ec_falsify.rev.data import CellScore, family_of
from sl5_ec_falsify.rev.facts import Facts
from sl5_ec_falsify.rev.mse import estimators_for_lists, evaluate
from sl5_ec_falsify.rev.stats import cluster_contrast, cp_interval

Key = tuple[str, str, str]
MODELS = ("M1", "M2")
SOURCE_SETS: dict[str, tuple[str, ...]] = {
    "passive": ("Repeat", "Repeat_tok", "Repeat_hot"),
    "diverse": ("Repeat", "Probe", "Lenses"),
    "diverse_neutral": ("Repeat", "Probe", "Lenses_neutral"),
    "diverse_all": ("Repeat", "Probe", "Lenses", "Lenses_neutral"),
}
SET_TAG = {
    "passive": "Passive",
    "diverse": "Diverse",
    "diverse_neutral": "DiverseNeutral",
    "diverse_all": "DiverseAll",
    "repeat_alone": "RepeatAlone",
}
EST_TAG = {
    "loglinear_aic": "LLAic",
    "loglinear_bic": "LLBic",
    "chao2_lists": "ChaoLists",
    "chao2_calls": "ChaoCalls",
    "ice_lists": "Ice",
}
INTERVAL_ESTIMATORS = ("loglinear_aic", "loglinear_bic", "chao2_lists", "chao2_calls")


def source_cells(cells: dict[Key, CellScore], inst: str, arms: tuple[str, ...]) -> list[CellScore]:
    return [cells[(inst, m, a)] for a in arms for m in MODELS if (inst, m, a) in cells]


def estimate_instance(src: list[CellScore]) -> dict[str, dict[str, Any]]:
    lists = [c.detected for c in src]
    out = estimators_for_lists(lists)
    pooled = np.vstack([c.inc for c in src])
    c2 = chao2(pooled)
    out["chao2_calls"] = {"estimate": c2.estimate, "low": c2.ci_low, "high": c2.ci_high}
    return out


def run_fw1(  # noqa: C901
    facts: Facts,
    cells: dict[Key, CellScore],
    sets: dict[str, tuple[str, ...]] | None = None,
    prefix: str = "Mse",
) -> dict[str, Any]:
    sets = sets or SOURCE_SETS
    insts = sorted({k[0] for k in cells})
    out: dict[str, Any] = {"sets": {}, "per_instance": {}}
    evals: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for name, arms in sets.items():
        usable = [i for i in insts if len(source_cells(cells, i, arms)) == len(arms) * len(MODELS)]
        if len(usable) < 2:
            continue
        calls, toks = [], {m: [] for m in MODELS}
        for inst in usable:
            src = source_cells(cells, inst, arms)
            s_true = src[0].s_true
            est = estimate_instance(src)
            calls.append(sum(c.calls for c in src))
            for m in MODELS:
                toks[m].append(sum(c.completion_tokens for c in src if c.model == m))
            for e_name, e in est.items():
                ev = evaluate(e, s_true)
                ev["s_obs_union"] = len(set().union(*[c.detected for c in src]))
                ev["s_true"] = s_true
                evals.setdefault((name, e_name), {})[inst] = ev
                out["per_instance"].setdefault(inst, {}).setdefault(name, {})[e_name] = ev
        out["sets"][name] = {
            "arms": list(arms),
            "n_lists": len(arms) * len(MODELS),
            "n_instances": len(usable),
            "mean_calls": float(np.mean(calls)),
            "mean_tokens": {m: float(np.mean(v)) for m, v in toks.items()},
        }
        tag = SET_TAG[name]
        facts.num(f"{prefix}_{name}_lists".lower(), f"Rv{prefix}{tag}Lists", len(arms) * 2)
        facts.num(
            f"{prefix}_{name}_calls".lower(), f"Rv{prefix}{tag}Calls", float(np.mean(calls)), d=1
        )
        for m in MODELS:
            facts.add(
                f"{prefix}_{name}_tok_{m}".lower(),
                f"Rv{prefix}{tag}TokK{'MOne' if m == 'M1' else 'MTwo'}",
                round(float(np.mean(toks[m]))),
                f"{np.mean(toks[m]) / 1000:.1f}k",
            )
    # Repeat alone: Chao2 on the ten calls of each Repeat cell, averaged within instance
    rep: dict[str, dict[str, float]] = {}
    for inst in insts:
        rows = []
        for m in MODELS:
            c = cells.get((inst, m, "Repeat"))
            if c is not None:
                r = chao2(c.inc)
                rows.append(
                    evaluate({"estimate": r.estimate, "low": r.ci_low, "high": r.ci_high}, c.s_true)
                )
        if rows:
            rep[inst] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    evals[("repeat_alone", "chao2_calls")] = rep
    summary: dict[str, Any] = {}
    for (name, e_name), per in evals.items():
        vals = list(per.values())
        n = len(vals)
        cover = float(np.sum([v["covers"] for v in vals]))
        row = {
            "n_instances": n,
            "coverage": cover / n,
            "upper_reaches": float(np.mean([v["upper_reaches"] for v in vals])),
            "mean_rel_bias": float(np.mean([v["rel_bias"] for v in vals])),
            "median_rel_width": float(np.median([v["rel_width"] for v in vals])),
        }
        summary[f"{name}|{e_name}"] = row
        if e_name not in EST_TAG:
            continue
        k, mac = f"{prefix}_{name}_{e_name}".lower(), f"Rv{prefix}{SET_TAG[name]}{EST_TAG[e_name]}"
        facts.pp(f"{k}_bias", f"{mac}RelBias", row["mean_rel_bias"], n=n)
        if e_name in INTERVAL_ESTIMATORS:
            if name == "repeat_alone":
                facts.pct(f"{k}_cover", f"{mac}CoverPct", row["coverage"], n=n)
            else:
                facts.frac(f"{k}_cover", f"{mac}CoverFrac", round(cover), n)
                lo, hi = cp_interval(round(cover), n)
                facts.pct_ci(f"{k}_cover_cp", f"{mac}CoverCP", lo, hi)
            facts.pct(f"{k}_upper", f"{mac}UpperReachPct", row["upper_reaches"], n=n)
            facts.add(
                f"{k}_width",
                f"{mac}RelWidth",
                round(row["median_rel_width"], 4),
                f"{row['median_rel_width']:.2f}",
            )
    out["summary"] = summary
    # Paired contrasts (unit: instance): diverse vs passive at matched lists and calls
    out["contrasts"] = {}
    for a, b in (("diverse", "passive"), ("diverse_neutral", "passive")):
        for e_name in ("loglinear_aic", "chao2_lists"):
            pa, pb = evals.get((a, e_name)), evals.get((b, e_name))
            if not pa or not pb:
                continue
            common = sorted(set(pa) & set(pb))
            for metric, tag in (("covers", "Cover"), ("abs_bias", "AbsBias")):

                def val(p: dict[str, dict[str, float]], i: str, metric: str = metric) -> float:
                    return abs(p[i]["rel_bias"]) if metric == "abs_bias" else p[i]["covers"]

                deltas = [val(pa, i) - val(pb, i) for i in common]
                res = cluster_contrast(deltas)
                out["contrasts"][f"{a}_vs_{b}|{e_name}|{metric}"] = res
                k = f"{prefix}_{a}_vs_{b}_{e_name}_{metric}".lower()
                mac = f"Rv{prefix}{SET_TAG[a]}VsPassive{EST_TAG[e_name]}{tag}"
                facts.pp(f"{k}_delta", f"{mac}Delta", res["mean"], n=res["n"])
                facts.pp_ci(f"{k}_ci", f"{mac}CI", res["ci_low"], res["ci_high"])
                facts.pval(f"{k}_p", f"{mac}P", res["p"])
    return out


def run_fw4(
    facts: Facts,
    cells: dict[Key, CellScore],
    sets: dict[str, tuple[str, ...]] | None = None,
    prefix: str = "Union",
) -> dict[str, Any]:
    """Mean union recall of j sources, averaged over all subsets of size j, per instance."""
    sets = sets or {k: SOURCE_SETS[k] for k in ("passive", "diverse", "diverse_all")}
    insts = sorted({k[0] for k in cells})
    out: dict[str, Any] = {}
    for name, arms in sets.items():
        curves: dict[str, list[float]] = {}
        for inst in insts:
            src = source_cells(cells, inst, arms)
            if len(src) != len(arms) * len(MODELS):
                continue
            s_true = src[0].s_true
            dets = [c.detected for c in src]
            curves[inst] = [
                float(
                    np.mean(
                        [len(set().union(*sub)) / s_true for sub in itertools.combinations(dets, j)]
                    )
                )
                for j in range(1, len(dets) + 1)
            ]
        if len(curves) < 2:
            continue
        arr = np.asarray(list(curves.values()))
        fam = {
            f: np.asarray([c for i, c in curves.items() if family_of(i) == f])
            for f in ("CISA", "SL5-Disg", "RAND-SL3")
        }
        out[name] = {
            "n_lists": arr.shape[1],
            "n_instances": arr.shape[0],
            "mean_union_recall": [float(x) for x in arr.mean(axis=0)],
            "by_family": {f: [float(x) for x in a.mean(axis=0)] for f, a in fam.items() if len(a)},
            "per_instance": curves,
        }
        tag = SET_TAG[name]
        k_last = arr.shape[1]
        facts.pct(f"{prefix}_{name}_one".lower(), f"Rv{prefix}{tag}AtOne", arr[:, 0].mean())
        facts.pct(f"{prefix}_{name}_all".lower(), f"Rv{prefix}{tag}AtAll", arr[:, -1].mean())
        facts.pp(
            f"{prefix}_{name}_last_gain".lower(),
            f"Rv{prefix}{tag}LastSourceGain",
            float((arr[:, -1] - arr[:, -2]).mean()),
            d=2,
        )
        facts.num(f"{prefix}_{name}_n_lists".lower(), f"Rv{prefix}{tag}NLists", k_last)
    if "diverse" in out and "passive" in out:
        common = sorted(set(out["diverse"]["per_instance"]) & set(out["passive"]["per_instance"]))
        deltas = [
            out["diverse"]["per_instance"][i][-1] - out["passive"]["per_instance"][i][-1]
            for i in common
        ]
        res = cluster_contrast(deltas)
        out["diverse_minus_passive_at_all"] = res
        facts.pp(
            f"{prefix}_diverse_minus_passive".lower(),
            f"Rv{prefix}DiverseMinusPassiveDelta",
            res["mean"],
            n=res["n"],
        )
        facts.pp_ci(
            f"{prefix}_diverse_minus_passive_ci".lower(),
            f"Rv{prefix}DiverseMinusPassiveCI",
            res["ci_low"],
            res["ci_high"],
        )
        facts.pval(
            f"{prefix}_diverse_minus_passive_p".lower(), f"Rv{prefix}DiverseMinusPassiveP", res["p"]
        )
    return out


def union_recall(cells: dict[Key, CellScore], inst: str, arm: str) -> float | None:
    src = source_cells(cells, inst, (arm,))
    if len(src) != len(MODELS):
        return None
    return len(set().union(*[c.detected for c in src])) / src[0].s_true


def run_fw2(
    facts: Facts,
    cells: dict[Key, CellScore],
    adaptive: dict[str, CellScore],
    baselines: tuple[str, ...] = ("Repeat", "Probe", "Lenses_neutral", "Lenses"),
    prefix: str = "Ad",
) -> dict[str, Any]:
    """Adaptive policy (calls split across both models) against two-model unions of each
    baseline arm at the same total number of calls. Unit of inference: instance."""
    from sl5_ec_falsify.rev.dev import ARM_TAG

    insts = sorted(adaptive)
    out: dict[str, Any] = {"n_instances": len(insts), "baselines": {}}
    if not insts:
        return out
    ad_recall = {i: adaptive[i].recall for i in insts}
    out["adaptive"] = {
        "mean_recall": float(np.mean(list(ad_recall.values()))),
        "mean_calls": float(np.mean([adaptive[i].calls for i in insts])),
        "mean_tokens": {
            m: float(np.mean([(adaptive[i].tokens_by_model or {}).get(m, 0) for i in insts]))
            for m in MODELS
        },
        "mean_distinct_accepted": float(np.mean([adaptive[i].n_distinct_accepted for i in insts])),
        "mean_m1_call_share": float(
            np.mean([(adaptive[i].tokens_by_model or {}).get("M1", 0) > 0 for i in insts])
        ),
    }
    facts.num(f"{prefix}_instances".lower(), f"Rv{prefix}Instances", len(insts))
    facts.pct(
        f"{prefix}_recall".lower(),
        f"Rv{prefix}Recall",
        out["adaptive"]["mean_recall"],
        n=len(insts),
    )
    facts.num(f"{prefix}_calls".lower(), f"Rv{prefix}Calls", out["adaptive"]["mean_calls"], d=1)
    facts.num(
        f"{prefix}_distinct".lower(),
        f"Rv{prefix}DistinctAccepted",
        out["adaptive"]["mean_distinct_accepted"],
        d=1,
    )
    for m in MODELS:
        tok = out["adaptive"]["mean_tokens"][m]
        facts.add(
            f"{prefix}_tok_{m}".lower(),
            f"Rv{prefix}TokK{'MOne' if m == 'M1' else 'MTwo'}",
            round(tok),
            f"{tok / 1000:.1f}k",
        )
    beats = []
    for arm in baselines:
        pairs = [(ad_recall[i], union_recall(cells, i, arm)) for i in insts]
        pairs = [(a, b) for a, b in pairs if b is not None]
        if len(pairs) < 2:
            continue
        res = cluster_contrast([a - b for a, b in pairs])
        src = [c for i in insts for c in source_cells(cells, i, (arm,))]
        toks = {
            m: float(np.mean([c.completion_tokens for c in src if c.model == m])) for m in MODELS
        }
        base_mean = float(np.mean([b for _, b in pairs]))
        out["baselines"][arm] = {
            "union_recall": base_mean,
            "contrast": res,
            "tokens": toks,
            "calls": 2 * float(np.mean([c.calls for c in src])),
        }
        tag = ARM_TAG[arm]
        facts.pct(f"{prefix}_union_{arm}".lower(), f"Rv{prefix}Union{tag}", base_mean, n=len(pairs))
        facts.pp(
            f"{prefix}_vs_{arm}_delta".lower(), f"Rv{prefix}Vs{tag}Delta", res["mean"], n=res["n"]
        )
        facts.pp_ci(
            f"{prefix}_vs_{arm}_ci".lower(), f"Rv{prefix}Vs{tag}CI", res["ci_low"], res["ci_high"]
        )
        facts.pval(f"{prefix}_vs_{arm}_p".lower(), f"Rv{prefix}Vs{tag}P", res["p"])
        for m in MODELS:
            facts.add(
                f"{prefix}_union_{arm}_tok_{m}".lower(),
                f"Rv{prefix}Union{tag}TokK{'MOne' if m == 'M1' else 'MTwo'}",
                round(toks[m]),
                f"{toks[m] / 1000:.1f}k",
            )
        if arm in ("Repeat", "Probe", "Lenses_neutral"):
            beats.append(res["mean"] > 0)
    out["beats_all_three_baselines"] = bool(beats) and all(beats)
    facts.text(
        f"{prefix}_adopted".lower(),
        f"Rv{prefix}Adopted",
        "yes" if out["beats_all_three_baselines"] else "no",
    )
    return out
