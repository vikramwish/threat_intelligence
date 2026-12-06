"""Assemble the development-set summary and its registered facts."""

from __future__ import annotations

from typing import Any

from sl5_ec_falsify.rev import dev
from sl5_ec_falsify.rev.data import family_of
from sl5_ec_falsify.rev.facts import Facts

CORE5 = (
    "cisa_aa26-204a",
    "cisa_aa26-281a",
    "facility_a_disguised",
    "facility_b_01",
    "facility_b_05",
)


def build_dev(  # noqa: C901
    sources: tuple[dev.JudgeSource, ...] = dev.LEGACY_JUDGING,
    source_file: str = "results/summary/rev_dev.json",
) -> tuple[dict[str, Any], Facts]:
    facts = Facts(source_file)
    seeded = dev.load_cells(sources)
    cells = dev.seed1(seeded)
    arms_present = sorted({k[2] for k in cells})
    out: dict[str, Any] = {"arms_present": arms_present, "n_cells": len(cells)}
    insts = sorted({k[0] for k in cells})
    facts.num("dev_instances", "RvDevInstances", len(insts))
    facts.num(
        "dev_primary_cells",
        "RvDevPrimaryCells",
        sum(1 for k in cells if k[2] in ("Repeat", "Probe", "Lenses")),
    )

    out["arms"] = {}
    for arm in arms_present:
        full = arm not in ("Probe_noexcl", "Probe_randexcl")
        summ = dev.arm_summary(cells, arm)
        out["arms"][arm] = summ
        dev.register_arm(facts, "Dev" if full else "Core", summ)
    # Core-5 baselines for the ablation table
    core_cells = {k: c for k, c in cells.items() if k[0] in CORE5}
    out["core5"] = {}
    for arm in ("Repeat", "Probe", "Lenses"):
        summ = dev.arm_summary(core_cells, arm)
        out["core5"][arm] = summ
        dev.register_arm(facts, "Core", summ)

    out["contrasts"] = {}
    pairs = [
        ("Probe", "Repeat"),
        ("Lenses", "Repeat"),
        ("Lenses", "Probe"),
        ("Repeat_hot", "Repeat"),
        ("Repeat_VS", "Repeat"),
        ("Repeat_tok", "Repeat"),
        ("Probe", "Repeat_tok"),
        ("Lenses", "Repeat_tok"),
        ("Lenses_neutral", "Repeat"),
        ("Lenses_neutral", "Lenses"),
        ("Probe", "Lenses_neutral"),
    ]
    for a, b in pairs:
        if a in arms_present and b in arms_present:
            out["contrasts"][f"{a}_vs_{b}"] = dev.register_contrast(facts, "Dev", cells, a, b)
    for a, b in (("Probe_noexcl", "Probe"), ("Probe_randexcl", "Probe"), ("Probe", "Repeat")):
        if a in arms_present:
            out["contrasts"][f"core_{a}_vs_{b}"] = dev.register_contrast(
                facts, "Core", cells, a, b, per_model=False, instances=list(CORE5)
            )
    if "Probe_noexcl" in arms_present:
        d = (
            out["arms"]["Probe_noexcl"]["all"]["critic_rejection"]
            - out["core5"]["Probe"]["all"]["critic_rejection"]
        )
        facts.pp("core_noexcl_minus_probe_criticrej", "RvCoreNoExclMinusProbeCriticRej", d)
        d2 = (
            out["arms"]["Probe_noexcl"]["all"]["off_oracle_or_rejected"]
            - out["core5"]["Probe"]["all"]["off_oracle_or_rejected"]
        )
        facts.pp("core_noexcl_minus_probe_offoracle", "RvCoreNoExclMinusProbeOffOracle", d2)

    # Per-family recall and deltas
    fam_arms = tuple(
        a for a in ("Repeat", "Probe", "Lenses", "Lenses_neutral") if a in arms_present
    )
    out["family_table"] = dev.family_table(cells, fam_arms)
    for row in out["family_table"]:
        t = dev.FAM_TAG[row["family"]]
        for arm in fam_arms:
            facts.pct(f"dev_fam_{t}_{arm}".lower(), f"RvDevFam{t}{dev.ARM_TAG[arm]}", row[arm])
            if arm != "Repeat":
                facts.pp(
                    f"dev_fam_{t}_{arm}_minus_repeat".lower(),
                    f"RvDevFam{t}{dev.ARM_TAG[arm]}MinusRepeat",
                    row[arm] - row["Repeat"],
                )
    # Per family x model Probe - Repeat (G2)
    for fam in dev.FAMILIES:
        for m in dev.MODELS:
            vals = [
                cells[(i, m, "Probe")].recall - cells[(i, m, "Repeat")].recall
                for i in insts
                if family_of(i) == fam and (i, m, "Probe") in cells
            ]
            if vals:
                facts.pp(
                    f"dev_fam_{dev.FAM_TAG[fam]}_{m}_probe_minus_repeat".lower(),
                    f"RvDevFam{dev.FAM_TAG[fam]}{dev.MODEL_TAG[m]}ProbeMinusRepeat",
                    sum(vals) / len(vals),
                    n=len(vals),
                )

    # Token accounting: Lenses vs Repeat-tok per model (F06)
    if "Repeat_tok" in arms_present:
        for m in dev.MODELS:
            lens = out["arms"]["Lenses"][m]["completion_tokens"]
            tok = out["arms"]["Repeat_tok"][m]["completion_tokens"]
            facts.pct(
                f"dev_lenses_tok_saving_vs_repeattok_{m}".lower(),
                f"RvDevLensesTokSavingVsRepeatTok{dev.MODEL_TAG[m]}",
                1.0 - lens / tok,
            )
        n10 = sum(
            1 for (i, m, a), c in cells.items() if a == "Repeat_tok" and m == "M2" and c.calls == 10
        )
        n_m2 = sum(1 for (i, m, a) in cells if a == "Repeat_tok" and m == "M2")
        facts.frac("dev_repeattok_m2_ten_calls", "RvDevRepeatTokMTwoTenCallsFrac", n10, n_m2)

    out["original_prompt"] = dev.original_prompt_results(facts)
    out["lens_named_split"] = dev.lens_named_split(facts, cells)
    if "Lenses_neutral" in arms_present:
        out["lens_neutral_named_split"] = dev.lens_named_split(
            facts, cells, lens_arm="Lenses_neutral", tag="Neutral"
        )
    out["accumulation"] = dev.accumulation_by_family(facts, cells)
    methods = tuple(a for a in ("Repeat", "Probe", "Lenses", "Lenses_neutral") if a in arms_present)
    out["never_detected"] = dev.never_detected(facts, cells, methods)
    zc_contrasts = [("Probe", "Repeat"), ("Lenses", "Repeat"), ("Probe", "Lenses")]
    if "Lenses_neutral" in arms_present:
        zc_contrasts += [("Probe", "Lenses_neutral"), ("Lenses_neutral", "Repeat")]
    out["zero_coverage"] = dev.zero_coverage(facts, cells, methods, tuple(zc_contrasts))
    rows = dev.chao2_rows(cells)
    out["chao2_cells"] = rows
    out["chao2_calibration"] = dev.chao2_calibration(facts, rows)
    out["q1_vs_recall"] = dev.q1_vs_recall(facts, rows)
    out["theorem2_range"] = dev.theorem2_range(facts, cells, rows)

    # Running example (AA26-204A, M1)
    lb = {a: cells[("cisa_aa26-204a", "M1", a)] for a in ("Repeat", "Probe", "Lenses")}
    lbr = next(r for r in rows if r["instance_id"] == "cisa_aa26-204a" and r["model"] == "M1")
    facts.num("lb_s_true", "RvLBSTrue", lb["Repeat"].s_true)
    facts.frac("lb_repeat", "RvLBRepeatFrac", len(lb["Repeat"].detected), lb["Repeat"].s_true)
    facts.pct("lb_repeat_pct", "RvLBRepeatPct", lb["Repeat"].recall)
    facts.num(
        "lb_repeat_missed", "RvLBRepeatMissed", lb["Repeat"].s_true - len(lb["Repeat"].detected)
    )
    facts.pct("lb_repeat_missed_pct", "RvLBRepeatMissedPct", 1 - lb["Repeat"].recall, d=0)
    facts.text("lb_q", "RvLBQPair", f"({lbr['q1']}, {lbr['q2']})")
    facts.num("lb_chao", "RvLBChao", lbr["chao2"], d=2)
    facts.text("lb_chao_ci", "RvLBChaoCI", f"[{lbr['lcl']:.2f}, {lbr['ucl']:.2f}]")
    facts.frac("lb_probe", "RvLBProbeFrac", len(lb["Probe"].detected), lb["Probe"].s_true)
    facts.frac("lb_lenses", "RvLBLensesFrac", len(lb["Lenses"].detected), lb["Lenses"].s_true)
    for r in rows:
        if r["instance_id"] == "cisa_aa26-281a":
            facts.text(
                f"fx_chao_ci_{r['model']}".lower(),
                f"RvFXChaoCI{dev.MODEL_TAG[r['model']]}",
                f"[{r['lcl']:.1f}, {r['ucl']:.1f}]",
            )
    # Probe stopping condition (F13)
    fired = [c for (i, m, a), c in cells.items() if a == "Probe" and c.stopped_early_round]
    facts.num("dev_probe_stop_fired", "RvDevProbeStopFired", len(fired))
    # Three-draw replication (E3)
    reps: dict[str, list[float]] = {}
    for (i, m, a, s), c in seeded.items():
        if s in (2, 3):
            reps.setdefault(f"{i}|{m}|{a}", []).append(c.recall)
    if reps:
        import numpy as np

        sds, means = {}, {}
        for key, vals in reps.items():
            i, m, a = key.split("|")
            if (i, m, a) in cells and len(vals) == 2:
                allv = [cells[(i, m, a)].recall, *vals]
                sds.setdefault(a, []).append(float(np.std(allv, ddof=1)))
                means.setdefault(a, {})[(i, m)] = float(np.mean(allv))
        out["replication"] = {
            a: {
                "mean_sd": float(np.mean(v)),
                "n_cells": len(v),
                "mean_recall": float(np.mean(list(means[a].values()))),
            }
            for a, v in sds.items()
        }
        allsd = [x for v in sds.values() for x in v]
        facts.upp("rep_mean_sd", "RvRepMeanSD", float(np.mean(allsd)), n=len(allsd))
        for a, v in sds.items():
            facts.pct(
                f"rep_mean_recall_{a}".lower(),
                f"RvRepMeanRecall{dev.ARM_TAG[a]}",
                out["replication"][a]["mean_recall"],
                n=len(v),
            )
            facts.upp(
                f"rep_sd_{a}".lower(), f"RvRepSD{dev.ARM_TAG[a]}", float(np.mean(v)), n=len(v)
            )
        for a in ("Probe", "Lenses"):
            if a in means and "Repeat" in means:
                d = [means[a][k] - means["Repeat"][k] for k in means[a] if k in means["Repeat"]]
                facts.pp(
                    f"rep_{a}_minus_repeat".lower(),
                    f"RvRep{a}MinusRepeat",
                    float(np.mean(d)),
                    n=len(d),
                )
    rescue_arms = tuple(a for a in ("Probe", "Lenses", "Lenses_neutral") if a in arms_present)
    out["repeat_invisible_rescue"] = dev.repeat_invisible_rescue(
        facts, seeded, cells, CORE5, rescue_arms
    )
    out["facts"] = facts.rows
    return out, facts
