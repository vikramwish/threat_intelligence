"""Revision pipeline entry point: summaries with registered facts, tables and figures.

Zero model calls. Reads raw run cells and judge outputs, writes `results/summary/rev_*.json`,
`paper/tables/rv_*.tex`, `results/paper/figures/fig_*.pdf`, then rebuilds the registry.
"""

from __future__ import annotations

import argparse
import json

from sl5_ec_falsify.rev import dev, figures, tables
from sl5_ec_falsify.rev.build import CORE5, build_dev
from sl5_ec_falsify.rev.data import ROOT, RUNS, dev_instances
from sl5_ec_falsify.rev.facts import Facts
from sl5_ec_falsify.rev.misc import build_misc
from sl5_ec_falsify.rev.omission import category_rounds, register_omission, run_omission_simulation

SUMMARY = ROOT / "results" / "summary"
FIG_DIR = ROOT / "results" / "paper" / "figures"
TABLE_DIRS = [ROOT / "paper" / "tables", ROOT / "results" / "paper" / "tables"]
SCRIPT = "scripts/run_revision_analyses.py"
REJUDGE = RUNS / "rejudge_v3"


def judging_sources() -> tuple[tuple[dev.JudgeSource, ...], str]:
    """Single-pipeline re-scored judge outputs when present, otherwise the legacy judges."""
    if (REJUDGE / "sprint_main" / "mappings.json").exists():
        runs = [p.name for p in sorted(REJUDGE.iterdir()) if (p / "mappings.json").exists()]
        return tuple(dev.JudgeSource(r, judge_dir=REJUDGE / r, slot="primary") for r in runs), "v3"
    return dev.LEGACY_JUDGING, "legacy"


def _write(name: str, payload: dict) -> None:
    payload["script"] = SCRIPT
    (SUMMARY / name).write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")


def run_dev(n_reps: int) -> None:
    sources, label = judging_sources()
    out, dev_facts = build_dev(sources)
    out["judging"] = label
    if label != "legacy":
        # F07: how the headline development numbers moved under the single judging pipeline
        legacy, _ = build_dev(dev.LEGACY_JUDGING)
        moved = {}
        for arm in ("Repeat", "Probe", "Lenses"):
            old_v = legacy["arms"][arm]["all"]["recall"]
            moved[arm] = {"legacy": old_v, "v3": out["arms"][arm]["all"]["recall"]}
            dev_facts.pct(f"legacy_{arm}_recall".lower(), f"RvLegacy{arm}Recall", old_v)
        for a, b in (("Probe", "Repeat"), ("Lenses", "Repeat")):
            row = legacy["contrasts"][f"{a}_vs_{b}"]["all"]
            moved[f"{a}_vs_{b}"] = {
                "legacy": row["mean"],
                "v3": out["contrasts"][f"{a}_vs_{b}"]["all"]["mean"],
            }
            dev_facts.pp(f"legacy_{a}_vs_{b}_delta".lower(), f"RvLegacy{a}Vs{b}Delta", row["mean"])
            dev_facts.pp_ci(
                f"legacy_{a}_vs_{b}_ci".lower(),
                f"RvLegacy{a}Vs{b}CI",
                row["ci_low"],
                row["ci_high"],
            )
        leg = legacy["chao2_calibration"]["le2"]
        dev_facts.frac(
            "legacy_chao_le2_below", "RvLegacyChaoQLeTwoBelowFrac", leg["below"], leg["n"]
        )
        dev_facts.pct(
            "legacy_never_share", "RvLegacyNeverShare", legacy["never_detected"]["share_zero"]
        )
        out["moved_from_legacy"] = moved
    _write("rev_dev.json", out)
    methods = tuple(a for a in ("Repeat", "Probe", "Lenses", "Lenses_neutral") if a in out["arms"])
    tabs = {
        "rv_dev_arms": tables.table_arms(
            out,
            (
                "Repeat",
                "Repeat_hot",
                "Repeat_VS",
                "Repeat_tok",
                "Probe",
                "Lenses",
                "Lenses_neutral",
            ),
        ),
        "rv_dev_family": tables.table_family(out, methods),
        "rv_dev_core": tables.table_core(out),
        "rv_dev_zero_coverage": tables.table_zero_coverage(out["zero_coverage"], methods),
        "rv_dev_hist": tables.table_hist(out["never_detected"]),
        "rv_dev_chao_cells": tables.table_chao_cells(out["chao2_cells"]),
        "rv_dev_thm2": tables.table_thm2(out["theorem2_range"]),
    }
    figures.fig_detection_and_chao2(
        out["never_detected"], out["chao2_cells"], FIG_DIR, name="fig_dev_detection_chao2"
    )
    figures.fig_accumulation(out["accumulation"], FIG_DIR)
    figures.fig_repeat_invisible_rescue(out["repeat_invisible_rescue"], FIG_DIR)

    # Omission simulation on the Core-5 Repeat pools (30 rounds per model)
    from sl5_ec_falsify.zero_call_analyses import _oracle_category_map

    seeded = dev.load_cells(sources)
    pools = {}
    for inst in CORE5:
        cats = _oracle_category_map(dev_instances()[inst])
        for m in dev.MODELS:
            cs = [
                seeded[(inst, m, "Repeat", s)]
                for s in (1, 2, 3)
                if (inst, m, "Repeat", s) in seeded
            ]
            if cs:
                pools[(inst, m)], _ = category_rounds(cs, cats)
    sim = run_omission_simulation(pools, n_reps=n_reps)
    sim["judging"] = label
    facts = Facts("results/summary/rev_omission.json")
    register_omission(facts, sim)
    sim["facts"] = facts.rows
    _write("rev_omission.json", sim)
    tabs["rv_omission"] = tables.table_omission(sim)
    figures.fig_omission(sim, FIG_DIR)
    tables.write_tables(tabs, TABLE_DIRS)

    misc, _ = build_misc()
    _write("rev_misc.json", misc)
    tables.write_tables({"rv_theory": tables.table_theory(misc["theory"])}, TABLE_DIRS)
    print(f"dev: judging={label}, cells={out['n_cells']}, facts={len(out['facts'])}")


def run_frontier() -> None:
    """FW1 (multiple-systems estimation) and FW4 (union recall vs sources); no model calls."""
    from sl5_ec_falsify.rev.frontier import run_fw1, run_fw4

    sources, label = judging_sources()
    cells = dev.seed1(dev.load_cells(sources))
    facts = Facts("results/summary/rev_frontier.json")
    out = {"judging": label, "fw1": run_fw1(facts, cells), "fw4": run_fw4(facts, cells)}
    ad_dir = RUNS / "dev_adaptive"
    if (ad_dir / "mappings.json").exists():
        from sl5_ec_falsify.rev.data import score_run
        from sl5_ec_falsify.rev.frontier import run_fw2

        adaptive = {c.instance_id: c for c in score_run(ad_dir, slot="primary")}
        out["fw2"] = run_fw2(facts, cells, adaptive)
    e5d_dir = RUNS / "exp_e5d_critic_aware"
    if (e5d_dir / "mappings.json").exists() and label != "legacy":
        from sl5_ec_falsify.rev.e5d import analyse_e5d, load_rounds, register_e5d

        inst = dev_instances()["facility_a_disguised"]
        suspect = load_rounds(e5d_dir, e5d_dir, inst, lambda stem, cell: True)
        ref = load_rounds(
            RUNS / "exp_e3",
            REJUDGE / "exp_e3",
            inst,
            lambda stem, cell: cell["geometry"].startswith("G1"),
        )
        cal = load_rounds(
            RUNS / "sprint_main",
            REJUDGE / "sprint_main",
            inst,
            lambda stem, cell: cell["geometry"] == "G1" and "NC1" not in stem,
        )
        out["e5d"] = analyse_e5d(suspect, ref, cal, inst, target_category="Human Intelligence")
        register_e5d(facts, out["e5d"])
    out["facts"] = facts.rows
    _write("rev_frontier.json", out)
    print(f"frontier: judging={label}, facts={len(facts.rows)}")


def run_e9_summary() -> None:
    """Critic checks re-run with neutral IDs and blank preconditions (audit F01)."""
    from sl5_ec_falsify.rev.stats import cp_interval

    path = RUNS / "rev_e9_nc2" / "report.json"
    if not path.exists():
        return
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    facts = Facts("results/summary/rev_e9.json")
    out: dict = {"source": "results/runs/rev_e9_nc2/report.json", "kinds": {}}
    for kind, tag, want_reject in (
        ("hard_decoy", "HardDecoy", True),
        ("impossible", "Impossible", True),
        ("oracle_true", "OracleTrue", False),
    ):
        sub = [r for r in rows if r["kind"] == kind]
        k = sum((not r["accepted"]) if want_reject else bool(r["accepted"]) for r in sub)
        lo, hi = cp_interval(k, len(sub))
        out["kinds"][kind] = {"n": len(sub), "correct": k, "cp_low": lo, "cp_high": hi}
        facts.frac(f"e9n_{kind}", f"RvENine{tag}Frac", k, len(sub))
        facts.pct(f"e9n_{kind}_pct", f"RvENine{tag}Pct", k / len(sub), n=len(sub))
        facts.pct_ci(f"e9n_{kind}_cp", f"RvENine{tag}CP", lo, hi)
    out["facts"] = facts.rows
    _write("rev_e9.json", out)
    print("e9:", {k: (v["correct"], v["n"]) for k, v in out["kinds"].items()})


def rebuild_registry() -> None:
    from sl5_ec_falsify.registry import build_registry

    reg = build_registry(
        metrics_path=SUMMARY / "metrics_glm.json",
        summary_dir=SUMMARY,
        registry_out=ROOT / "results" / "registry.json",
        numbers_tex_paths=[
            ROOT / "paper" / "numbers.tex",
            ROOT / "results" / "paper" / "tables" / "numbers.tex",
        ],
        flagship_table_paths=[
            ROOT / "paper" / "tables" / "table1_flagship.tex",
            ROOT / "results" / "paper" / "tables" / "table1_flagship.tex",
        ],
    )
    print(f"registry: {reg['entry_count']} entries at {reg['git_commit']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omission-reps", type=int, default=1000)
    parser.add_argument("--skip-registry", action="store_true")
    args = parser.parse_args()
    run_dev(args.omission_reps)
    for extra in ("run_frontier", "run_e9_summary", "run_confirmatory_summaries"):
        fn = globals().get(extra)
        if fn:
            fn()
    if not args.skip_registry:
        rebuild_registry()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
