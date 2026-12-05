"""The committed confirmatory analysis script (frozen at tag `confirmatory-freeze`).

    python scripts/analyze_confirmatory.py                # confirmatory run -> rev_confirm.json
    python scripts/analyze_confirmatory.py --dev-check    # same code on development data

The development check exists so that the script is exercised before any fresh data exist. On
development data the token-matched Repeat arms are approximations (Repeat-tok for Probe; plain
Repeat for the two Lenses arms, whose tokens are nearly equal to Repeat's), and the output is
written to `results/summary/confirm_devcheck.json`, which the registry does not read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sl5_ec_falsify.rev import confirm, dev
from sl5_ec_falsify.rev.data import ROOT, RUNS, dev_instances, score_run
from sl5_ec_falsify.rev.fresh import FRESH_PATH, load_fresh

SUMMARY = ROOT / "results" / "summary"
CONFIRM_RUN = RUNS / "confirm_main"
REJUDGE = RUNS / "rejudge_v3"


def dev_cells() -> dict:
    sources = tuple(
        dev.JudgeSource(p.name, judge_dir=p, slot="primary")
        for p in sorted(REJUDGE.iterdir())
        if (p / "mappings.json").exists()
    )
    cells = dict(dev.seed1(dev.load_cells(sources)))
    for (inst, model, arm), c in list(cells.items()):
        if arm == "Repeat_tok":
            cells[(inst, model, "Repeat_tok_Probe")] = c
        if arm == "Repeat":
            cells[(inst, model, "Repeat_tok_Lenses")] = c
            cells[(inst, model, "Repeat_tok_Lenses_neutral")] = c
    ad_dir = RUNS / "dev_adaptive"
    if (ad_dir / "mappings.json").exists():
        for c in score_run(ad_dir, slot="primary"):
            cells[(c.instance_id, "both", "Adaptive")] = c
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-check", action="store_true")
    ap.add_argument("--run-dir", default=str(CONFIRM_RUN))
    ap.add_argument("--instances", default=str(FRESH_PATH))
    args = ap.parse_args()
    if args.dev_check:
        out, _ = confirm.analyse(
            dev_cells(),
            dev_instances(),
            prefix="DevCheck",
            source_file="results/summary/confirm_devcheck.json",
        )
        out.pop("facts")
        target = SUMMARY / "confirm_devcheck.json"
    else:
        instances = load_fresh(Path(args.instances))
        cells, info = confirm.load_run(Path(args.run_dir), instances)
        out, _ = confirm.analyse(cells, instances, info=info)
        out["script"] = "scripts/analyze_confirmatory.py"
        target = SUMMARY / "rev_confirm.json"
    target.write_text(confirm.dump(out), encoding="utf-8")
    prim = out["primary"]
    print(f"wrote {target.relative_to(ROOT)}: bundles={out['n_bundles']}")
    for name in prim["raw_p"]:
        print(
            f"  {name}: p={prim['raw_p'][name]:.4f} holm={prim['holm_p'][name]:.4f} "
            f"confirmed={prim['confirmed'][name]}"
        )
    p4 = {k: round(v["ratio"], 3) for k, v in out["P4"].items() if isinstance(v, dict)}
    print(f"  P4: {json.dumps(p4)} confirmed={out['P4']['confirmed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
