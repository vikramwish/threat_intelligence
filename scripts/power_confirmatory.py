"""Power calculation for the confirmatory bundle count (Phase 4), from development data.

P2 needs two one-sided paired tests to both succeed (Probe above Repeat and above
Lenses-neutral on designed zero-coverage vectors). We resample the development bundles'
paired differences jointly, with replacement, and compute how often both one-sided paired
t-tests reject, at alpha = 0.05 and at the most conservative Holm level alpha / k.
"""

from __future__ import annotations

import json

import numpy as np
from scipy import stats as sps

from sl5_ec_falsify.rev.data import ROOT
from sl5_ec_falsify.rev.facts import Facts

SUMMARY = ROOT / "results" / "summary"
MAX_BUNDLES = 40
TARGET = 0.80
N_PRIMARY = 6  # P1, P2, P3 (two models), P5, P6


def power_curve(
    pairs: np.ndarray, ns: range, alpha: float, reps: int = 4000, seed: int = 1
) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for n in ns:
        idx = rng.integers(0, len(pairs), size=(reps, n))
        sample = pairs[idx]  # reps x n x 2
        mean = sample.mean(axis=1)
        sd = sample.std(axis=1, ddof=1)
        t = mean / np.maximum(sd / np.sqrt(n), 1e-12)
        p = sps.t.sf(t, df=n - 1)
        out[n] = float(np.mean((p <= alpha).all(axis=1)))
    return out


def main() -> int:
    dev = json.loads((SUMMARY / "rev_dev.json").read_text(encoding="utf-8"))
    per = dev["zero_coverage"]["per_bundle"]
    pairs = np.array(
        [[r["Probe"] - r["Repeat"], r["Probe"] - r["Lenses_neutral"]] for r in per.values()]
    )
    ns = range(10, MAX_BUNDLES + 1, 2)
    nominal = power_curve(pairs, ns, 0.05)
    strict = power_curve(pairs, ns, 0.05 / N_PRIMARY)
    chosen = next((n for n in ns if strict[n] >= TARGET), MAX_BUNDLES)
    facts = Facts("results/summary/rev_power.json")
    facts.num("power_bundles", "RvPowerBundles", chosen)
    facts.num("power_dev_bundles", "RvPowerDevBundles", len(pairs))
    facts.pct("power_at_n_nominal", "RvPowerAtNNominal", nominal[chosen], d=0)
    facts.pct("power_at_n_holm", "RvPowerAtNHolm", strict[chosen], d=0)
    facts.pp("power_effect_probe_repeat", "RvPowerEffectProbeRepeat", float(pairs[:, 0].mean()))
    facts.pp("power_effect_probe_ln", "RvPowerEffectProbeLensesNeutral", float(pairs[:, 1].mean()))
    facts.upp("power_sd_probe_repeat", "RvPowerSDProbeRepeat", float(pairs[:, 0].std(ddof=1)))
    facts.upp("power_sd_probe_ln", "RvPowerSDProbeLensesNeutral", float(pairs[:, 1].std(ddof=1)))
    out = {
        "script": "scripts/power_confirmatory.py",
        "max_bundles": MAX_BUNDLES,
        "target_power": TARGET,
        "n_primary_tests": N_PRIMARY,
        "chosen_bundles": chosen,
        "power_alpha_0.05": nominal,
        "power_alpha_holm_worst": strict,
        "facts": facts.rows,
    }
    (SUMMARY / "rev_power.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("chosen", chosen, "power nominal", nominal[chosen], "holm-worst", strict[chosen])
    print({n: (round(nominal[n], 2), round(strict[n], 2)) for n in ns})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
