# Confirmatory pre-registration

Date written: 2026-12-06. This document must be frozen at the git tag `confirmatory-freeze` before `scripts/run_confirmatory.py` is allowed to run. The frozen analysis code is `scripts/analyze_confirmatory.py` together with the implementation it calls in `src/sl5_ec_falsify/rev/confirm.py`.

## 1. Scope and data

The confirmatory set consists of 40 newly constructed RAND-SL3 bundles, `facility_c_01` through `facility_c_40`, in `data/fresh/confirmatory_instances.json`.

- Constructor seed: `20261207`.
- SHA-256 at build time: `c85374f9cb7e27e0f17bccc512602c1ca0e713c25ccb8d0be261fbb107d16827`; this hash is checked again at freeze.
- The constructor was used only to guarantee the designed zero-coverage vectors and to write the oracle needed for scoring. No generation or judging call in this project had used these fresh instances when this document was written.
- The fresh bundles have been public on GitHub since 2026-12-06 (commit `85ef086`). Consequently they are fresh to this experimental pipeline, but they are not a secret held-out set; future-model training contamination cannot be ruled out.

There is no CISA confirmatory instance. The original plan admitted joint CISA Cybersecurity Advisories published after 2026-11-24 if any existed. The CISA listing check on 2026-12-06 found no such joint advisory: later items were KEV alerts, one coordination guide, and one alert without ATT&CK identifiers. No CISA hypothesis is therefore tested.

The unit of inference is the bundle. Model cells within a bundle are paired and averaged with equal weight unless a hypothesis explicitly says otherwise.

## 2. Models, prompts, and judging pipeline

Generators are the two development models:

- M1 (`M1_frontier`): Adaption `qwen3.5-397b`;
- M2 (`M2_airgapped_static`): Adaption `gemma-4-31b-it`.

Generation temperature is 0.7. The exact generation and judge prompt text is the frozen source in `src/sl5_ec_falsify/geometries.py`, `src/sl5_ec_falsify/rev/pipeline.py`, and `src/sl5_ec_falsify/rev/adaptive.py` at the freeze tag. The judging pipeline is fixed for every arm and instance: critic v3 is Adaption `deepseek-v4-flash`, batch 8; mapper v3 is Perplexity `perplexity/glm-5.3-flash`, batch 12; both judge at temperature 0; there are no fallback models. The critic never sees the oracle. It judges rounds in order and carries forward compact mechanisms from accepted non-duplicate threats, using at most the most recent 120 as prior context. The mapper sees the oracle catalogue only for scoring. Each judge batch has at most the two fixed attempts implemented in the pipeline; a missing or unparsable judge row is scored as rejected (critic) or unmapped (mapper). Prompts, fresh bundles, hypotheses, and the judging pipeline must not change after freeze.

## 3. Arms and call budgets

For every bundle and each of M1 and M2:

1. **Probe** (`G2`): ten sequential novelty/exclusion calls.
2. **Lenses-original** (`G3`): two calls under each of the five original frames, ten calls total.
3. **Lenses-neutral**: two calls under each of the five neutral frames, ten calls total.
4. **Repeat stream** (`G1`): repeated baseline calls until at least ten calls have been made and cumulative completion tokens reach the largest completion-token total among that cell's Probe, Lenses-original, and Lenses-neutral cells, capped at 30 calls. The first ten calls are the Repeat arm. Prefixes of the same stream supply token-matched Repeat controls.
5. In the first ten sorted bundles (`facility_c_01` through `facility_c_10`), the Repeat stream is exactly 30 calls for the budget-matched passive secondary check.

The original frames are STRIDE, STPA-Sec, Physical_ICD705, Hardware_SupplyChain, and Personnel_HUMINT. The neutral frames are Frame_A_logic, Frame_B_procedures, Frame_C_site, Frame_D_parts, and Frame_E_people.

If the FW2 adoption rule in Section 6 selects the adaptive arm, each bundle also has one **Adaptive** session of 20 calls total. Before each call, factorised Gamma-Poisson Thompson sampling chooses one of seven frames (Repeat, Probe, or the five neutral frames) and one of the two models. The critic judges every call immediately; the reward is the number of critic-valid, non-duplicate mechanisms in that call. The oracle is not shown to the policy.

## 4. Scoring and exclusions

All cells are scored by the frozen v3 critic and mapper. A cell is excluded when it has fewer than ten initial rounds or more than two invalid-JSON rounds among its first ten rounds. Excluded cells and unmatched token-matching prefixes are counted and reported in `load_info`. Tests use only cells available for the relevant paired contrast; P5 additionally requires the complete pooled-source set specified below. Provider or transport failures may be retried by the frozen runner, but no successful protocol cell may be replaced because of its content, and no post-hoc prompt repairs are permitted after freeze.

Recall is the fraction of oracle items mapped from critic-accepted threats. Chao2 is computed on call-by-item incidence. Zero-coverage recall is restricted to the designed target-gap oracle item IDs of each bundle.

## 5. Primary hypotheses and tests

The primary familywise error rate is alpha = 0.05, controlled by Holm's step-down procedure. If P6 is absent, the Holm family is P1, P2, P3-M1, P3-M2, and P5. If P6 is present, P6 is added to the family. P4 is descriptive with fixed thresholds and is not part of the Holm family.

Sign-flip tests are the paired permutation tests implemented in `rev/stats.py::signflip_p`: exact enumeration up to 16 bundles and a 200,000-draw Monte Carlo test with the +1 correction above that. Intervals are the cluster-percentile bootstrap intervals implemented in the frozen analysis. A bundle-level difference averages the two model differences when both are present.

### P1 — Chao2 upper limits fall below truth in low-singleton Repeat cells

For Repeat cells with singleton count Q1 <= 2, mark a bundle positive when every such Repeat cell in that bundle has the upper endpoint of its two-sided 95% Chao2 interval below the true oracle count. Bundles with no qualifying Repeat cell do not enter the binomial denominator. Under the null, at most half of bundles are positive. Test: one-sided exact binomial test of the number of positive bundles against probability 0.5.

### P2 — Probe detects designed zero-coverage vectors better than both passive repetition and neutral lenses

For each bundle with designed zero-coverage oracle items, compute recall restricted to those target-gap IDs; bundles without target-gap IDs do not enter P2. Compute the bundle-level mean differences (over M1 and M2) for:

- Probe minus Repeat;
- Probe minus Lenses-neutral.

Each contrast is tested one-sided by a sign-flip test for a positive mean. P2 is the intersection-union test requiring both component tests to reject; its p-value is the larger component p-value.

### P3 — Lenses-neutral differs from token-matched Repeat, separately by model

For each model separately (P3-M1 and P3-M2), compare Lenses-neutral recall with recall of the Repeat-stream prefix matched to the Lenses-neutral cell's completion tokens, subject to the minimum of ten calls implemented in `matched_prefix_length`. Each test is a two-sided sign-flip test over bundle-level differences. The hypothesis is a difference in either direction, not a directional superiority claim.

### P4 — Repetition leaves many oracle items undetected

For the first ten Repeat calls, compute the pooled share of oracle items appearing in zero calls:

1. as is, over all oracle items; and
2. excluding oracle IDs detected in none of the loaded Repeat, Probe, Lenses-original, or Lenses-neutral cells of either model.

Within each bundle, numerator and denominator are pooled over the two models before the bundle ratio is formed. The interval is the frozen cluster bootstrap for a pooled ratio, resampling bundles and dividing the resampled numerator total by the resampled denominator total. P4 is considered confirmed only if the lower interval endpoint is above 45% as is and above 40% after excluding never-found items. P4 is descriptive/thresholded evidence and is not included in the Holm family.

### P5 — pooled diverse-source Chao2 covers the truth more often than Repeat-alone Chao2

For each bundle, pool all calls from Repeat, Probe, and Lenses-neutral for both models and compute whether the resulting Chao2 interval covers the true count. Compute the corresponding coverage for Repeat alone, averaged over the two models. The per-bundle difference is tested one-sided by sign-flip for greater pooled-source coverage.

Secondary budget-matched check: in the first ten sorted bundles, compare coverage from the diverse pooled sources with coverage from the 30-call Repeat streams of both models. This check is reported descriptively and is not a separate Holm hypothesis.

### P6 — adaptive elicitation, conditional on adoption

P6 exists only if the FW2 adoption rule in Section 6 selects the adaptive arm. For each bundle compare Adaptive recall with the two-model union recall at the same total budget of 20 calls for:

- Repeat;
- Probe;
- Lenses-neutral.

Each contrast is a one-sided sign-flip test for Adaptive recall exceeding the union recall. P6 is the intersection-union test requiring all three component tests to reject; its p-value is the largest component p-value.

## 6. FW2 adoption rule

The adoption rule was fixed before the FW2 development result was inspected for this decision: the adaptive arm becomes a confirmatory arm only if its mean development recall strictly exceeds the two-model union recall of Repeat, of Probe, and of Lenses-neutral at 20 total calls each. If any comparison is not strictly positive, P6 is omitted and the confirmatory run is executed with `--adaptive no`; otherwise P6 is included and the run is executed with `--adaptive yes`.

Development outcome: **not adopted**. On the 13 development instances, mean Adaptive recall was 66.216%. The corresponding two-model union recalls at 20 calls were 57.251% for Repeat (difference +8.965 pp), 66.959% for Probe (difference -0.743 pp), and 61.064% for Lenses-neutral (difference +5.152 pp). Because Adaptive did not exceed Probe, it fails the fixed adoption rule. P6 is therefore omitted, and the confirmatory run must be executed with `--adaptive no`.

## 7. Sample size and power

Forty bundles are the maximum permitted by the throughput budget and are the chosen sample size. The power calculation in `results/summary/rev_power.json` resamples the ten development bundles' joint paired differences for the two P2 contrasts. It is a planning approximation using paired t-tests, although the frozen analysis uses sign-flip tests. Under that approximation, 40 bundles give 95.575% power at nominal alpha 0.05 and 80.225% power at alpha/6. The alpha/6 calculation was made while P6 was still possible; with P6 omitted, the actual smallest Holm denominator is 5, so alpha/6 is conservative. The development mean effects used for planning were +21.6 pp for Probe minus Repeat and +20.0 pp for Probe minus Lenses-neutral, with standard deviations 39.9 pp and 37.9 pp.

## 8. Freeze, execution, and analysis

Before execution, the frozen paths (`src`, `scripts`, `configs`, `data/fresh`, and `docs/preregistration`) are committed and tagged as `confirmatory-freeze`. `scripts/run_confirmatory.py` verifies the tag and byte identity of those paths before making calls. The run is resumed only with the same command after interruption. After `COMPLETED` exists, `scripts/analyze_confirmatory.py` is run once against `results/runs/confirm_main/` and writes `results/summary/rev_confirm.json`. Any deviation from this document must be reported as a deviation rather than silently incorporated.
