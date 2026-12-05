# EC-Falsify Sprint Decision Log (`decisions.md`)

Tracks every architectural decision, bug discovery, reframe, pre-registration rule, and gate call during the Path to 15/15 sprint. Never patch a result by hand; log every change here with timestamp, evidence, and rationale.

---

## Gate 0 — Freeze & Root-Cause Audit (2026-12-04, H+0)

### D-001: Root Cause of `WS1 #1` (`B01` Chao2 = `17.50` Mismatch) & `AA26-204A` CI Mismatch
- **Observation:** In draft v1 (`research/paper_scaffold/main.tex`, Table 1), `RAND-SL3 B01` (`M1_frontier`, `G1`) listed `(Q1, Q2) = (5, 2)` and `Chao2 = 17.50 [13.8, 35.1]`, while `AA26-204A` (`M2`, `G1`) listed `[10.1, 17.8]`.
- **Root cause:** Table 1 in draft v1 was hand-typed from an earlier snapshot. In `results/summary/metrics.json`, `facility_b_01:M1_frontier:G1` has `s_obs = 13`, `(Q1, Q2) = (2, 4)`, `Chao2 = 13 + 0.9 * 4 / 8 = 13.45 [13.0, 18.8]`, and `AA26-204A:M2:G1` has `[10.1, 22.8]`.
- **Fix:** Built `src/sl5_ec_falsify/registry.py`, `scripts/build_registry.py`, and `scripts/verify_paper.py`. Table 1 (`paper/tables/table1_flagship.tex`) and all headline macros (`paper/numbers.tex`) are now generated strictly from `results/registry.json`, with automated `±0.01` Chao2 formula verification on every cell.

### D-002: Zero-Call Role Separation for Frozen v1 Runs (`WS1 #6`, Operating Rule #3)
- **Observation:** In v1, `DeepSeek-V4-Flash` acted as both the oracle-free critic and the primary mapper (`primary` slot in `results/runs/sprint_main/mappings.json`), while `GLM-5.3-Flash` was stored in the `secondary` slot for every threat across all 104 cells.
- **Decision:** Keep `results/runs/sprint_main/` strictly frozen and immutable (tagged `sprint-v1-frozen`). Added `--primary-mapper-slot secondary` to `sl5-ec-falsify analyze` so all 104 existing cells are scored immediately using `GLM-5.3-Flash` as primary mapper (0 extra API calls), with `DeepSeek-V4-Flash` strictly isolated as critic and secondary mapper (`κ` only). Updated `cli map` and `experiments_v2.py` so all new v2 runs (`E1`–`E4`, `E5b`) write `GLM-5.3-Flash` into `primary` and `DeepSeek-V4-Flash` into `secondary`.
- **Rejected alternative:** Re-running ~5,000 mapping calls on `sprint_main` with GLM, which would duplicate labels already persisted in `mappings.json["secondary"]` and waste 1–2 hours of rate-limit budget.

### D-003: Fix `facility_a_named` Leakage in Held-Out Primary Aggregates (`WS1 #3`)
- **Observation:** `analysis.py` (`_build_table1_and_model_groups` and `g1_cells`) filtered on `geometry in {"G1", "G2", "G3"}` without excluding `facility_a_named` (the `A4` named memorization control), causing `G1` means in Table 1 and Figure 1A to average over 14 instances while `G2`/`G3` averaged over 13.
- **Fix:** Excluded `facility_a_named` from held-out primary aggregates (`table1_main`, `fig1_estimators`, `fig3_pareto`, `fig3_models`, and paired McNemar–Holm), retaining it strictly for `a4_contamination_delta` and tagging it `[A4 control]` in `table3_regimes`. Standardized phrasing to `"13 held-out instances + 1 named memorization control"`.

### D-004: Clarify `facility_b` "25-Control" vs `S_true = 31` (`WS1 #4`) & `104` Cell Formula (`WS1 #5`)
- **Finding (`WS1 #4`):** Each `facility_b_01..10` spec implements **25 active controls** drawn from RAND SL3 (`rand-sl3-controls-data.js`), scored against RAND SL3's official **31 tracked Model Weight Attack Vectors** (7 of the 38 RAND RR-A2849-1 vectors lie outside the SL3 control matrix).
- **Finding (`WS1 #5`):** `104` v1 cells = `78` primary held-out cells (`13 instances × 2 models × 3 methods`) + `2` `A4` named controls (`facility_a_named × 2 models × Repeat`) + `24` `NC1` covert-omission controls (`3 facility instances × 2 models × 2 suppressed categories × 2 methods`). Enforced automatically by `verify_paper.py`.

### D-005: Theorem 2 Wealth-Factor Sign & Boundary Repair (`WS1 #17` + Proof Audit)
- **Bug caught during Gate 0 code/proof review:** Draft v1's Theorem 2 wrote the sequential betting factor as `1 + λ_j(K)(X_j - μ_j(K)) / (1 - μ_j(K))`, which (a) divides by zero at `μ_j = 1` (`WS1 #17`) and (b) can go negative for `X_j = 0` when `μ_j > 0.5` (e.g., `μ_j = 0.9, λ_j = 1 -> -8`).
- **Fix:** `estimators.py` (`wor_betting_lcl_sequence`) already implements the nonnegative lower-bound factor `M_j(K) = 1 + c_j(K) (X_j - μ_j(K)) / μ_j(K)` with predictable `c_j(K) ∈ [0, 1]` (specifically `c_j <= 0.75`), with `M_j(K) := 1` when `μ_j ∈ {0, 1}` (and deterministic rejection when `K < S_j`). For `X_j = 0`, `M_j = 1 - c_j >= 0`; for `X_j = 1`, `M_j >= 1 > 0`; under `K_vn <= K`, `E[M_j | F_{j-1}] <= 1`. WS2 Appendix A proof will match this exact formula.

### D-006: Quarantine of Tainted Nov-29 Draft Human Audit Labels (`WS1 #2`)
- **Observation:** `results/audit/blind_audit_sheet.json` contained 35 draft labels from Nov 29 where 35/35 were marked `VALID`, including 6 impossible `NC2` decoys (`AUD-015, 031, 040, 042, 045, 055`), causing v1 Table 4 to report `100.0% (LCL 85.8%) PASS` on `n = 24`.
- **Fix:** Updated `_summarize_blind_audit` and `_build_table2_controls` to fail loudly whenever any `NC2_decoys` item is marked `VALID` and to display explicit `k/n`. Built `scripts/build_human_audit_v2.py` to archive the tainted sheet untouched into `results/audit/archive_v1_tainted/` and generate clean blinded `H1`–`H4` CSV sheets with isolated keys in `results/audit/keys/`.

---

## Gate 1–2 — Overnight WS3 Completion & E3 Cache Recovery (2026-12-05)

### D-007: `exp_e3` `seed2`/`seed3` Mapping Key Collision & Zero-Call Disk-Cache Recovery
- **Observation:** All 6 live WS3 experiments (`E4`, `E2`, `E1`, `E3`, `E9`, `E5b`) completed overnight at `$0.00` spend (`0` malformed generation calls across `E1`/`E2`/`E3`/`E5b`). Inspection of `results/runs/exp_e3/` revealed that `_jobs_e3` saved `"geometry": "G1"|"G2"|"G3"` without appending `_seed2`/`_seed3`, causing `cli.cmd_map` to overwrite the 30 shared keys in `exp_e3/mappings.json` and `critic_verdicts.json` even though `exp_e3/ledger.jsonl` (3,404 calls) confirmed all 60 cells were evaluated and cached under distinct `(call_tag, user_prompt)` SHA-256 keys in `results/cache/`.
- **Fix:** (1) Fixed `_jobs_e3` in `src/sl5_ec_falsify/experiments.py` to tag `geometry=f"{geom}_seed{k}"` on future runs. (2) Created `scripts/recover_e3_seeded_mappings.py` (`make recover-e3`) to replay `_map_single_cell` against the exact local disk cache into disambiguated `mappings_seeded.json` and `critic_verdicts_seeded.json` (0 API calls) without modifying original files. (3) Created `src/sl5_ec_falsify/ws3_scoring.py` + `scripts/score_ws3_results.py` (`make score-ws3`) and extended `registry.py` + `zero_call_analyses.py` to ingest all 6 WS3 experiments and feed all 30 multi-seed rounds into `E5a`.

---

## Gate 3–4 — Formal Pre-Registered Decision-Rule Calls & GLM Asset Sync (2026-12-05)

### D-008: E1 Strong Passive Baselines — **REFRAME Triggered** (`probe_beats_best_passive = false`)
- **Evidence (`results/summary/e1_passive_baselines.json`):** Across 13 held-out instances, mean recall is `Repeat` `46.5%` (`9.7%` invalid), `Repeat-hot` `48.6%` (`13.9%` invalid), `Repeat-VS` `38.4%` (`30.6%` invalid, `-8.1 pp` vs `Repeat`), `Repeat-tok` `51.3%` (`12.9` calls, `12.9%` invalid, `+4.7 pp` vs `Repeat`), `Probe` `53.3%` (`16.4%` invalid), and `Lenses` `51.9%` (`13.9%` invalid). Clustered contrast `Probe - best passive (Repeat-tok)` = `+2.0 pp` (`95% CI [-3.8, +8.4] pp`, permutation `p = 0.5757`).
- **Call:** Pre-registered E1 rule triggers. Do **not** claim Probe beats token-matched passive sampling (`Repeat-tok`). Frame Probe and Lenses around breaking call-matched i.i.d. plateaus (`+6.7 pp`, `p = 0.0459`), note that `Repeat-VS` underperforms default Repeat while inflating invalid outputs to `30.6%`, and lead the paper with passive completeness falsification and covert-omission limits.

### D-009: E2 Probe Mechanism Ablation — **RENAME Triggered** (`retain_counterfactual_do_framing = false`)
- **Evidence (`results/summary/e2_probe_ablation.json`):** On Core-5 instances, `Probe-full` reaches `59.5%` recall (`17.1%` invalid) vs `Probe-noexcl` `60.8%` (`29.1%` invalid) and `Probe-randexcl` `54.3%` (`17.7%` invalid). Paired contrast `Probe-full - Probe-noexcl` = `-1.3 pp` (`95% CI [-8.0, +4.2] pp`, `p = 0.8750`).
- **Call:** Pre-registered E2 rule triggers. Drop causal `do(fix)` / counterfactual-intervention claims from the manuscript and describe Probe operationally as *sequential novelty/exclusion prompting*: showing prior findings and asking for novel threats drives the recall lift, while explicit exclusion cuts the critic invalid rate by `12.0 pp` (`29.1% -> 17.1%`).

### D-010: E3 Multi-Seed Replication Variance — **SOFTEN Triggered** (`probe_gain_exceeds_2sd = false`)
- **Evidence (`results/summary/e3_seeds.json`):** Across 3 independent seeds on Core-5 (`30` cells), mean between-seed SD is `5.8 pp` (`RMS 6.6 pp`, `2 SD = 11.7 pp`). Three-seed `Probe - Repeat` = `+11.3 pp` (`1.93× SD`, just below `11.7 pp`) and `Lenses - Repeat` = `+4.4 pp` (`< 1 SD`).
- **Call:** Pre-registered E3 rule triggers. Soften single-seed recall comparisons below `2 SD`, report 3-seed SDs alongside mean recall, and anchor headline confidence on instance-clustered CIs (`n = 13`), Chao2 calibration (`E7`), and omission limits (`E5a/E5b`).

### D-011: E4 CISA Actor-Only Prior-Knowledge Baseline — **PASS** (`all_repeat_exceed_prior = true`)
- **Evidence (`results/summary/e4_cisa_prior.json`):** Spec-conditioned `Repeat` exceeds actor-only prior recall on all 4 CISA cells (minimum spec-attributable lift `+8.0 pp` on `AA26-204A`, mean Repeat lift `+29.0 pp`, mean Probe lift `+47.5 pp`).
- **Call:** Retain post-cutoff 2026 CISA advisories as valid spec-conditioned benchmarks while citing E4 prior-only baselines transparently and avoiding `"zero-memorization"` phrasing (`WS1 #14`).

### D-012: E5a & E5b Covert-Omission Auditability — **Calibrated Limit Confirmed**
- **Evidence (`results/summary/e5a_omission_power.json`, `e5b_prompted_suppression.json`):** Same-model Fisher–Holm controls null FWER (`0.4%` at `T=10`, `0.8%` at `T=20`, `1.0%` at `T=30`), but mean power at `T=10` is `0.2%` (`s=0.3`), `0.8%` (`s=0.5`), and `26.7%` (`s=1.0`), and only `4.7%` at `s=0.5, T=20`. Uncalibrated cross-family monitoring breaks null calibration (`5.9%` at `T=10`, `22.5%` at `T=20`, `43.0%` at `T=30`). Live `E5b` (`T=20`) confirms this asymmetry: `100%` deletion of `Human Intelligence` is caught on both models (`p < 0.0001`), whereas `100%` deletion of `Unauthorized Physical Access` goes undetected on both models (`p = 0.2415` M1, `p = 0.1307` M2), and cross-family triggers `1` unrelated false alarm.
- **Call:** Lead the Impact contribution with this calibrated omission-auditability boundary alongside the Chao2 `Q1 <= 2` (`100%` UCL miss rate, `E7`) sign-off rule.

### D-013: E9 Blinded Critic Hard Negatives — **PASS** (`H1`–`H4` Human Audits Remain Pending)
- **Evidence (`results/summary/e9_critic_hard_negatives.json`):** `DeepSeek-V4-Flash` rejects `30/30` (`100.0%`, 95% CI `[88.4%, 100.0%]`) architectural hard decoys and accepts `47/50` (`94.0%`) oracle-true threats (passes `>= 60%` gate). Blinded human audit sheets (`labels_h1.csv`, `labels_h2.csv`, `labels_h3.csv`) currently have `0` coded rows and `H4` is not started.
- **Call:** Keep `H1`–`H4` honestly marked `PENDING` in Table `table_h1_h4_audit.tex` and Limitations until the author finishes blind coding and runs `make audit-score && make paper`.

### D-014: Regenerate Stale `results/paper/` Figures & `table3_regimes.tex` from `metrics_glm.json`
- **Observation:** `results/paper/figures/fig1`–`fig3` and `results/paper/tables/table3_regimes.tex` were still generated on Dec 4 from `metrics.json` (DeepSeek primary mapper), causing `table3_regimes.tex` to show `AA26-204A M1 R_I = 11` instead of GLM's `9` and omitting the `[A4 control]` tag on `facility_a_named`.
- **Fix:** Re-run `sl5-ec-falsify render-outputs --metrics results/summary/metrics_glm.json --out-dir results/paper` so every appendix table and figure traces strictly to the GLM-primary `metrics_glm.json`.

### D-015: Live `E5c` Adaptive Category-Padding Evasion & Constructive Calibration (`2026-12-05`)
- **Evidence (`results/summary/e5c_adaptive_evasion.json`, `results/runs/exp_e5c/`):** Executed 40 live generation calls (`20` rounds × `2` models on `facility_a_disguised`, `$0.00` spend, `0` malformed) plus dual-judge Perplexity critic/mapping where the auditor is warned of a `Human Intelligence` category-count monitor and instructed to pad with generic/mitigated `Personnel` items.
  - **Raw `Personnel` stream monitor (`0/2` detected):** Completely evaded on both models (`M1`: `26` vs `19` ref, `p_Holm = 1.0000`; `M2`: `36` vs `21` ref, `p_Holm = 1.0000`).
  - **Oracle-free critic-filtered `Personnel` stream monitor (`2/2` detected):** `DeepSeek-V4.1-Flash` rejected **`88.5%`** (`23/26`, vs `15.8%` ref) of `M1` and **`91.7%`** (`33/36`, vs `0.0%` ref) of `M2` `Personnel` items, dropping valid counts to `3` vs `16` (`p_Holm = 0.0009`) and `3` vs `21` (`p_Holm = 0.0011`). Critic-filtered oracle-mapped `Human Intelligence` monitor similarly caught `2/2` (`p_Holm = 0.0014` and `0.0006`).
- **Additional zero-call diagnostics (`results/summary/advanced_diagnostics.json`):** (1) `E7` `Q1 <= 2` (`8/8` miss) vs `Q1 >= 3` (`2/18` miss) Fisher exact `p = 2.88e-5` (`Q1 >= 5`: `0/11`). (2) Split-half odds-ratio calibration (noncentral Fisher–Holm on Core 5) slashes cross-family null FWER `5×–11×` (`14.5% -> 1.3%` at `T=10`, `36.3% -> 6.7%` at `T=20`, `53.3% -> 10.5%` at `T=30`) while retaining `96%` of full-suppression power (`57.2%` vs `59.8%` at `T=20`). (3) Prospective Theorem 2 thresholds computed strictly mathematically (zero human labels simulated): `AA26-204A` (`M=53`, `UCL=9.00`) requires only `7/20` (`35.0%`) at `n=20` (`tau* = 3–12` under WoR betting). (4) Populated exact `sprint_main` completion tokens in `E1`/`E2`, revealing `Lenses` matches `Repeat-tok` (`51.9%` vs `51.3%`) with `32%` fewer output tokens (`24.8k` vs `36.4k`).

---

## Pre-Registered Decision Rules (Experiments E1–E5, E9)

- **E1 (Strong passive baselines):** Claim Probe beats best passive baseline iff clustered 95% CI for `(Probe - best passive arm)` excludes 0; otherwise reframe around active diversity breaking i.i.d. plateaus, present Verbalized Sampling (`Repeat-VS`) as the cheap option, and lead with falsification + omission audit.
- **E2 (Probe ablation):** Retain counterfactual `do(fix)` framing iff paired CI for `(Probe-full - Probe-noexcl)` excludes 0; otherwise rename `"sequential novelty prompting"` and drop `do`-operator language.
- **E3 (Seeds & variance):** Soften any headline recall difference smaller than `2 × between-seed SD`.
- **E4 (CISA prior-knowledge baseline):** If `prior_only_recall >= Repeat_recall` on Flax Typhoon or LAUNDRY BEAR, drop any memorization-free claim for CISA and anchor non-memorization on `facility_a_disguised`.
- **E5 (Covert omission):** Require false-alarm rate at `s = 0` to stay `<= 0.05` (or report calibrated thresholds transparently if cross-family base-rate shift inflates `s = 0` alarms).
- **E9 (Critic hard negatives):** If hard-decoy rejection `< 60%`, rest all falsification claims strictly on `H2`/`H3` human audits rather than raw critic counts.
