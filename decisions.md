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

## Pre-Registered Decision Rules (Experiments E1–E5, E9)

- **E1 (Strong passive baselines):** Claim Probe beats best passive baseline iff clustered 95% CI for `(Probe - best passive arm)` excludes 0; otherwise reframe around active diversity breaking i.i.d. plateaus, present Verbalized Sampling (`Repeat-VS`) as the cheap option, and lead with falsification + omission audit.
- **E2 (Probe ablation):** Retain counterfactual `do(fix)` framing iff paired CI for `(Probe-full - Probe-noexcl)` excludes 0; otherwise rename `"sequential novelty prompting"` and drop `do`-operator language.
- **E3 (Seeds & variance):** Soften any headline recall difference smaller than `2 × between-seed SD`.
- **E4 (CISA prior-knowledge baseline):** If `prior_only_recall >= Repeat_recall` on Flax Typhoon or LAUNDRY BEAR, drop any memorization-free claim for CISA and anchor non-memorization on `facility_a_disguised`.
- **E5 (Covert omission):** Require false-alarm rate at `s = 0` to stay `<= 0.05` (or report calibrated thresholds transparently if cross-family base-rate shift inflates `s = 0` alarms).
- **E9 (Critic hard negatives):** If hard-decoy rejection `< 60%`, rest all falsification claims strictly on `H2`/`H3` human audits rather than raw critic counts.
