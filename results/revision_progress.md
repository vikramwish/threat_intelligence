# Revision progress (audit-driven revision of sl5-ec-falsify)

Resume from this file alone. Branch: `reviewer-revision`. Never push. Audit: `~/audit_report_threat_intelligence.md`.

## Status
| Phase | State | Commit / tag |
|---|---|---|
| 0 Safety | done | `5551f19`, `f95fba6` |
| 1 Make existing paper true | done | tag `checkpoint-1` |
| 2 Pipeline fixes + re-score | done | tag `checkpoint-2` |
| 3 Frontier work | pending | — |
| 4 Freeze + pre-register | pending | — |
| 5 Confirmatory run | pending | — |
| 6 Rewrite | pending | — |
| 7 Verify | pending | — |

## Phase 0 (done)
- Pending work committed (`5551f19`, `f95fba6`). `atmos-space-cargo/` is an unrelated untracked directory and was left alone.
- Backup of `main.tex` and `main.pdf`: `~/paper_backups/<timestamp>/` (created 2026-12-05).
- `results/runs/MANIFEST.sha256`: SHA-256 of all 481 files under `results/runs/` at that time (force-added; the directory is otherwise git-ignored).

## Architecture of the revision pipeline (read this before touching code)
- `src/sl5_ec_falsify/rev/` is the single scoring path for everything in the revised paper.
  - `data.py`: raw cell + judge outputs -> `CellScore` (incidence matrix, off-oracle/rejected rate, critic rejection rate, tokens).
  - `dev.py`, `build.py`: development-set analyses; each declares its registry facts (`facts.py`).
  - `omission.py`: covert-omission simulation on disjoint calibration/evaluation rounds.
- Every `results/summary/rev_*.json` carries a `facts` block; `registry.py::_register_revision_facts` ingests them. Macros from this pipeline start with `\Rv`.
- Entry point: `scripts/run_revision_analyses.py`.

## Decisions (each: choice, reason)
1. `atmos-space-cargo/` not committed: unrelated to the project.
2. New revision numbers are computed by a new, small module (`rev/`) instead of patching the 1,900-line legacy registry: one scoring path, testable, and the same code scores development and confirmatory data.
3. Endpoint liveness was checked on 2026-12-05 with a contentless ping (`Return {"ok": true}`) written to `/tmp/ping`; all six endpoints answered. No development or fresh data were sent.


## Phase 1 (done, tag `checkpoint-1`)
- `main.tex` was rewritten (not patched) as a development-only paper; the pre-revision file is in `~/paper_backups/<timestamp>/`, the checkpoint-1 file in `~/paper_backups/checkpoint-1/`. `main.tex` is untracked by design, so the backups are the only history.
- Build: `make paper NO_OPEN=1` (XeLaTeX). `make paper` now runs `scripts/run_revision_analyses.py`, which writes `results/summary/rev_{dev,omission,misc}.json`, `paper/tables/rv_*.tex`, the three new figures, and rebuilds the registry.
- Verified in the compiled PDF (pdftotext): none of "pre-registered", "halting after", "more reliably", "plateaus below half", "invalid rate", "orthogonal", "held-out", "30/30", "94.0%", "frozen" occurs. `make verify-paper` and `make check` pass (98 tests).
- Audit numbers reproduced by the new pipeline: CISA Probe-Repeat -1.7 pp (original prompts) vs +18.5 pp; AA26-204A M1 Probe 10/25 vs 17/25; E2 critic-rejection difference +3.1 pp; Lenses-Repeat +14.3 pp (lens-named) vs -1.8 pp (other); Theorem-2 distinct share 39-63%.
- F22: `make score-ws3` re-run so legacy summaries are current. The registry stamp is the commit of the code that generated it (it is committed one commit later by construction).
- Orphan figures (`fig1_link_barrier_falsification`, `fig2_regimes_and_nc1`): nothing in the paper uses `metrics.json`; the files were already absent from the tree and `render-outputs` does not generate them.

## Decisions made in Phase 1
4. Rewrote the paper around the revision pipeline rather than editing sentence by sentence: every sentence the audit touched had to change and the old structure led with claims that no longer hold.
5. Dropped from the paper (claims less; none could be re-verified under one judging pipeline): the four-regime taxonomy and Table 12, the E6 portfolio analysis, the Pareto figure, the REML and McNemar side analyses, the cross-model union lift, the role-separation schematic (it carried hand-typed numbers and the E9 claim), and Fig 6B/6C. Their artifacts stay on disk.
6. Omission simulation (F09) re-implemented in `rev/omission.py` instead of patching the legacy E5a: per instance, random disjoint calibration/evaluation halves, T drawn without replacement and capped at the evaluation pool (15), Clopper-Pearson Monte Carlo intervals, 10,000 trials per point. The legacy pooled E5a and the split-half diagnostic are superseded and no longer cited.
7. G1 "items no method found" is defined per benchmark family and oracle ID (not found by Repeat, Probe or Lenses on either model in any cell of that family).
8. Theory-table values, dates and counts are computed (`rev/misc.py`) so that no result is typed by hand. Design constants (ten calls, alpha, the audit size of twenty) are written as words or symbols.
9. E5b/E5c are reported as illustrations from the legacy summaries (legacy `\Reg` macros) until Phase 2 decides whether to re-score them.

## Next: Phase 2
- Judging pipeline to use everywhere: Adaption `deepseek-v4-flash` critic + Adaption `glm-5.3-flash` mapper, no fallbacks (reason: same provider as the generators, no promo expiry, no 1 RPS cap).
- Critic v3: sees previously accepted mechanisms and returns validity and duplicate flags separately (validity drives recall; non-duplicate accepted items give the oracle-free distinct count).
- Then: E9/NC2 neutral re-run, re-score all development arms into `results/runs/rejudge_v3/<run>/`, Lenses-neutral on 13 x 2.

## Phase 2 (in progress) — state at last save
- Done in code (uncommitted until next commit): `client.py` logs `returned_model` in ledger and cache (F19, verified live: all four models return their requested ID); `oracles.py::parse_cisa_advisory(clean_redaction=True)` and ATT&CK technique names in oracle metadata (F04, F18); `rev/pipeline.py` with critic v3 / mapper v3 (`Judge.judge_cell`), neutral item IDs `C01..`, `NEUTRAL_LENSES` and `run_lenses_neutral`.
- Decision 10 (F10): the critic sees previously accepted mechanisms and returns `validity` and `duplicate` separately. Reason: needs no embedding model, gives an oracle-free distinct count that FW2 can use as its reward, and keeps recall unaffected by duplication (a repeat of a valid threat still counts as a detection).
- Decision 11: development CISA instances keep the legacy prompt text (with redaction markers) because development generations are not re-run; clean redaction applies to fresh instances only. Disclosed in the paper.
- Decision 12: the mapper maps critic-accepted threats only (rejected ones cannot count toward recall); one mapper, so mapper agreement (kappa) is reported from the legacy two-mapper data as a limitation.
- Decision 13: generator responses that are invalid after the client's single in-call retry are kept as empty rounds in all new runs (no cross-run re-requests).
- Lenses-neutral wording: `rev/pipeline.py::NEUTRAL_LENSES`. Diff from the original lenses: no framework names (STRIDE, STPA-Sec, ICD705), no vector vocabulary; a test asserts zero content-word overlap with `data/raw/rand_38_vectors.csv` and zero forbidden terms. Original lens overlap words: information, network, protocol, software / break, control / armed, channel, emanation, physical, security, side / chain, compromise, data, hardware, supply, vendor / leverage, organizational, placement.
- Still to do in Phase 2: script `scripts/run_phase2.py` (E9+NC2 neutral re-run -> `results/runs/rev_e9_nc2/`; re-judge `sprint_main`, `exp_e1`, `exp_e2`, `exp_e3` and the new `dev_lenses_neutral` into `results/runs/rejudge_v3/<run>/{mappings,critic_verdicts}.json` keyed by cell stem; generate Lenses-neutral into `results/runs/dev_lenses_neutral/`), then `make paper`, update paper text for single pipeline, tag `checkpoint-2`.
- Planned designs for later phases (so a fresh session can continue):
  - FW1: lists = method x model cells; log-linear Poisson models with AIC-selected pairwise interactions and profile-likelihood CI, ICE and Chao2 on lists; budget-matched passive control = {Repeat, Repeat_tok, Repeat_hot} x 2 models vs diverse {Repeat, Probe, Lenses} x 2; remark: TV <= 1 - prod(1 - eta_j) for non-identical independent sources.
  - FW2: factorised Thompson sampling (Gamma-Poisson) over 7 frames and 2 models, 20 calls per instance, reward = critic-v3 valid non-duplicate count; compare with two-model unions of Repeat/Probe/Lenses-neutral at 20 calls.
  - FW3: run `configs/exp/e5d_critic_aware_padding.yaml` (2 cells x 20 calls). FW4: union recall vs number of lists.
  - Confirmatory: new RAND-SL3 bundles (new seed, n from G3 power, max 40), fresh CISA advisories after 2026-11-24 if any; Repeat stream of 40 calls per cell (first 10 = Repeat arm; prefixes give token-matched Repeat; 4 blocks give the passive MSE control).
- Decision 14 (supersedes the provider named under "Next: Phase 2"): the single judging pipeline is Perplexity `deepseek-v4.1-flash` (critic v3) + Perplexity `glm-5.3-flash` (mapper v3), no fallbacks, mapper batch 6. Reason: on 2026-12-05 the Adaption judge endpoints took ~60 s per call while generation was running (7 critic calls in 6 minutes), which makes ~7,000 development and >10,000 confirmatory judge calls infeasible; Perplexity answered in 1-7 s. Generators stay on Adaption (`qwen3.5-397b`, `gemma-4-31b-it`). A partial Adaption re-judge attempt left files under `results/runs/rejudge_v3/sprint_main/` (ledger only); it is superseded and its cache keys differ (provider is part of the key).
- Running: `scripts/run_phase2.py --e9 --lenses-neutral` (log `/tmp/audit/phase2_gen.log`), then `--rejudge`.
- Running since 2026-12-05 (background, resumable through the disk cache): `scripts/run_phase2.py --rejudge --runs sprint_main,exp_e1,exp_e2,exp_e3 --workers 8` -> `results/runs/rejudge_v3/<run>/` (log `/tmp/audit/phase2_rejudge.log`, ~0.85 calls/s, ~7k calls). After `dev_lenses_neutral` generation finishes, run `--rejudge --runs dev_lenses_neutral`. If a process died, re-run the same command; finished cells are skipped and cached calls are free.
- `rev/mse.py` (FW1 estimators: history table, Poisson IRLS with small ridge, AIC/BIC forward selection of pairwise interactions, profile-likelihood interval, Chao2/ICE on lists) is written and smoke-tested; not yet wired into `scripts/run_revision_analyses.py` (planned hook name: `run_frontier`), no tests yet. ICE in this repo returns no real interval: report its point estimate only.
- `scripts/run_revision_analyses.py::judging_sources()` switches automatically to `rejudge_v3` once `rejudge_v3/sprint_main/mappings.json` exists; all `\Rv` development numbers then come from the single pipeline. After re-scoring: re-run `make paper NO_OPEN=1`, then rewrite Section 4 "Judging pipelines" (one pipeline) and report how headline numbers moved (keep a copy of the legacy `rev_dev.json` as `results/summary/legacy_dev_snapshot.json`, without a `facts` block, and register deltas).
- `rev/frontier.py` written and smoke-tested on legacy judging: `run_fw1` (sets passive = {Repeat, Repeat_tok, Repeat_hot} x 2 models, diverse = {Repeat, Probe, Lenses} x 2, diverse_neutral, diverse_all; estimators log-linear AIC/BIC with profile interval, Chao2 on lists, Chao2 on pooled calls, ICE point only; Repeat-alone Chao2 baseline; paired instance-level contrasts diverse vs passive) and `run_fw4` (union recall vs number of lists, all subsets). Not yet wired into `scripts/run_revision_analyses.py` (add a `run_frontier()` function there writing `results/summary/rev_frontier.json` with facts, plus tables/figure), no tests yet.
- Preliminary FW1/FW4 reading on LEGACY judging (to be recomputed after re-scoring; do not cite): log-linear AIC interval covers S_true in 9/13 instances with passive lists vs 6/13 with diverse lists (difference not significant, p = 0.375); Chao2 on pooled calls covers 8/13 (passive) vs 12/13 (diverse); Repeat-alone Chao2 57.7%. Union recall of six lists: passive 73.8%, diverse 81.4% (+7.6 pp, p = 0.004). So diversity raises what is found but did not make list-level intervals more reliable; report whichever way it comes out after re-scoring.
- `scripts/run_revision_analyses.py` now also registers `RvLegacy*` facts (how headline numbers moved) when v3 judging is active.
- Decision 15: critic v3 and mapper v3 prompts ask for no rationale ("Give no explanations."). Reason: with rationales the critic produced 3.5-4k output tokens per call and hit the token cap in 6% of calls. A second partial re-judge directory made with the draft prompt was renamed `results/runs/rejudge_v3_prompt_draft_aborted/` (superseded, not used). The re-judge was restarted with 20 workers.
- The first `--e9 --lenses-neutral` process was started before Decisions 14-15 and was killed before it reached E9 (it would have used the superseded Adaption critic and draft prompt). Restarted as `scripts/run_phase2.py --lenses-neutral --e9 --workers 8` (log `/tmp/audit/phase2_gen2.log`); Lenses-neutral generations are reused from the disk cache. E9/NC2 neutral results land in `results/runs/rev_e9_nc2/report.json`.
- Lesson: never run two Perplexity-judged processes at once (the 1 RPS cap is per key; two throttles collide, calls 429 and both processes stalled at 22:40 IST on 2026-12-05). `run_phase2.py` now retries a cell after transient errors. Order from here: (1) `--rejudge --runs sprint_main,exp_e1,exp_e2,exp_e3,dev_lenses_neutral --workers 12`, (2) `--e9`. All 26 `dev_lenses_neutral` cells are generated.
- Root cause of the stalls: all worker threads were asleep in `client._throttle_perplexity` (stack dump via `PHASE2_DUMP_AFTER`), i.e. a 429 carried a long `retry-after` that paused every thread. `client.py` now caps that pause at 5 s and prints the raw header. Re-judge restarted: `scripts/run_phase2.py --rejudge --workers 12` (log `/tmp/audit/phase2_rejudge.log`).
- Decision 16 (FINAL judging pipeline; supersedes Decisions 14 and the provider part of 15): critic v3 = Adaption `deepseek-v4-flash`; mapper v3 = Perplexity `perplexity/glm-5.3-flash`, mapper batch 12; no fallbacks; identical for every development and confirmatory cell. Reasons, measured 2026-12-05/06: (a) Perplexity enforces a long-window quota of roughly 1,000 requests/hour (429 with `retry-after` ~1,000 s), which makes a Perplexity critic (10 calls per cell) take >10 h for the planned runs; (b) on Adaption the critic answers in 11-15 s with valid JSON and can run in parallel, but the Adaption-hosted GLM mapper spent 2-8k reasoning tokens per call and returned truncated, invalid JSON in 4 of 6 test calls, while Perplexity GLM answers in ~1 s. So the critic runs on Adaption and the mapper on Perplexity. Judging must not overlap with Adaption generation (it slows to ~60 s per call). Partial outputs of abandoned attempts are kept, unused, in `results/runs/rejudge_v3_adaption_aborted/`, `rejudge_v3_prompt_draft_aborted/`, `rejudge_v3_perplexity_critic_aborted/`.
- Next command: `scripts/run_phase2.py --rejudge --workers 16` (all five development runs), then `--e9`, then `make paper NO_OPEN=1`.
- Measured 2026-12-06 ~00:10 IST: the Adaption critic sustains ~0.25 calls/s in total whatever the worker count (latency ~60 s at 16 workers, ~12 s at 1), and the Perplexity mapper ~0.25 calls/s. The development re-judge (~3,160 critic calls) therefore needs ~3.5 h; it is running (`/tmp/audit/phase2_rejudge.log`; progress = lines containing "judged"; 316 cells in total across five runs). Check with `grep -c judged /tmp/audit/phase2_rejudge.log`; if the process is gone and cells remain, restart the same command (cached calls are free).
- Consequence for Phase 4: generation and critic share the Adaption throughput, so the confirmatory design must be sized to the measured rate (~900 Adaption calls/hour): choose the number of bundles from the G3 power calculation but cap total Adaption calls; record the achieved power.
- 2026-12-06 ~01:20 IST: re-judge at 61/316 cells (~12 cells per 10 minutes). It keeps running in the background; nothing else is in flight. When it reaches 316: run `scripts/run_phase2.py --e9`, then `make paper NO_OPEN=1`, rewrite the "Judging pipelines" paragraph for the single pipeline, add Lenses-neutral and E9/NC2 neutral results, commit and tag `checkpoint-2`.
- 2026-12-06 ~02:45 IST: re-judge at 218/264 lines "judged" (sprint_main 80, exp_e1 78, exp_e2 20 complete; exp_e3 in progress, then dev_lenses_neutral 26). Still running in the background.
- 2026-12-06 ~03:35 IST: development re-judge COMPLETE (264 cells: sprint_main 80, exp_e1 78, exp_e2 20, exp_e3 60, dev_lenses_neutral 26) in `results/runs/rejudge_v3/`. E9/NC2 neutral re-run started (`/tmp/audit/phase2_e9.log`). Next: `make paper NO_OPEN=1` (switches to v3 judging automatically), paper text update, tag `checkpoint-2`.

## Development numbers under the single judging pipeline (v3), computed 2026-12-06 (`results/summary/rev_dev.json`, `rev_frontier.json`)
- Recall: Repeat 45.4%, Probe 52.3%, Lenses-original 50.7%, Lenses-neutral 47.1% (legacy: 46.5 / 53.3 / 51.9).
- Probe - Repeat +6.9 pp [+0.2, +14.1], p = 0.088 (legacy +6.7, p = 0.046). Lenses-original - Repeat +5.3 pp [+1.2, +9.3], p = 0.034. Lenses-neutral - Repeat +1.7 pp [-3.0, +6.4], p = 0.50.
- Lens-named vs other categories: original +16.0 pp vs -2.4 pp; neutral +5.8 pp [-2.4, +14.5] vs -0.3 pp. Reading: most of the Lenses gain goes away when the wording stops naming the answers.
- CISA Probe - Repeat +12.5 pp (original prompts -1.7 pp). Never-detected share 56.4% (52.7% excluding never-found). Chao2 UCL below truth in 8/8 cells with Q1 <= 2.
- G3 zero-coverage vectors: Repeat 34.3%, Probe 55.9%, Lenses-original 43.5%, Lenses-neutral 35.9%; Probe - Repeat +21.6 pp [-1.9, +45.5] p = 0.125; Probe - Lenses-neutral +20.0 pp [-3.0, +42.2] p = 0.156 (10 bundles). Use these (mean and SD of per-bundle differences in `rev_dev.json -> zero_coverage.contrasts`) for the Phase 4 power calculation.
- FW1 (13 instances): interval covers S_true — log-linear AIC: passive lists 7/13, diverse 4/13, diverse-neutral 6/13, all eight lists 4/13; Chao2 on pooled calls: passive 9/13, diverse 10/13, all 11/13; Chao2 on lists: passive 9/13, diverse 8/13, diverse-neutral 11/13; Repeat alone 57.7%. Reading: source diversity did NOT make log-linear intervals more reliable on the development set (they get narrower and miss); pooled-call Chao2 over diverse sources is the only candidate worth carrying forward, and only as a two-sided prediction.
- State: `make paper` not yet re-run on v3; E9/NC2 neutral run in progress (`/tmp/audit/phase2_e9.log`, output `results/runs/rev_e9_nc2/report.json`); a summary `rev_e9.json` with facts still has to be written (count valid by kind: hard_decoy, impossible, oracle_true).

## Phase 2 (done, tag `checkpoint-2`, 2026-12-06)
- E9/NC2 neutral re-run (`results/runs/rev_e9_nc2/report.json`, summary `results/summary/rev_e9.json`): hard decoys rejected 28/30, impossible air-gap items rejected 30/30, oracle-true items accepted 49/50. Presentation: positional IDs `C01..`, blank preconditions for every item, kinds shuffled within instance, independent batches of six. These numbers go into the paper in Phase 6 only (macros `\RvENine*`).
- Paper rebuilt on v3 judging (`make paper NO_OPEN=1`, `make check` 103 tests pass). `main.tex` at this point: `~/paper_backups/checkpoint-2/`. Text now states one judging pipeline and how headline numbers moved (`\RvLegacy*`).
- `results/runs/MANIFEST.sha256` regenerated to include the new run directories.
- Decision 17: Theorem-2 pool size M now counts unique strings among accepted mechanisms the critic did not flag as duplicates (v3); stated in the paper as unvalidated.
- Decision 18: E5b/E5c stay scored by the superseded pipelines and are labelled as such (illustrations only); E5d (FW3) will be scored with v3 against v3-scored references.
- Observed under v3: critic rejection rates are low (1-3%); G3 (zero-coverage) is weaker than the audit found: Probe - Lenses-neutral +20.0 pp, p = 0.156; Lenses-original M2-only gain +8.3 pp.

## Next: Phase 3
- FW1/FW4 are computed (`rev_frontier.json`) but have no tests, table or figure yet, and no paper text. Add tests for `rev/mse.py` and `rev/frontier.py`.
- FW2 (adaptive policy) and FW3 (E5d) need generation + critic calls on Adaption (~0.25 calls/s shared). Keep FW2 small: 13 instances x 20 calls, critic after every call.
