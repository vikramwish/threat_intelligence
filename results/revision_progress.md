# Revision progress (audit-driven revision of sl5-ec-falsify)

Resume from this file alone. Branch: `reviewer-revision`. Never push. Audit: `~/audit_report_threat_intelligence.md`.

## Status
| Phase | State | Commit / tag |
|---|---|---|
| 0 Safety | done | `5551f19`, `f95fba6` |
| 1 Make existing paper true | done | tag `checkpoint-1` |
| 2 Pipeline fixes + re-score | pending | — |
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
