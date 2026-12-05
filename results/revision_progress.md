# Revision progress (audit-driven revision of sl5-ec-falsify)

Resume from this file alone. Branch: `reviewer-revision`. Never push. Audit: `~/audit_report_threat_intelligence.md`.

## Status
| Phase | State | Commit / tag |
|---|---|---|
| 0 Safety | done | `5551f19`, `f95fba6` |
| 1 Make existing paper true | in progress | — |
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

## Next
- Finish Phase 1 (see checklist in the task): tables, figures, tests, rewrite of `main.tex`, delete orphan figures, tag `checkpoint-1`.
