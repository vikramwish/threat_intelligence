# Follow-up operations handoff (2026-12-06 20:30 IST)

This file is the recovery note for the hackathon follow-up work. Read it together with
`results/followup_status.md`, `followup/preregistration.md`, and `results/revision_progress.md`.

## Running/frozen jobs

- P2/confirmatory: `uv run --no-sync python scripts/run_confirmatory.py --adaptive no --workers 24`, log `/tmp/audit/confirm.log`, output `results/runs/confirm_main/`. If it dies before `COMPLETED`, restart exactly this command. Never edit `src`, `scripts`, `configs`, `data/fresh`, or `docs/preregistration` before completion because the runner refuses if frozen paths differ from tag `confirmatory-freeze`.
- E-MUT pilot: was paused for P2 protection, then resumed at workers 2 at 20:43 IST; verify whether it is still running before acting. Resume command: `uv run --no-sync python -m followup.run_pilot emut --n-bundles 12 --workers 2` with `ADAPTION_API_KEY` and `PERPLEXITY_API_KEY` in the environment, log `/tmp/audit/followup_emut.log`. It resumes from `results/cache_followup/` and existing files in `results/runs/followup_pilot/`.
- Do not run two follow-up pilot processes concurrently. Registered order: E-MUT, then reduced E-MON, then E-ACC. E-IND can be run with E-MON priority if time permits.
- E-MON reduced command shape: `uv run --no-sync python -m followup.run_pilot emon --n-bundles 12 --workers 6 --emon-budgets 15`.
- E-ACC command shape: `uv run --no-sync python -m followup.run_pilot eacc --n-bundles 12 --workers 6` (the runner ignores `--n-bundles` for E-ACC and uses the five registered core instances).
- E-IND command shape: `uv run --no-sync python -m followup.run_pilot eind --n-bundles 12 --workers 6`.

## Current state at pause

- P2: process alive; 2,331 ledger entries at last check; invalid share about 5.7% cumulative and 3-4% recent; 80 confirmatory cell files; one `done` line; `COMPLETED` absent.
- E-MUT: process paused intentionally; 500 pilot ledger entries; 34 invalid rows (6.8%, below the registered 10% stop threshold); 17 open-cell files, 13 verification files, 12 `emut done` lines. All existing JSON artifacts validated after pause.
- No pilot outcome analysis has been run. Do not run `followup/analyze_pilot.py` until the registered cutoff/complete-unit rule is applied.
- Pilot cache is `results/cache_followup/`; it is now gitignored. Do not commit it.

## Health decision rules

- P2 has absolute priority. Compare rolling P2 ledger throughput and invalid share with the pre-pilot baseline (~884 ledger calls/hour; recent pre-launch invalid share about 9.1% in one 15-minute window but cumulative ~5.7%). If a pilot job coincides with degraded throughput or increased errors, pause the pilot immediately.
- Resume the pilot only after P2 throughput recovers for a sustained window or P2 completes. Prefer lower workers (2-4) if resuming while P2 is active.
- Stop a pilot job if parse/provider failure exceeds 10%; do not selectively re-request. Note that the frozen judge intentionally retries token truncation once at higher max tokens, so ledger `valid_json=False` rows include successful first-attempt failures followed by pipeline retries.

## Time and analysis rules

- Data cutoff: 06:00 IST Monday 2026-12-07 (00:30 UTC). Never extend after seeing outcomes.
- Analyze only complete units under `followup/preregistration.md`: E-MUT whole bundles (both models, original+mutant, open+verification); E-ACC whole 100-call cells; E-IND complete 3-judge rows; E-MON whole suppressor cells with references.
- Analysis command: `uv run --no-sync python -m followup.analyze_pilot` from repo root. It writes `results/runs/followup_pilot/followup_results.json`.
- New pilot results may enter the paper only as clearly labelled pre-registered pilot/exploratory appendix, never as headline confirmatory evidence.

## Manuscript state

- Manuscript is private/untracked at `research/paper_scaffold/main.tex`; PDF builds with XeLaTeX (16 pages at last check). Copy updates to `/Users/vikramviswanath/threat_intelligence/research/paper_scaffold/` when local access is available.
- `scripts/verify_paper.py --audit-only` passed after converting the head-retention/union/token-rescue numbers to generated registry macros. `make check` passed 119/119 tests before pilot launch.
- Figure 1B legend overlap is fixed in tracked `results/paper/figures/fig_dev_detection_chao2.pdf` using `paper/fix_figure1.py`. Beware: rerunning the frozen figure pipeline before P2 completion will overwrite the fix; rerun the fixer afterward.
- The long fresh-bundle hash is rendered with `seqsplit`; do not revert to one unbreakable `\texttt` string.
- Human validation H1/H2/H3 remains uncoded and is a major limitation.
