# Submission notes — working draft

Status as of 2026-12-06 21:45 IST. Update before freeze; do not treat this as final.

## Current commit and run state

- Latest pushed commit at this note: `fcd7103` plus any later commits visible in `git log`.
- P2 confirmatory run: in progress; `results/runs/confirm_main/COMPLETED` absent at this writing.
- Follow-up pilot: E-MUT resumed at two workers after a P2-protection pause; no pilot outcome analysis has been run.
- API spend: provider ledgers currently report `cost_usd=0.0`; token counts are the available usage proxy in the run ledgers.

## Strongest expected judge objections

1. **Human validation is pending.** The critic/mapper are LLM-based, so circularity and judge error remain central. The manuscript states this limitation and the neutral mechanical check does not resolve it.
2. **The development instances were visible during prompt and judge development.** The paper therefore labels those results exploratory; only the frozen fresh-instance run is confirmatory. If P2 is incomplete at freeze, the manuscript must continue to say so rather than implying confirmation.
3. **Reproducibility is partial in the public repository.** Generated summaries/tables/figures/registry are tracked, but bulk raw outputs are archived outside the main repository and the manuscript scaffold is private pending human review. This must be fixed or explicitly disclosed at submission.
4. **Fresh confirmatory bundles were public before the run.** They were fresh to this pipeline but not secret, so future-model training contamination cannot be excluded; there is also no confirmatory CISA instance.
5. **The mutation pilot is small and indirect.** It tests control-use through residual-risk status, not full semantic understanding; equivalent mutants require audit and low power/null results must be reported as such.

## Checklist before freeze

- [ ] `make check` passes.
- [ ] `make verify-paper` passes and the PDF builds.
- [ ] P2 text matches `results/runs/confirm_main/` ledger and `COMPLETED` state at freeze.
- [ ] Pilot results, if any, are labelled pre-registered pilot/exploratory and use complete units only.
- [ ] MANIFEST hashes cover new run directories or the omission is disclosed.
- [ ] No hand-typed empirical numbers in the manuscript.
- [ ] README accurately explains reproduction limits.
- [ ] Final commit, P2 reading, token usage/spend proxy, changes, and known issues are written here.
