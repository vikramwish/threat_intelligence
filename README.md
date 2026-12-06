# The Completeness Illusion

**Finite-sample limits of repeated AI threat reviews, with a development-set study of elicitation and omission monitoring.**

This repository contains the audit-driven `reviewer-revision` of the `sl5-ec-falsify` hackathon project. The central claim is deliberately narrow: repeated identical threat-review calls cannot, by themselves, certify that the review is complete. Development-set prompting comparisons are exploratory; the fresh-instance confirmatory design is pre-registered separately.

## Current evidentiary status

- **Established theoretically:** passive repeated sampling has a finite-sample indistinguishability barrier; low-probability threat mass need not leave a trace in repeated output.
- **Development set only:** the 13-instance prompting, capture–recapture, omission, and control analyses were visible during prompt/judge development and are labelled exploratory in the manuscript.
- **Confirmatory experiment:** pre-registered at `docs/preregistration/confirmatory.md` and frozen at tag `confirmatory-freeze`. Read `results/revision_progress.md` for the current run status rather than treating development numbers as confirmatory.
- **Follow-up pilot:** pre-registered at `followup/preregistration.md`. It uses a separate cache/output namespace and does not alter the frozen confirmatory hypotheses or pipeline.
- **Human validation:** H1/H2/H3 sheets exist, but substantive human validation remains pending unless `results/revision_progress.md` says otherwise.

## Important files

```text
docs/preregistration/confirmatory.md   frozen confirmatory pre-registration
followup/preregistration.md            follow-up pilot pre-registration
results/revision_progress.md           audit log, decisions, run state, and deviations
results/followup_status.md             follow-up pilot milestones and P2-protection decisions
results/followup_ops.md                operational recovery commands and stopping rules
results/summary/rev_dev.json           development-set summary used by the revision
results/summary/rev_power.json         pre-registered power/design quantities
results/summary/head_union_dev.json    no-API exploratory head/union/token-rescue analysis
paper/numbers.tex                      generated LaTeX macros from results/registry.json
paper/tables/rv_*.tex                  generated revision tables
results/runs/MANIFEST.sha256           checksums of the archived run artifacts
```

Private working notes and the manuscript scaffold live under `research/` on the author's machine. That directory is intentionally gitignored; `make check` includes a privacy guard that prevents it being tracked.

## Reproducing the tables and numbers

The generated tables, figure PDFs, registry, and analysis summaries needed to audit the numbers are tracked in this repository. Start with:

```bash
uv sync
make check
```

Then inspect the generated artifacts directly:

```bash
ls paper/tables/rv_*.tex
ls results/paper/figures/
python -m json.tool results/summary/rev_dev.json | less
python -m json.tool results/registry.json | less
```

To regenerate the analysis rather than inspect committed artifacts, the raw run outputs must first be present under `results/runs/`; they are large and are not committed wholesale. `results/runs/MANIFEST.sha256` records their expected hashes. With those artifacts restored, run:

```bash
make paper NO_OPEN=1
make verify-paper
```

`make paper` recomputes the zero-API summaries, registry, tables, figures, and manuscript PDF when the manuscript scaffold is present. It does not make model API calls.

## Confirmatory audit trail

The confirmatory runner is intentionally frozen:

```bash
uv run --no-sync python scripts/run_confirmatory.py --adaptive no --workers 24
uv run --no-sync python scripts/analyze_confirmatory.py
```

The runner refuses to start unless frozen paths are byte-identical to tag `confirmatory-freeze`. Do not run it casually: it consumes API budget and must not be run concurrently with another judged experiment. Its pre-registration, including hypotheses P1–P5, Holm correction, exclusion rules, the public-fresh-bundle caveat, and the absence of a confirmatory CISA instance, is in `docs/preregistration/confirmatory.md`.

## Follow-up pilot audit trail

The follow-up pilot is pre-registered in `followup/preregistration.md`. Its code lives in `followup/`; its cache and outputs must remain in `results/cache_followup/` and `results/runs/followup_pilot/`, never in the frozen confirmatory namespaces. The operational commands and pause/resume rules are in `results/followup_ops.md`.

## Quality gates

```bash
make check          # Ruff, 119 tests, privacy guard, secret scan
make verify-paper   # registry/manifest/manuscript consistency checks
```

The test suite uses mocks for pipeline tests. Live model calls require user-provided API keys and are never part of `make check`.

## Safety and scope

This is defensive security research. Specifications and outputs are intended to remain at the attack-vector/category level, not operational exploit instructions. Do not use the harness to optimize concealment of omissions or to generate exploit detail.

## License and provenance

Code is released under the [MIT License](LICENSE). Public security frameworks and datasets retain their upstream licenses: SL5 Standard v0.1.3, NIST SP 800-53 Rev. 5, RAND RR-A2849-1/RR-A4704-1, and CISA joint advisories.
