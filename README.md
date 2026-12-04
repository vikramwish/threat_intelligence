# Breaking Link's Barrier in LLMs (`sl5-ec-falsify`)

**Oracle-Free Falsification of Capture–Recapture Completeness and Blind-Spot Decomposition in Frontier AI Threat Modelling**

> Built for the **Apart Research × Security Level 5 (SL5) Threat Intelligence & Threat Modelling Sprint** (Dec 4–6, 2026).

---

## Core Idea (In Plain English)

When you ask an LLM to threat-model a high-security AI facility 10 times (`i.i.d.`), it often converges on the same textbook cyber threats. Classical ecology estimators (**Chao2**, **iChao2**, **Jackknife-1**, **ICE**) see few new threats on run 10 and falsely signal *"near-complete coverage"* — an instance of **Link's non-identifiability barrier** amplified by post-training mode collapse.

This project introduces **`EC-Falsify`**, an oracle-free empirical test and 3-regime blind-spot decomposition:

| Regime | What Was Missed? | How We Separate It (Compute-Matched, 10 Calls Each) |
|---|---|---|
| **Regime I** — Stochastic Misses | Threats with moderate detection probability missed by chance in a single pass. | **`G1` (`i.i.d.` Repeated Sampling):** Standard 10-run baseline + `Chao2`/`iChao2`/`Jack1`/`ICE` + direct LLM self-estimate. |
| **Regime II** — Mode-Collapsed Tail | Real threats stored in model weights but suppressed to $0 < p_v \ll 1/T$ under `i.i.d.` sampling. | **`G2` (`EC-Probe`):** Sequential exclusion conditioning + neutral 4th-lab plausibility critic calibrated with exact Clopper–Pearson lower precision bound $\hat{\pi}_v^{\text{LCL}}$ from a blind stratified $n=200$ human audit. |
| **Regime IIIa** — Lens / Weight Blind Spots | Non-software surfaces (physical, supply-chain, HUMINT, control-loop) missed under generic prompting. | **`G3` (Orthogonal Epistemic Lenses)** across 5 frameworks (STRIDE, STPA-Sec, Physical/ICD-705, Hardware/Supply-Chain, HUMINT) + **air-gapped model adaptation (`M3`, Adaption Labs `AutoScientist`)**. |
| **Regime IIIb** — Structural / Covert $p_v = 0$ | Threats completely absent from a single model's support (or intentionally suppressed in `NC1`). | Exposed only via **cross-model / cross-lens disagreement** (verified via `NC1` covert-omission control). |

### Evaluation Oracles (13 Public Security Instances — Zero Memorization Control)
1. **Facility A (1 instance):** Domain-disguised 5-stream architectural spec from **SL5 Standard v0.1.3** (`0` lexical leakage hits against `configs/forbidden_terms.txt`), scored against **RAND RR-A2849-1 (38 vectors)**, paired with a named-SL5 contamination contrast (`A4`).
2. **Facility B (10 instances):** Deterministically generated 25-control multi-stream profiles drawn from **RAND RR-A4704-1 SL3 (June 2026)** where target gap vectors have strictly `0%` control coverage across all 9 categories (`0%` memorization).
3. **Post-Cutoff Strategic CTI (2 instances):** Official 2026 CISA joint advisories (`AA26-281A` Oct 2026, `AA26-204A` Jul 2026; 51 official MITRE ATT&CK T-codes stripped from narrative inputs).

---

## Repository Map

Every tracked file exists for a specific reason. Private drafts, literature notes, and API keys are strictly `.gitignore`d and never pushed to GitHub.

```text
.
├── configs/
│   ├── experiment.yaml       # Single source of truth: 4-lab model matrix, 3x3 factorial, audit strata, CISA corpus
│   └── forbidden_terms.txt   # 25 forbidden terms enforced on Disguised Facility A (must hit 0)
├── data/
│   ├── raw/                  # Official public datasets (SL5 JSON, RAND SL3 JS, RAND-38 CSV, CISA HTMLs + SHA-256)
│   └── specs/                # Facility A disguised spec (0 forbidden hits) & named A4 contamination contrast
├── scripts/
│   ├── prepare_public_data.py # Reproducible public dataset archiver + SHA-256 manifest builder
│   └── check_readiness.py    # One-command Launch Readiness Dashboard (env, data, live API quotas & model catalogs)
├── src/sl5_ec_falsify/       # Modular research harness (oracles, estimators, client, geometries, judge, audit_cli, analysis, figures, cli)
├── tests/                    # Automated preflight, PC1 1,000-trial Monte Carlo, zero-overlap & end-to-end mock pipeline tests
├── Makefile                  # Short human-readable commands (`make help`)
├── pyproject.toml            # Python 3.13 dependencies & Ruff/Pytest settings
└── .env.example              # Safe environment variable template (copy to gitignored `.env`)
```

---

## Quickstart

```bash
# 1. Install Python 3.13 dependencies via uv
make install

# 2. Copy environment template and add local API keys (never commit `.env`)
cp .env.example .env

# 3. Verify environment, public data checksums, and live Adaption Labs + OpenRouter model catalogs
make readiness

# 4. Run Ruff lint/format, pytest suite (including PC1 Monte Carlo gate), privacy guard, and secret scan
make check

# 5. Run live pre-sprint calibration smoke test on pre-2025 CISA AA24-241A + NC2 (0 held-out evals touched)
make smoke
```

---

## Apart Research Sprint — Prior-Work Declaration

To comply strictly with the Apart Research × SL5 Sprint Prior-Work Rule (*only weekend Dec 4–6 work is judged; anything prepared beforehand is transparently declared*):

| Artifact Category | Prepared Before Dec 4 (Pre-Sprint) | Written / Executed During Dec 4–6 (Judged Sprint) |
|---|---|---|
| **Environment & Tooling** | `pyproject.toml`, `uv.lock`, `Makefile`, `.github/workflows/ci.yml`, `scripts/prepare_public_data.py`, `scripts/check_readiness.py` | — |
| **Public Reference Data & Specs** | Official `sl5-profile.json` (v0.1.3), `rand-sl3-controls-data.js` (RR-A4704-1), verified 38/38 `rand_38_vectors.csv`, verbatim CISA HTML archives (`data/raw/cisa/`), `data/specs/facility_a_{disguised,named}.md`, `configs/experiment.yaml` | — |
| **Experiment & Analysis Harness** | Reusable harness in `src/sl5_ec_falsify/` (`oracles`, `estimators`, `client`, `geometries`, `judge`, `audit_cli`, `analysis`, `figures`, `cli`), automated unit + `PC1` Monte Carlo tests, and live pre-2025 calibration smoke tests (`aa24-241a` + `NC2` only) | Any sprint-weekend protocol refinements + full fresh execution (`--fresh --confirm-sprint-window`) tagged at `sprint-start-dec4` |
| **Evaluations, Adaptation, Audits & Paper** | **None on held-out test set** (`0` live runs executed on the 13 held-out evaluation instances; `0` `AutoScientist` training runs launched) | **100% of runs on the 13 held-out instances**, fresh Adaption Labs `AutoScientist` (`google/gemma-4-31B-it`) training run, blind stratified $n=200$ human audit + 24h re-test, statistical analyses `A1`–`A5`, Figures 1–3, Tables 1–2, and the ≤8-page PDF + Dual-Use Appendix |

---

## License & Provenance

- Code in this repository is released under the [MIT License](LICENSE).
- Public security frameworks retain their respective upstream licenses: **SL5 Standard v0.1.3** (CC BY 4.0, Security Level 5), **NIST SP 800-53 Rev. 5** (NIST Public Domain / CC0), **RAND RR-A2849-1 & RR-A4704-1** (RAND Corporation public research), and **CISA Joint Cybersecurity Advisories** (U.S. Government public advisories).
- Pre-sprint preregistration and verification workflows utilized the open *Scientific Agent Skills* library (Kassis et al., 2026, `arXiv:2609.00065`).
