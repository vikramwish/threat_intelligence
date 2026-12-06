# Follow-up pilot status log

## 2026-12-06 18:25 IST / 12:55 UTC — P2 protection baseline

P2 here means the ongoing frozen `results/runs/confirm_main/` experiment, not hypothesis P2.

### Frozen P2 inventory
- Frozen paths enforced by `scripts/run_confirmatory.py`: `src`, `scripts`, `configs`, `data/fresh`, `docs/preregistration`.
- Freeze tag/commit: `confirmatory-freeze` at `de0249c`.
- Run/output namespace: `results/runs/confirm_main/` (`RUN_INFO.json`, `ledger.jsonl`, cell JSONs, `critic_verdicts.json`, `mappings.json`, final `MANIFEST.sha256`, `COMPLETED`).
- Shared disk cache: `results/cache/<sha256>.json`; no separate salt/namespace. Cache keys hash provider, model ID, system prompt, user prompt, temperature, max_tokens and `call_tag`. Follow-up jobs must therefore use unique call tags and separate output ledgers.
- Keys/providers in use: `ADAPTION_API_KEY` for generators M1 `qwen3.5-397b`, M2 `gemma-4-31b-it`, critic `deepseek-v4-flash`; `PERPLEXITY_API_KEY` for mapper `perplexity/glm-5.3-flash`. No fallbacks. OpenRouter is not part of P2.
- Model strings observed in ledger exactly match requested model IDs so far.

### Baseline health
- Process running since 12:02 UTC; at baseline 52 minutes elapsed.
- Ledger entries: 679 total; roles: 150 M1 generation, 214 M2 generation, 251 critic, 64 mapper.
- Cell files: 28; judged stems: 17; completed model jobs: 0/80.
- Job-level retries (`retry ...` lines): 0. Provider/parse invalid JSON ledger rows: 39/679 (5.7%); 38 are truncation retries, not selective re-requests.
- Mean ledger latency: 108.7 s/call; mean completion tokens: 2508. Throughput over first 52 min: about 13.1 total ledger calls/minute including parallel workers, or about 786/hour.
- Ledger-reported cost is 0.0 because provider telemetry is returning no positive cost field; spend therefore cannot be inferred from the current ledger without external pricing.

### Protection decision
No follow-up API job has started. Because P2 already saturates the same Adaption provider/key with 24 workers, any additional Adaption probe can degrade P2. The throughput measurement for registration will first use P2's observed telemetry and explicitly document this deviation from the requested throwaway-probe method unless a separate safe provider/route is verified before 19:15 IST.

## 2026-12-06 19:05 IST / 13:35 UTC — Phase 0 protection and throughput decision

[established] P2 remains the highest-priority consumer of the same Adaption generation and critic key. Latest rolling telemetry: about 884 total ledger calls/hour over the last 30 minutes, split into about 334 generation calls/hour and 550 judge calls/hour; 26/442 rolling rows invalid (5.9%), dominated by fixed truncation retries rather than job failures. No job-level retries have occurred.

[established] A throwaway Adaption throughput probe would add concurrent load to the saturated provider/key and therefore conflicts with the instruction that P2 has absolute priority. No probe will be run. This is a registered methodological deviation: follow-up throughput is estimated from P2 telemetry instead of a throwaway probe.

[inferred] Conservative pilot sizing uses a full E-MUT design of 12 mutation-feasible bundles and a pre-registered minimum of 6 bundles. Full E-MUT requires 528 generation calls before judging overhead. The reduced E-MON design is 300 generation calls; full E-MON (three budget levels) requires 2100 and will not be started unless E-MUT finishes with enough time. E-ACC requires 1000 generation calls and is lower priority.

[established] Follow-up jobs will use the separate output directory `results/runs/followup_pilot/`, the separate cache directory `results/cache_followup/`, and unique `FUP1` call tags. This is stronger isolation than the shared default cache namespace and does not alter any frozen P2 path.

## 2026-12-06 18:50 IST / 13:20 UTC — follow-up pre-registration committed

[established] Pre-registration commit: `8a1f924` (`2026-12-06T13:19:58Z`), ahead of the 16:00 UTC deadline. Canonical file: `followup/preregistration.md`; byte-identical untracked copy: `research/followup_prereg.md`. `make check` passed immediately before commit: 119/119 tests, lint, format, privacy guard, and secret scan.

[established] No pilot instances were generated and no pilot API calls were made before the registration commit. Generation remains unstarted.

[established] P2 health at this milestone: 1032 ledger entries (244 M1 generation, 259 M2 generation, 408 critic, 121 mapper); 59 invalid rows (5.7%), mostly fixed truncation retries; zero job-level retries; `COMPLETED` absent. P2 remains the priority workload.

## E-MUT launch — 2026-12-06 19:04 IST

[established] E-MUT generation started after pre-registration commit `8a1f924` (and after the correctness commits `fe99eb5`/`1469669`) with `uv run --no-sync python -m followup.run_pilot emut --n-bundles 12 --workers 4`; log `/tmp/audit/followup_emut.log`; cache namespace `results/cache_followup/`; output namespace `results/runs/followup_pilot/`; call-tag prefix `FUP1`. Starting early does not violate the registered rule because the registration commit already exists; it is a schedule deviation from the 21:30 IST nominal start and is recorded here.

[established] P2 baseline immediately before launch: 1,254 ledger entries and 57 confirmatory cell files. A correct `valid_json` recount at 19:06 IST found 79 invalid rows total, all before pilot launch; none of the first post-launch rows were invalid. The first two minutes after launch extrapolated to higher, not lower, P2 throughput, so the pilot was not paused.

[established] Pilot startup: first generation rows were valid JSON; no pilot invalid rows in the first 24 ledger entries.

## E-MUT worker adjustment — 2026-12-06 19:15 IST

[established] After roughly 11 minutes at four workers, P2 showed no clear throughput or error-rate degradation (post-launch throughput about 821 ledger calls/hour versus the Phase-0 estimate of 884; post-launch invalid share was lower than the pre-launch 15-minute window). To protect the 06:00 IST data cutoff, the pilot process was stopped and immediately restarted with the same command except `--workers 6`. Cache-backed completed calls resume; all JSON artifacts present at restart validated. Worker count was not part of the registered frozen design.

[established] Before restart, the first two E-MUT open cells had completed generation and judging, confirming artifact shape end-to-end; no outcome analysis was run.

## Pilot pause for P2 protection — 2026-12-06 20:27 IST

[established] At the joint health check, P2 rolling throughput had fallen to roughly 664-757 ledger calls/hour (15/30/60-minute windows) versus the Phase-0 baseline of about 884 calls/hour, while E-MUT was consuming roughly 420-580 ledger calls/hour. Because the instruction makes P2 absolute priority and says to pause new jobs if they degrade P2 throughput, E-MUT was paused conservatively at 20:27 IST. Error rates did not rise: P2 invalid share was about 3-4% in recent windows and the pilot's cumulative invalid share was 6.8% (below the 10% stopping threshold).

[established] Pause state: 17 E-MUT open-cell files, 13 verification files, 12 completed job lines, and all existing JSON artifacts validated. The cache and partial cells remain in the separate follow-up namespaces. E-MUT can resume with the same command after P2 throughput recovers or P2 completes; no outcome analysis has been run.

## E-MUT cautious resume — 2026-12-06 20:43 IST

[established] After the pause, clean P2 throughput recovered toward baseline: about 834 ledger calls/hour over the most recent 10 minutes and 804/hour over 15 minutes, with recent invalid shares at or below the pre-pilot range. E-MUT was resumed cautiously at `--workers 2` rather than 6. It will be paused again if P2 throughput or error rate degrades.

## VM process restart recovery — 2026-12-06 21:41 IST

[established] The session VM restarted its ephemeral OS state at about 21:39 IST; `/tmp/audit` logs were lost, but all repository disk artifacts, caches, ledgers, and run outputs were preserved. Both experiment processes had been killed. P2 was restarted with exactly `uv run --no-sync python scripts/run_confirmatory.py --adaptive no --workers 24`; E-MUT was restarted with the same cautious worker count, `uv run --no-sync python -m followup.run_pilot emut --n-bundles 12 --workers 2`. Both resumed from disk artifacts/cache. Because prior `/tmp` logs are gone, `done` counters in the new logs undercount total completed jobs; use artifact files and ledgers for ground truth.
